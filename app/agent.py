"""RepoTriage agent: Groq (openai/gpt-oss-120b) tool-calling loop with grounded tools and guardrails."""
from __future__ import annotations

import json
import os
import re

from .guardrails import BLAME, ISSUE_REF, find_pii, live_evals, validate_triage
from .search import DUPLICATE_THRESHOLD, IssueIndex
from .taxonomy import heuristic_labels, taxonomy
from .tracing import Trace, flush, init_tracing

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")  # separate Groq quota; used on 429
GROQ_BASE = "https://api.groq.com/openai/v1"
MAX_TURNS = 8

SYSTEM = """You are RepoTriage, a careful open-source maintainer's triage assistant for the repository {repo}.
You already called search_similar_issues and get_label_taxonomy for this issue; their results are above.
1. If the matches look incomplete, call search_similar_issues again with a different phrasing, or get_issue to read a candidate in full. Otherwise do not call more tools.
2. Decide which results are TRUE duplicates: same root problem or same request, not just the same topic. Often there are none.
3. Using the taxonomy, pick exactly one type label, one priority label (none for questions), and optional extra labels. Each reason must cite something specific in THIS issue, not repeat the label definition.
4. Write a short, warm first reply (40-140 words, GitHub markdown): thank the reporter, say what happens next; if it's a duplicate, point to it as #N and invite them to follow/comment there; if info is missing, ask for it. Never promise fixes or dates, never invent APIs, versions or issue numbers.
5. Call submit_triage with everything. It checks the reply against the reply guidelines; if it reports problems, fix them and submit again. Nothing is posted until a human approves."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_similar_issues",
        "description": "TF-IDF search over the repository's existing issues. Returns the top matches with a similarity score (0-1), shared terms and a snippet.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Text to search for, e.g. the issue title plus key symptoms."},
            "k": {"type": "integer", "description": "How many results (1-8).", "default": 5}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_issue",
        "description": "Read one existing issue in full by number.",
        "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}},
    {"type": "function", "function": {
        "name": "get_label_taxonomy",
        "description": "The repository's allowed labels with definitions and rules.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "draft_reply",
        "description": "Check a draft first reply against the maintainers' reply guidelines (length, tone, PII, issue references). Returns problems to fix.",
        "parameters": {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]}}},
    {"type": "function", "function": {
        "name": "submit_triage",
        "description": "Submit the final triage for human approval. The reply is checked against the maintainers' guidelines first; fix and resubmit if problems are returned.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "One sentence: what the issue is about."},
            "duplicates": {"type": "array", "items": {"type": "object", "properties": {
                "number": {"type": "integer"},
                "explanation": {"type": "string", "description": "One line on why it is the same problem."},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]}},
                "required": ["number", "explanation", "confidence"]}},
            "labels": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "reason": {"type": "string"}}, "required": ["name", "reason"]}},
            "reply": {"type": "string"}},
            "required": ["summary", "duplicates", "labels", "reply"]}}},
]
TOOL_DESC = {t["function"]["name"]: t["function"] for t in TOOLS}


def check_reply(reply: str, known_numbers: set[int]) -> dict:
    """The draft_reply tool: deterministic reply review the model can iterate against."""
    problems = []
    words = len(reply.split())
    if words < 25:
        problems.append(f"Too short ({words} words); aim for 40-140.")
    if words > 200:
        problems.append(f"Too long ({words} words); aim for 40-140.")
    if not re.search(r"\bthank|\bthanks|\bappreciate", reply, re.I):
        problems.append("Thank the reporter.")
    if BLAME.search(reply):
        problems.append("Remove condescending or blaming language.")
    pii = find_pii(reply)
    if pii:
        problems.append(f"Remove personal data/secrets: {', '.join(pii)}.")
    unknown = sorted({int(n) for n in ISSUE_REF.findall(reply)} - known_numbers)
    if unknown:
        problems.append("These issue numbers do not exist in this repo: " + ", ".join(f"#{n}" for n in unknown))
    return {"ok": not problems, "problems": problems,
            "guidelines": "Warm, specific, no promises of dates, link duplicates as #N, ask for a minimal repro when a bug lacks one."}


def _client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE, timeout=40, max_retries=0)


class RateLimited(Exception):
    pass


def _chat(client, models: list[str], used: dict, **kw):
    """Call Groq with the first model that is not rate-limited. Short RPM waits are retried once."""
    import time as _t
    from openai import BadRequestError, RateLimitError
    last = None
    for m in models:
        for attempt in range(2):
            try:
                resp = client.chat.completions.create(model=m, **kw)
                used["model"] = m
                return resp
            except BadRequestError as e:
                # Groq returns 400 (tool_use_failed) when the model emits a malformed tool call: retry once, then next model.
                last = e
                if "tool" in str(e).lower() and attempt == 0:
                    continue
                break
            except RateLimitError as e:
                last = e
                ra = None
                try:
                    ra = float(e.response.headers.get("retry-after"))
                except Exception:
                    pass
                if attempt == 0 and ra is not None and ra <= 8:
                    _t.sleep(ra + 0.5)
                    continue
                break
    if isinstance(last, RateLimitError):
        raise RateLimited(f"Groq rate limit reached on {', '.join(models)}") from last
    raise RuntimeError(f"Groq request failed on {', '.join(models)}: {type(last).__name__}") from last


def groq_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def heuristic_triage(issue: dict, index: IssueIndex) -> dict:
    """Offline fallback (no LLM): retrieval threshold + keyword labels + templated reply."""
    hits = index.search(issue["title"], issue.get("body", ""), k=3, exclude=issue.get("number"))
    dups = [{"number": h["number"], "explanation": "Shares key terms: " + ", ".join(h["shared_terms"][:4]),
             "confidence": "medium"} for h in hits if h["score"] >= DUPLICATE_THRESHOLD][:1]
    lab = heuristic_labels(issue["title"], issue.get("body", ""))
    labels = [{"name": lab["type"], "reason": "keyword heuristic"}]
    if lab["priority"]:
        labels.append({"name": lab["priority"], "reason": "keyword heuristic"})
    if dups:
        reply = (f"Thanks for reporting this! It looks like the same problem as #{dups[0]['number']}, so we'll track it "
                 f"there. Please add a 👍 or any extra details (versions, a minimal repro) on that issue so everything "
                 f"stays in one place. If you think this is actually different, let us know and we'll reopen the discussion.")
    else:
        reply = ("Thanks for opening this and for the clear write-up! A maintainer will take a closer look soon. "
                 "If you can, please share your nimbus-fetch and runtime versions and a minimal reproduction; "
                 "that helps us confirm and prioritise it quickly.")
    retrieved = {h["number"]: h["score"] for h in hits}
    return {"raw": {"duplicates": dups, "labels": labels, "reply": reply, "summary": issue["title"]},
            "retrieved": retrieved, "tool_calls": ["search_similar_issues", "get_label_taxonomy", "submit_triage"]}


def triage(issue: dict, repo: dict) -> dict:
    """issue: {number?, title, body}; repo: {id, name, issues, index}. Returns the full triage payload for the UI."""
    init_tracing()
    index: IssueIndex = repo["index"]
    corpus = {i["number"]: i for i in repo["issues"]}
    numbers = set(corpus) | ({issue["number"]} if issue.get("number") else set())
    trace = Trace("triage_issue")
    issue_text = f"#{issue.get('number', 'new')}: {issue['title']}\n\n{issue.get('body', '')}"
    retrieved: dict[int, float] = {}
    tool_calls: list[str] = []
    mode = "agent" if groq_configured() else "heuristic"
    error = None
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "model": None}

    with trace.span("triage_issue", "AGENT", input=issue_text) as root:
        raw = None
        if mode == "agent":
            try:
                raw = _run_agent(issue, issue_text, repo, index, corpus, numbers, retrieved, tool_calls, trace, usage)
            except Exception as e:  # LLM outage -> degrade gracefully, never crash the demo
                error = f"{type(e).__name__}: {str(e)[:200]}"
                mode = "heuristic"
        if raw is None:
            with trace.span("heuristic_fallback", "CHAIN", input=issue["title"]) as s:
                h = heuristic_triage(issue, index)
                s.output(h["raw"])
            raw = h["raw"]
            retrieved.update(h["retrieved"])
            if not tool_calls:
                tool_calls = h["tool_calls"]

        with trace.span("guardrails", "GUARDRAIL", input=raw) as g:
            result, fixes = validate_triage(raw, retrieved, set(corpus), issue.get("number"))
            g.output({"corrections": fixes})
        with trace.span("live_evals", "EVALUATOR") as ev:
            evals = live_evals(result, tool_calls, retrieved, set(corpus), issue.get("number"))
            ev.output({e["name"]: e["passed"] for e in evals})
        root.output(result["reply"])
        root.attr("repotriage.mode", mode)
        root.attr("repotriage.duplicates", json.dumps([d["number"] for d in result["duplicates"]]))
        root.attr("repotriage.labels", json.dumps([l["name"] for l in result["labels"]]))

    flush()
    for d in result["duplicates"]:
        d["title"] = corpus.get(d["number"], {}).get("title", "")
        d["url"] = corpus.get(d["number"], {}).get("html_url")
    candidates = sorted(({"number": n, "score": s, "title": corpus.get(n, {}).get("title", "")}
                         for n, s in retrieved.items()), key=lambda x: -x["score"])[:6]
    return {"mode": mode, "model": usage.get("model") if mode == "agent" else None, "error": error, "result": result,
            "corrections": fixes, "evals": evals, "tool_calls": tool_calls, "candidates": candidates,
            "usage": usage, "trace": trace.summary(), "threshold": DUPLICATE_THRESHOLD}


def _run_agent(issue, issue_text, repo, index, corpus, numbers, retrieved, tool_calls, trace, usage):
    client = _client()
    msgs = [{"role": "system", "content": SYSTEM.format(repo=repo["name"])},
            {"role": "user", "content": f"New issue to triage:\n\n{issue_text}"}]
    # Plan step: the agent always opens with retrieval + taxonomy, so they are executed up front as its first
    # tool calls (saves one LLM round-trip on a rate-limited free tier). The model can still call any tool again.
    pre = [("call_search_0", "search_similar_issues", {"query": f"{issue['title']} {issue.get('body', '')[:300]}", "k": 5}),
           ("call_taxonomy_0", "get_label_taxonomy", {})]
    msgs.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for cid, n, a in pre]})
    for cid, n, a in pre:
        tool_calls.append(n)
        with trace.span(n, "TOOL", input=a, tool={"name": n, "description": TOOL_DESC[n]["description"],
                                                 "parameters": TOOL_DESC[n]["parameters"]}) as s:
            out = _exec_tool(n, a, issue, index, corpus, numbers, retrieved)
            s.output(out)
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(out)[:6000]})
    models = [m for m in dict.fromkeys([MODEL, FALLBACK_MODEL]) if m]
    revisions = 0
    for turn in range(MAX_TURNS):
        with trace.span(f"llm_call_{turn + 1}", "LLM", input={"messages": len(msgs)}) as sp:
            resp = _chat(client, models, usage, messages=msgs, tools=TOOLS, tool_choice="auto", temperature=0.2,
                         max_tokens=2048, extra_body={"reasoning_effort": "low"})
            sp.attr("llm.model", usage["model"])
            m = resp.choices[0].message
            if resp.usage:
                usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
                usage["completion_tokens"] += resp.usage.completion_tokens or 0
            usage["llm_calls"] += 1
            sp.output({"tool_calls": [c.function.name for c in (m.tool_calls or [])],
                       "content": (m.content or "")[:200]})
        if not m.tool_calls:
            msgs.append({"role": "assistant", "content": m.content or ""})
            msgs.append({"role": "user", "content": "Please finish by calling submit_triage."})
            continue
        msgs.append({"role": "assistant", "content": m.content or "",
                     "tool_calls": [{"id": c.id, "type": "function",
                                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                    for c in m.tool_calls]})
        for c in m.tool_calls:
            name = c.function.name
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(name)
            if name == "submit_triage":
                with trace.span("submit_triage", "TOOL", input=args,
                                tool={"name": name, "description": TOOL_DESC[name]["description"],
                                      "parameters": TOOL_DESC[name]["parameters"]}) as s:
                    review = check_reply(args.get("reply") or "", numbers)
                    if review["ok"] or revisions >= 1:
                        s.output({"status": "submitted for human approval", "reply_review": review})
                        return args
                    revisions += 1
                    s.output({"status": "returned for revision", "reply_review": review})
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(
                    {"status": "not submitted", "reply_review": review, "instruction": "Fix the reply problems and call submit_triage again."})})
                continue
            with trace.span(name, "TOOL", input=args,
                            tool={"name": name, "description": TOOL_DESC.get(name, {}).get("description"),
                                  "parameters": TOOL_DESC.get(name, {}).get("parameters", {})}) as s:
                out = _exec_tool(name, args, issue, index, corpus, numbers, retrieved)
                s.output(out)
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(out)[:6000]})
    raise RuntimeError("agent did not submit within the turn limit")


def _exec_tool(name, args, issue, index, corpus, numbers, retrieved):
    if name == "search_similar_issues":
        k = max(1, min(int(args.get("k") or 5), 8))
        hits = index.search(args.get("query") or issue["title"], "", k=k, exclude=issue.get("number"))
        # Also score with the full issue text so the score shown to humans is query-independent.
        full = {h["number"]: h["score"] for h in index.search(issue["title"], issue.get("body", ""), k=len(corpus) or 1,
                                                                exclude=issue.get("number"))}
        for h in hits:
            h["score"] = full.get(h["number"], h["score"])
            retrieved[h["number"]] = h["score"]
        hits.sort(key=lambda h: -h["score"])
        for h in hits:
            h["snippet"] = h["snippet"][:200]
        return {"results": hits, "note": f"score >= {DUPLICATE_THRESHOLD} is a strong lexical match; still judge semantics."}
    if name == "get_issue":
        n = int(args.get("number") or 0)
        i = corpus.get(n)
        if not i:
            return {"error": f"issue #{n} not found"}
        return {k: i.get(k) for k in ("number", "title", "body", "labels", "comments", "created_at")}
    if name == "get_label_taxonomy":
        return taxonomy()
    if name == "draft_reply":
        return check_reply(args.get("reply") or "", numbers)
    return {"error": f"unknown tool {name}"}
