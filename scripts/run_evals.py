#!/usr/bin/env python3
"""Offline evaluation of RepoTriage on a hand-labelled golden set.

  pip install -r requirements-evals.txt
  GROQ_API_KEY=... python scripts/run_evals.py            # baseline + agent + Future AGI local metrics
  FI_API_KEY=... FI_SECRET_KEY=... python scripts/run_evals.py   # + Future AGI cloud evals

Systems compared:
  baseline  - TF-IDF retrieval with a fixed threshold + keyword labeller (no LLM)
  agent     - the full RepoTriage Groq tool-calling agent (needs GROQ_API_KEY)
Metrics are computed locally from the golden labels. Future AGI's ai-evaluation SDK adds
local heuristic metrics (no key needed) and, with FI keys, cloud evals (groundedness, hallucination, tone, PII, ...).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agent import groq_configured, heuristic_triage, triage  # noqa: E402
from app.guardrails import validate_triage  # noqa: E402
from app.search import IssueIndex  # noqa: E402
from app.taxonomy import PRIORITY_LABELS, TYPE_LABELS  # noqa: E402

CLOUD_EVALS = [  # Future AGI eval templates run on each agent reply when FI keys exist
    ("groundedness", lambda c: {"input": c["issue_text"], "output": c["reply"]}),
    ("detect_hallucination", lambda c: {"input": c["issue_text"], "output": c["reply"]}),
    ("task_completion", lambda c: {"input": c["issue_text"], "output": c["reply"]}),
    ("tone", lambda c: {"input": c["reply"]}),
    ("is_polite", lambda c: {"input": c["reply"]}),
    ("pii", lambda c: {"input": c["reply"]}),
    ("toxicity", lambda c: {"input": c["reply"]}),
]


def load():
    seed = json.loads((ROOT / "app/data/issues.json").read_text())
    inbox = {i["number"]: i for i in json.loads((ROOT / "app/data/inbox.json").read_text())["issues"]}
    gold = json.loads((ROOT / "scripts/golden.json").read_text())["cases"]
    repo = {"id": "demo", "name": seed["repo"], "issues": seed["issues"], "index": IssueIndex(seed["issues"])}
    return repo, inbox, gold


def score(rows: list[dict]) -> dict:
    """rows: [{gold, pred_dup, pred_type, pred_prio, candidates:[numbers ranked], ...}] -> metrics."""
    n = len(rows)
    dup_cases = [r for r in rows if r["gold"]["expected_duplicate"] is not None]
    tp = sum(1 for r in rows if r["pred_dup"] is not None and r["pred_dup"] == r["gold"]["expected_duplicate"])
    fp = sum(1 for r in rows if r["pred_dup"] is not None and r["pred_dup"] != r["gold"]["expected_duplicate"])
    fn = sum(1 for r in dup_cases if r["pred_dup"] != r["gold"]["expected_duplicate"])
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    graded_p = [r for r in rows if r["gold"]["expected_priority"]]
    m = {
        "retrieval_hit@1": sum(1 for r in dup_cases if r["candidates"][:1] == [r["gold"]["expected_duplicate"]]) / len(dup_cases),
        "retrieval_recall@3": sum(1 for r in dup_cases if r["gold"]["expected_duplicate"] in r["candidates"][:3]) / len(dup_cases),
        "duplicate_decision_accuracy": sum(1 for r in rows if r["pred_dup"] == r["gold"]["expected_duplicate"]) / n,
        "duplicate_precision": prec,
        "duplicate_recall": rec,
        "duplicate_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "type_label_accuracy": sum(1 for r in rows if r["pred_type"] in r["gold"]["accept_types"]) / n,
        "priority_accuracy": (sum(1 for r in graded_p if r["pred_prio"] == r["gold"]["expected_priority"]) / len(graded_p)) if graded_p else None,
    }
    if all("checks_passed" in r for r in rows):
        m["live_checks_pass_rate"] = sum(r["checks_passed"] for r in rows) / sum(r["checks_total"] for r in rows)
        m["tool_selection_correct"] = sum(1 for r in rows if r["tool_ok"]) / n
    if all("latency_ms" in r for r in rows):
        m["median_latency_ms"] = round(statistics.median(r["latency_ms"] for r in rows))
        m["avg_tokens"] = round(statistics.mean(r["tokens"] for r in rows))
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}


def _labels(result):
    names = [l["name"] for l in result["labels"]]
    return (next((x for x in names if x in TYPE_LABELS), None), next((x for x in names if x in PRIORITY_LABELS), None))


def run_baseline(repo, inbox, gold):
    rows = []
    for g in gold:
        issue = inbox[g["number"]]
        h = heuristic_triage(issue, repo["index"])
        res, _ = validate_triage(h["raw"], h["retrieved"], {i["number"] for i in repo["issues"]}, issue["number"])
        t, p = _labels(res)
        cands = [x["number"] for x in repo["index"].search(issue["title"], issue["body"], k=3)]
        rows.append({"gold": g, "pred_dup": res["duplicates"][0]["number"] if res["duplicates"] else None,
                     "pred_type": t, "pred_prio": p, "candidates": cands, "result": res, "issue": issue})
    return rows


def run_agent(repo, inbox, gold):
    rows = []
    for g in gold:
        issue = inbox[g["number"]]
        t0 = time.time()
        for attempt in range(3):
            out = triage(issue, repo)
            if out["mode"] == "agent":
                break
            time.sleep(3 * (attempt + 1))
        res = out["result"]
        t, p = _labels(res)
        strong = [d for d in res["duplicates"] if d.get("confidence") != "low"]
        cands = [x["number"] for x in repo["index"].search(issue["title"], issue["body"], k=3)]
        rows.append({"gold": g, "pred_dup": strong[0]["number"] if strong else None, "pred_type": t, "pred_prio": p,
                     "candidates": cands, "result": res, "issue": issue, "mode": out["mode"],
                     "checks_passed": sum(e["passed"] for e in out["evals"]), "checks_total": len(out["evals"]),
                     "tool_ok": next(e["passed"] for e in out["evals"] if e["name"] == "tool_selection"),
                     "latency_ms": (time.time() - t0) * 1000,
                     "tokens": out["usage"]["prompt_tokens"] + out["usage"]["completion_tokens"]})
        rows[-1]["model"] = out.get("model")
        print(f"  #{g['number']}: dup={rows[-1]['pred_dup']} (gold {g['expected_duplicate']}) type={t} prio={p} "
              f"mode={out['mode']} model={out.get('model')} calls={out['usage']['llm_calls']}", flush=True)
        time.sleep(float(os.getenv("EVAL_PACE_S", "6.5")))  # Groq free tier: 10 requests/minute
    return rows


def futureagi_local(rows):
    """Future AGI ai-evaluation LocalEvaluator: heuristic metrics that run offline, no API key."""
    try:
        from fi.evals.local import LocalEvaluator
    except Exception as e:
        return {"skipped": f"ai-evaluation not installed ({type(e).__name__})"}
    ev = LocalEvaluator()
    specs = {
        "reply_thanks_reporter (contains_any)": ("contains_any", lambda r: {"response": r["result"]["reply"]},
                                                 {"keywords": ["thank", "thanks", "appreciate"], "case_sensitive": False}),
        "reply_no_condescension (contains_none)": ("contains_none", lambda r: {"response": r["result"]["reply"]},
                                                   {"keywords": ["obviously", "rtfm", "just read the docs", "as an ai", "your fault"], "case_sensitive": False}),
        "reply_length_ok (length_between)": ("length_between", lambda r: {"response": r["result"]["reply"]},
                                             {"min_length": 120, "max_length": 1200}),
        "dup_explanations_one_line (one_line)": ("one_line", lambda r: {"response": (r["result"]["duplicates"] or [{"explanation": "n/a"}])[0]["explanation"]}, {}),
        "triage_payload_schema (json_schema)": ("json_schema", lambda r: {"response": json.dumps(r["result"]), "schema": {
            "type": "object", "required": ["duplicates", "labels", "reply"],
            "properties": {"labels": {"type": "array", "minItems": 1}, "reply": {"type": "string", "minLength": 1}}}}, {}),
    }
    out = {}
    for label, (metric, mk, cfg) in specs.items():
        vals = []
        for r in rows:
            res = ev.evaluate(metric_name=metric, inputs=[mk(r)], config=cfg)
            if res.results.eval_results:
                vals.append(float(res.results.eval_results[0].output or 0))
        out[label] = round(sum(vals) / len(vals), 3) if vals else None
    return out


def futureagi_cloud(rows):
    if not (os.getenv("FI_API_KEY") and os.getenv("FI_SECRET_KEY")):
        return {"skipped": "FI_API_KEY / FI_SECRET_KEY not set"}
    try:
        from fi.evals import Evaluator
    except Exception as e:
        return {"skipped": f"ai-evaluation not installed ({type(e).__name__})"}
    evaluator = Evaluator()
    out = {}
    for name, mk in CLOUD_EVALS:
        vals, errs = [], 0
        for r in rows:
            c = {"issue_text": f"{r['issue']['title']}\n\n{r['issue']['body']}", "reply": r["result"]["reply"]}
            try:
                res = evaluator.evaluate(eval_templates=name, inputs=mk(c), model_name="turing_flash")
                v = res.eval_results[0].output
                vals.append(float(v) if isinstance(v, (int, float)) else (1.0 if str(v).lower() in ("passed", "pass", "true", "yes") else 0.0))
            except Exception:
                errs += 1
        out[name] = {"mean": round(sum(vals) / len(vals), 3) if vals else None, "n": len(vals), "errors": errs}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()
    repo, inbox, gold = load()
    print(f"Golden set: {len(gold)} cases ({sum(g['expected_duplicate'] is not None for g in gold)} with a known duplicate)")
    systems, fagi = {}, {}
    base = run_baseline(repo, inbox, gold)
    systems["Baseline: TF-IDF threshold + keyword labels (no LLM)"] = score(base)
    agent_rows = None
    if groq_configured() and not args.baseline_only:
        print("Running agent…")
        agent_rows = run_agent(repo, inbox, gold)
        systems["RepoTriage agent (Groq gpt-oss-120b + tools + guardrails)"] = score(agent_rows)
    rows_for_fagi = agent_rows or base
    fagi = {"note": ("Future AGI ai-evaluation LocalEvaluator metrics on the "
                     + ("agent's" if agent_rows else "baseline's") + " outputs (run offline, no key). "
                     "Cloud evals run when FI_API_KEY/FI_SECRET_KEY are set."),
            "local_metrics": futureagi_local(rows_for_fagi), "cloud": futureagi_cloud(rows_for_fagi)}
    report = {"available": True, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              "n_cases": len(gold), "description": "16 incoming issues for the fictional nimbus-fetch library, "
              "12 with a known duplicate among 40 existing issues, 4 with none; graded on duplicate decision, type and priority.",
              "systems": systems, "future_agi": fagi,
              "per_case": [{"number": r["gold"]["number"], "gold_dup": r["gold"]["expected_duplicate"], "pred_dup": r["pred_dup"],
                            "type": r["pred_type"], "priority": r["pred_prio"], "model": r.get("model")} for r in rows_for_fagi]}
    for p in (ROOT / "scripts/eval_results.json", ROOT / "app/data/eval_results.json"):
        p.write_text(json.dumps(report, indent=2))
    names = list(systems)
    print("\n| Metric | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for k in systems[names[-1]]:
        cells = []
        for s in names:
            v = systems[s].get(k)
            cells.append("–" if v is None else (f"{v:.0%}" if isinstance(v, float) and v <= 1 else str(v)))
        print(f"| {k} | " + " | ".join(cells) + " |")
    print("\nFuture AGI local metrics:", json.dumps(fagi["local_metrics"], indent=1))
    print("Future AGI cloud evals:", json.dumps(fagi["cloud"], indent=1))


if __name__ == "__main__":
    main()
