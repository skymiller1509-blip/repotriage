"""Pure validation + live (local) evals for a triage result. No network, fully unit-tested."""
from __future__ import annotations

import re

from .taxonomy import ALL_LABELS, PRIORITY_LABELS, TYPE_LABELS

PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)"),
    "secret": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,})"),
}
BLAME = re.compile(r"\b(obviously|just read the docs|rtfm|you should have|stupid|user error|your fault|as an ai)\b", re.I)
ISSUE_REF = re.compile(r"(?<![\w/])#(\d{1,6})\b")


def find_pii(text: str) -> list[str]:
    hits = []
    for kind, pat in PII_PATTERNS.items():
        for m in pat.finditer(text or ""):
            if kind == "phone" and len(re.sub(r"\D", "", m.group())) < 9:
                continue
            hits.append(kind)
    return sorted(set(hits))


def redact_pii(text: str) -> str:
    out = text or ""
    for kind, pat in PII_PATTERNS.items():
        out = pat.sub(f"[{kind} redacted]", out)
    return out


def validate_triage(raw: dict, retrieved: dict[int, float], corpus_numbers: set[int],
                    issue_number: int | None, max_dups: int = 3,
                    threshold: float | None = None) -> tuple[dict, list[str]]:
    """Clamp the model's proposal to what the tools actually returned.

    raw: model output {duplicates:[{number, explanation}], labels:[{name, reason}], reply, summary}
    retrieved: {issue_number: retrieval_score} for every issue a search tool returned this run.
    Returns (clean_result, list_of_corrections).
    """
    fixes: list[str] = []
    dups, seen = [], set()
    for d in raw.get("duplicates") or []:
        try:
            n = int(str(d.get("number", "")).lstrip("#"))
        except (TypeError, ValueError):
            fixes.append("dropped a duplicate with an invalid number")
            continue
        if n == issue_number or n in seen:
            continue
        if n not in retrieved:
            fixes.append(f"dropped #{n}: not returned by search_similar_issues (ungrounded)")
            continue
        seen.add(n)
        dups.append({"number": n, "score": round(float(retrieved[n]), 3),
                     "explanation": (d.get("explanation") or "").strip().split("\n")[0][:220],
                     "confidence": d.get("confidence") if d.get("confidence") in ("high", "medium", "low") else None})
    if threshold is None:
        from .search import DUPLICATE_THRESHOLD as threshold
    for d in dups:
        if d["score"] < threshold and d["confidence"] != "low":
            fixes.append(f"downgraded #{d['number']} to low confidence: retrieval score {d['score']} is below the {threshold} threshold")
            d["confidence"] = "low"
            d["below_threshold"] = True
    dups.sort(key=lambda x: -x["score"])
    if len(dups) > max_dups:
        dups = dups[:max_dups]

    labels, types, prios = [], [], []
    for lab in raw.get("labels") or []:
        name = (lab.get("name") if isinstance(lab, dict) else str(lab) or "").strip().lower()
        reason = (lab.get("reason") if isinstance(lab, dict) else "") or ""
        if name not in ALL_LABELS:
            fixes.append(f"dropped label '{name}': not in taxonomy")
            continue
        if any(l["name"] == name for l in labels):
            continue
        if name in TYPE_LABELS:
            if types:
                fixes.append(f"dropped extra type label '{name}'")
                continue
            types.append(name)
        if name in PRIORITY_LABELS:
            if prios:
                fixes.append(f"dropped extra priority label '{name}'")
                continue
            prios.append(name)
        labels.append({"name": name, "reason": reason.strip()[:220]})
    if types == ["question"] and prios:
        labels = [l for l in labels if l["name"] not in PRIORITY_LABELS]
        fixes.append("removed priority from a question")

    reply = (raw.get("reply") or "").strip()
    pii = find_pii(reply)
    if pii:
        reply = redact_pii(reply)
        fixes.append(f"redacted {', '.join(pii)} from the reply")
    allowed_refs = {d["number"] for d in dups} | ({issue_number} if issue_number else set())
    bad_refs = sorted({int(n) for n in ISSUE_REF.findall(reply)} - allowed_refs)
    if bad_refs:
        fixes.append("reply references issues not flagged as duplicates: " + ", ".join(f"#{n}" for n in bad_refs))

    return {"duplicates": dups, "labels": labels, "reply": reply,
            "summary": (raw.get("summary") or "").strip()[:300],
            "is_duplicate": bool(dups) and (dups[0].get("confidence") != "low")}, fixes


def live_evals(result: dict, tool_calls: list[str], retrieved: dict[int, float], corpus_numbers: set[int],
               issue_number: int | None) -> list[dict]:
    """Cheap, deterministic checks shown in the UI on every run (Future AGI cloud evals add to these)."""
    reply = result.get("reply", "")
    words = len(reply.split())
    names = [l["name"] for l in result.get("labels", [])]
    refs = {int(n) for n in ISSUE_REF.findall(reply)}
    allowed = {d["number"] for d in result.get("duplicates", [])} | ({issue_number} if issue_number else set())
    first_search = tool_calls.index("search_similar_issues") if "search_similar_issues" in tool_calls else None
    checks = [
        ("tool_selection", "Searched existing issues before judging duplicates; read the taxonomy before labelling",
         first_search is not None and "get_label_taxonomy" in tool_calls),
        ("duplicate_grounding", "Every duplicate was returned by the search tool (no invented issue numbers)",
         all(d["number"] in retrieved for d in result.get("duplicates", []))),
        ("label_validity", "Exactly one type label, all labels from the taxonomy",
         sum(n in TYPE_LABELS for n in names) == 1 and all(n in ALL_LABELS for n in names)),
        ("reply_grounding", "Reply only cites the issue itself or flagged duplicates",
         refs <= allowed),
        ("pii_free", "Reply contains no emails, phone numbers or secrets", not find_pii(reply)),
        ("tone", "Friendly and blame-free (thanks the reporter, no condescension)",
         bool(re.search(r"\bthank|\bthanks|\bappreciate", reply, re.I)) and not BLAME.search(reply)),
        ("reply_length", "Reply is 25–200 words", 25 <= words <= 200),
    ]
    return [{"name": n, "description": d, "passed": bool(p)} for n, d, p in checks]
