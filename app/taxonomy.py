"""Label taxonomy and a transparent keyword heuristic used as a baseline / offline fallback."""
from __future__ import annotations

import re

TYPE_LABELS = {
    "bug": "Something is broken: wrong behaviour, crash, regression, security flaw.",
    "feature": "A request for new capability or an enhancement to existing behaviour.",
    "question": "The reporter is asking how to do something; usage help, not a defect.",
    "docs": "Documentation is missing, wrong, outdated or has a typo.",
}
PRIORITY_LABELS = {
    "priority:high": "Security issue, data loss, crash/hang, or breaks many users with no workaround.",
    "priority:medium": "Real problem or popular request, but a workaround exists or impact is limited.",
    "priority:low": "Cosmetic, nice-to-have, niche, or trivial fix.",
}
EXTRA_LABELS = {
    "needs-repro": "Bug report without enough detail to reproduce.",
    "good first issue": "Small, well-scoped change suitable for a new contributor.",
}
ALL_LABELS = {**TYPE_LABELS, **PRIORITY_LABELS, **EXTRA_LABELS}


def taxonomy() -> dict:
    return {
        "type_labels": TYPE_LABELS,
        "priority_labels": PRIORITY_LABELS,
        "extra_labels": EXTRA_LABELS,
        "rules": [
            "Pick exactly one type label.",
            "Pick exactly one priority label for bug/feature/docs; questions get no priority.",
            "Extra labels are optional.",
        ],
    }


_KW = {
    "question": [r"\bhow (do|can|should) i\b", r"\bis there a way\b", r"\bwhat is the difference\b", r"\bbest way\b",
                 r"\bdoes nimbus-fetch\b", r"\bis .* safe\b", r"\bcan i\b", r"\bhow to\b", r"\bwhich one\b"],
    "docs": [r"\bdocs?\b", r"\bdocumentation\b", r"\breadme\b", r"\btypo\b", r"\bguide\b", r"\bexample\b"],
    "feature": [r"\bfeature\b", r"\bwould be (great|nice|handy)\b", r"\bplease add\b", r"\badd support\b",
                r"\bcould .* (ship|support|add)\b", r"\bwe'?d like\b", r"\boption like\b", r"\bwould love\b"],
    "bug": [r"\bbug\b", r"\bfails?\b", r"\berror\b", r"\bcrash", r"\bbroke", r"\bleak", r"\bhangs?\b",
            r"\bdoesn'?t\b", r"\bnot (respected|sent|working)\b", r"\bwrong\b", r"\bregression\b", r"\bignored?\b",
            r"\b404\b", r"\bsecurity\b"],
}
_HIGH = [r"\bsecurity\b", r"\bleak", r"\bcredential", r"\btoken\b.*\b(leak|forward)", r"\bhang", r"\bcrash",
         r"\bblocked\b", r"\bbanned\b", r"\bmemory\b", r"\bheap\b", r"\bnever resolves\b", r"\bretry-after\b",
         r"\babort"]
_LOW = [r"\btypo\b", r"\bcosmetic\b", r"\bnice\b", r"\bdouble slash", r"\btiny\b", r"\bgraphql\b",
        r"\bconcurren", r"\bmessage\b"]


def _score(text: str, pats: list[str]) -> int:
    return sum(1 for p in pats if re.search(p, text))


def heuristic_labels(title: str, body: str) -> dict:
    """Return {'type': str, 'priority': str|None, 'reasons': {...}} from keyword rules."""
    t = f"{title}\n{body}".lower()
    title_l = title.lower()
    scores = {k: _score(t, v) + 2 * _score(title_l, v) for k, v in _KW.items()}
    if title_l.rstrip().endswith("?"):
        scores["question"] += 2
    typ = max(scores, key=lambda k: (scores[k], k == "bug"))
    if scores[typ] == 0:
        typ = "question" if "?" in title else "bug"
    prio = None
    if typ != "question":
        if _score(t, _HIGH) >= 1 and typ == "bug":
            prio = "priority:high"
        elif _score(t, _LOW) >= 1 or typ == "docs" and "typo" in t:
            prio = "priority:low"
        else:
            prio = "priority:medium"
    return {"type": typ, "priority": prio, "scores": scores}
