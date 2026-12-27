"""Dependency-free TF-IDF (unigrams + bigrams) similarity search over issues."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an the and or but if then else of to in on at by for with from as is are was were be been being it its
this that these those i we you they he she me my our your their us them do does did done so not no yes can could should
would will just have has had any some there here when while what which who how why where also into than too very
using use used get got about after before again all am more most other such only own same up down out over under
nimbus fetch nimbusfetch js""".split())

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-_]*")


def tokenize(text: str) -> list[str]:
    toks = [t.strip("-_") for t in _TOKEN.findall(text.lower())]
    toks = [_stem(t) for t in toks if t and t not in STOP and len(t) > 1]
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


def _stem(t: str) -> str:
    for suf in ("ing", "ies", "es", "ed", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def doc_text(issue: dict) -> str:
    # Title carries more signal than the body: weight it 3x.
    title = issue.get("title", "")
    return f"{title} {title} {title} {issue.get('body', '')}"


class IssueIndex:
    def __init__(self, issues: list[dict]):
        self.issues = list(issues)
        self.docs = [Counter(tokenize(doc_text(i))) for i in self.issues]
        n = len(self.docs)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in self.docs]

    def _vec(self, counts: Counter) -> dict:
        v = {t: (1 + math.log(c)) * self.idf.get(t, math.log(1 + len(self.docs)) + 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, title: str, body: str = "", k: int = 5, exclude: int | None = None) -> list[dict]:
        q = self._vec(Counter(tokenize(doc_text({"title": title, "body": body}))))
        out = []
        for issue, v in zip(self.issues, self.vecs):
            if exclude is not None and issue.get("number") == exclude:
                continue
            score = sum(w * v.get(t, 0.0) for t, w in q.items())
            shared = sorted((t for t in q if t in v and "_" not in t), key=lambda t: -q[t] * v[t])[:6]
            out.append({"number": issue["number"], "title": issue["title"], "score": round(score, 3),
                        "labels": issue.get("labels", []), "shared_terms": shared,
                        "snippet": issue.get("body", "")[:280]})
        out.sort(key=lambda r: -r["score"])
        return out[:k]


DUPLICATE_THRESHOLD = 0.15  # cosine score at/above which a match is flagged a "likely duplicate" (tuned on golden set)
