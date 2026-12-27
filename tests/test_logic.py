import json
from pathlib import Path

import pytest

from app.agent import check_reply, heuristic_triage
from app.github import GitHubError, parse_repo
from app.guardrails import find_pii, live_evals, redact_pii, validate_triage
from app.search import DUPLICATE_THRESHOLD, IssueIndex, tokenize
from app.taxonomy import heuristic_labels

ROOT = Path(__file__).resolve().parent.parent
SEED = json.loads((ROOT / "app/data/issues.json").read_text())["issues"]
INBOX = {i["number"]: i for i in json.loads((ROOT / "app/data/inbox.json").read_text())["issues"]}
GOLD = json.loads((ROOT / "scripts/golden.json").read_text())["cases"]
CORPUS = {i["number"] for i in SEED}


@pytest.fixture(scope="module")
def index():
    return IssueIndex(SEED)


def test_seed_data_shape():
    assert 35 <= len(SEED) <= 45
    assert len({i["number"] for i in SEED}) == len(SEED)
    assert all(g["number"] in INBOX for g in GOLD)
    assert all(g["expected_duplicate"] in CORPUS for g in GOLD if g["expected_duplicate"])


def test_tokenize_stems_and_bigrams():
    toks = tokenize("Retries ignore the Retry-After header")
    assert "retri" in toks or "retry" in toks
    assert any("_" in t for t in toks)
    assert "the" not in toks


def test_search_finds_known_duplicates_top3(index):
    for g in GOLD:
        if g["expected_duplicate"]:
            i = INBOX[g["number"]]
            top = [h["number"] for h in index.search(i["title"], i["body"], k=3)]
            assert g["expected_duplicate"] in top, (g["number"], top)


def test_search_scores_sorted_and_exclude(index):
    hits = index.search("Retry-After 429 ignored", k=5, exclude=101)
    assert all(h["number"] != 101 for h in hits)
    assert [h["score"] for h in hits] == sorted([h["score"] for h in hits], reverse=True)
    assert 0 <= hits[0]["score"] <= 1


def test_heuristic_labels_basic():
    assert heuristic_labels("How do I upload a file?", "")["type"] == "question"
    assert heuristic_labels("Typo in README", "The docs have a typo")["type"] == "docs"
    lab = heuristic_labels("Token leak on redirect", "security problem: credential leak")
    assert lab["type"] == "bug" and lab["priority"] == "priority:high"
    assert heuristic_labels("How do I do X?", "")["priority"] is None


def test_validate_drops_ungrounded_duplicates_and_overrides_scores():
    raw = {"duplicates": [{"number": 101, "explanation": "same\nsecond line", "confidence": "high"},
                          {"number": 999, "explanation": "invented"}],
           "labels": [{"name": "bug", "reason": "r"}], "reply": "Thanks! See #101."}
    res, fixes = validate_triage(raw, {101: 0.42}, CORPUS, 141)
    assert [d["number"] for d in res["duplicates"]] == [101]
    assert res["duplicates"][0]["score"] == 0.42
    assert res["duplicates"][0]["explanation"] == "same"
    assert any("999" in f for f in fixes)


def test_validate_labels_taxonomy_and_single_type():
    raw = {"duplicates": [], "labels": [{"name": "Bug", "reason": ""}, {"name": "feature", "reason": ""},
                                        {"name": "wontfix", "reason": ""}, {"name": "priority:high", "reason": ""},
                                        {"name": "priority:low", "reason": ""}], "reply": "Thanks"}
    res, fixes = validate_triage(raw, {}, CORPUS, 1)
    assert [l["name"] for l in res["labels"]] == ["bug", "priority:high"]
    assert len(fixes) == 3


def test_validate_question_has_no_priority():
    raw = {"duplicates": [], "labels": [{"name": "question", "reason": ""}, {"name": "priority:low", "reason": ""}], "reply": "x"}
    res, _ = validate_triage(raw, {}, CORPUS, 1)
    assert [l["name"] for l in res["labels"]] == ["question"]


def test_validate_flags_reply_refs_and_redacts_pii():
    raw = {"duplicates": [], "labels": [{"name": "bug", "reason": ""}],
           "reply": "Thanks! Email me at jane@example.com, also see #120. Key " + "ghp" + "_" + "abcdefghijklmnopqrstuvwxyz1234"}
    res, fixes = validate_triage(raw, {}, CORPUS, 141)
    assert "jane@example.com" not in res["reply"] and "ghp_" not in res["reply"]
    assert any("#120" in f for f in fixes)


def test_pii_detection():
    assert find_pii("call +1 (415) 555-0100 please") == ["phone"]
    assert find_pii("version 3.2.1 on node 20") == []
    assert "email" in find_pii("me@x.io")
    assert "[email redacted]" in redact_pii("me@x.io")


def test_check_reply_tool():
    bad = check_reply("Obviously, see #9999.", {101})
    assert not bad["ok"] and len(bad["problems"]) >= 3
    good = check_reply("Thanks for the detailed report! This looks like the same root cause as #101, so we'll track it "
                       "there. Please add any extra details, such as your runtime version, on that issue. "
                       "If it turns out to be different, let us know.", {101})
    assert good["ok"], good["problems"]


def test_live_evals_all_pass_for_clean_result():
    res = {"duplicates": [{"number": 101, "score": 0.3}], "labels": [{"name": "bug"}, {"name": "priority:high"}],
           "reply": "Thanks for reporting! This matches #101; please follow that issue and add your details there so "
                    "we keep the discussion in one place. We appreciate the clear repro steps."}
    ev = live_evals(res, ["search_similar_issues", "get_label_taxonomy", "submit_triage"], {101: 0.3}, CORPUS, 141)
    assert all(e["passed"] for e in ev), [e for e in ev if not e["passed"]]


def test_live_evals_catch_skipped_search():
    res = {"duplicates": [], "labels": [{"name": "bug"}], "reply": "ok"}
    ev = {e["name"]: e["passed"] for e in live_evals(res, ["submit_triage"], {}, CORPUS, 1)}
    assert not ev["tool_selection"] and not ev["tone"] and not ev["reply_length"]


def test_heuristic_triage_end_to_end(index):
    repo_index = index
    out = heuristic_triage(INBOX[143], repo_index)
    res, _ = validate_triage(out["raw"], out["retrieved"], CORPUS, 143)
    assert res["duplicates"][0]["number"] == 107
    assert res["duplicates"][0]["score"] >= DUPLICATE_THRESHOLD


def test_parse_repo():
    assert parse_repo("vercel/next.js") == ("vercel", "next.js")
    assert parse_repo("https://github.com/sindresorhus/ky") == ("sindresorhus", "ky")
    with pytest.raises(GitHubError):
        parse_repo("not a repo")
    with pytest.raises(GitHubError):
        parse_repo("../../etc/passwd")


class _FakeResp:
    def __init__(self, status, headers=None, data=None):
        self.status_code, self.headers, self._data = status, headers or {}, data or []

    def json(self):
        return self._data


def test_github_rate_limit_is_graceful(monkeypatch):
    import app.github as gh
    gh._cache.clear()
    monkeypatch.setattr(gh, "_get", lambda url, page: _FakeResp(403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "9999999999"}))
    with pytest.raises(GitHubError) as e:
        gh.fetch_issues("octo/repo")
    assert e.value.status == 429 and "rate limit" in str(e.value)


def test_github_filters_pull_requests(monkeypatch):
    import app.github as gh
    gh._cache.clear()
    data = [{"number": n, "title": f"t{n}", "body": "b", "labels": [], "user": {"login": "u"}, "created_at": "2026-01-01T00:00:00Z",
             "comments": 0, "html_url": f"https://github.com/o/r/issues/{n}"} for n in range(1, 6)]
    data.append({"number": 99, "title": "a PR", "pull_request": {}})
    monkeypatch.setattr(gh, "_get", lambda url, page: _FakeResp(200, {}, data))
    out = gh.fetch_issues("o/r")
    assert [i["number"] for i in out["issues"]] == [1, 2, 3, 4, 5]
