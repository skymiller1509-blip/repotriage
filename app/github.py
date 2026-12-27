"""Read-only, unauthenticated fetch of a public repo's recent issues (GitHub REST v3). Never writes."""
from __future__ import annotations

import re
import time

import httpx

REPO_RE = re.compile(r"^(?:https?://github\.com/)?([A-Za-z0-9-]{1,39})/([A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$")
_cache: dict[str, tuple[float, dict]] = {}
CACHE_TTL = 600


class GitHubError(Exception):
    def __init__(self, message: str, status: int = 502, retry_at: int | None = None):
        super().__init__(message)
        self.status = status
        self.retry_at = retry_at


def parse_repo(text: str) -> tuple[str, str]:
    m = REPO_RE.match((text or "").strip())
    if not m:
        raise GitHubError("Use the form owner/name, e.g. vercel/next.js", 400)
    return m.group(1), m.group(2)


def _clip(s: str | None, n: int = 1500) -> str:
    s = s or ""
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    return s if len(s) <= n else s[:n] + "…"


def fetch_issues(slug: str, limit: int = 60) -> dict:
    owner, name = parse_repo(slug)
    key = f"{owner}/{name}".lower()
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return hit[1]
    url = f"https://api.github.com/repos/{owner}/{name}/issues"
    items: list = []
    for page in (1, 2):  # the issues endpoint also returns PRs; a second page usually yields enough real issues
        r = _get(url, page)
        _raise_for(r, owner, name)
        batch = r.json()
        items += [i for i in batch if "pull_request" not in i]
        if len(batch) < 100 or len(items) >= 30:
            break
    items = items[:limit]
    if len(items) < 2:
        raise GitHubError(f"{owner}/{name} has too few open issues to triage.", 422)
    return _finish(key, owner, name, items)


def _get(url: str, page: int):
    try:
        return httpx.get(url, params={"state": "open", "per_page": 100, "sort": "created", "direction": "desc", "page": page},
                         headers={"Accept": "application/vnd.github+json", "User-Agent": "repotriage-demo",
                                  "X-GitHub-Api-Version": "2022-11-28"}, timeout=15)
    except httpx.HTTPError as e:
        raise GitHubError(f"Could not reach GitHub ({type(e).__name__}).", 502)


def _raise_for(r, owner: str, name: str):
    if r.status_code in (403, 429) and (r.headers.get("x-ratelimit-remaining") == "0" or r.status_code == 429):
        reset = int(r.headers.get("x-ratelimit-reset") or 0) or None
        wait = max(0, reset - int(time.time())) if reset else 60
        raise GitHubError(f"GitHub's unauthenticated rate limit (60 requests/hour per IP) is used up. "
                          f"Try again in about {max(1, wait // 60)} min, or use the built-in demo repo.", 429, reset)
    if r.status_code == 404:
        raise GitHubError(f"{owner}/{name} was not found or is private.", 404)
    if r.status_code >= 400:
        raise GitHubError(f"GitHub answered {r.status_code}.", 502)


def _finish(key: str, owner: str, name: str, items: list) -> dict:
    issues = [{"number": i["number"], "title": i["title"], "body": _clip(i.get("body")),
               "labels": [l["name"] for l in i.get("labels", []) if isinstance(l, dict)],
               "author": (i.get("user") or {}).get("login"), "created_at": (i.get("created_at") or "")[:10],
               "comments": i.get("comments", 0), "html_url": i.get("html_url")} for i in items]
    data = {"id": f"gh:{key}", "name": f"{owner}/{name}", "issues": issues,
            "inbox": issues[:12], "source": "github", "fetched_at": int(time.time())}
    _cache[key] = (time.time(), data)
    return data
