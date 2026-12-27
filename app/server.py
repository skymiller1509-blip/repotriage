"""FastAPI app: static UI + JSON API. Nothing here can write to GitHub."""
from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import agent
from .github import GitHubError, fetch_issues
from .search import IssueIndex
from .tracing import init_tracing, status as tracing_status

ROOT = Path(__file__).parent
WEB = ROOT / "web"
DATA = ROOT / "data"

app = FastAPI(title="RepoTriage", docs_url="/api/docs", openapi_url="/api/openapi.json")


def _load_demo() -> dict:
    seed = json.loads((DATA / "issues.json").read_text())
    inbox = json.loads((DATA / "inbox.json").read_text())["issues"]
    return {"id": "demo", "name": seed["repo"], "description": seed["description"], "issues": seed["issues"],
            "inbox": inbox, "source": "demo", "index": IssueIndex(seed["issues"])}


REPOS: dict[str, dict] = {"demo": _load_demo()}
OUTBOX: deque = deque(maxlen=200)
CACHE: dict[str, tuple[float, dict]] = {}  # per-instance cache of agent runs (Groq free tier is rate-limited)
CACHE_TTL = 6 * 3600


def _get_repo(repo_id: str) -> dict:
    if repo_id in REPOS:
        return REPOS[repo_id]
    if repo_id.startswith("gh:"):
        try:
            data = fetch_issues(repo_id[3:])
        except GitHubError as e:
            raise HTTPException(e.status, str(e))
        data["index"] = IssueIndex(data["issues"])
        REPOS[repo_id] = data
        return data
    raise HTTPException(404, "unknown repo")


def _public(repo: dict) -> dict:
    return {"id": repo["id"], "name": repo["name"], "description": repo.get("description", ""),
            "source": repo["source"], "issue_count": len(repo["issues"]), "inbox": repo["inbox"],
            "existing": [{"number": i["number"], "title": i["title"], "labels": i.get("labels", [])}
                         for i in repo["issues"]]}


@app.on_event("startup")
def _startup():
    init_tracing()


@app.get("/api/status")
def api_status():
    return {"groq_configured": agent.groq_configured(), "model": agent.MODEL, **tracing_status(),
            "posting": "simulated (drafts only, nothing is ever posted to GitHub)"}


@app.get("/api/repo")
def api_repo(id: str = "demo"):
    return _public(_get_repo(id))


class GHReq(BaseModel):
    repo: str = Field(..., max_length=160)


@app.post("/api/github")
def api_github(req: GHReq):
    try:
        data = fetch_issues(req.repo)
    except GitHubError as e:
        return JSONResponse({"error": str(e), "retry_at": e.retry_at}, status_code=e.status)
    data["index"] = IssueIndex(data["issues"])
    REPOS[data["id"]] = data
    return _public(data)


class TriageReq(BaseModel):
    repo_id: str = "demo"
    number: int | None = None
    title: str | None = Field(None, max_length=300)
    body: str | None = Field(None, max_length=6000)
    force: bool = False


@app.post("/api/triage")
def api_triage(req: TriageReq):
    repo = _get_repo(req.repo_id)
    issue = None
    if req.number is not None and not req.title:
        issue = next((i for i in repo["inbox"] + repo["issues"] if i["number"] == req.number), None)
        if not issue:
            raise HTTPException(404, "issue not found")
    elif req.title:
        issue = {"number": req.number, "title": req.title.strip(), "body": (req.body or "").strip()}
    else:
        raise HTTPException(400, "give an inbox issue number or a title/body")
    ck = hashlib.sha256(json.dumps([repo["id"], issue.get("number"), issue["title"], issue.get("body", "")]).encode()).hexdigest()
    hit = CACHE.get(ck)
    if hit and not req.force and time.time() - hit[0] < CACHE_TTL:
        return {**hit[1], "cached": True, "cached_age_s": int(time.time() - hit[0])}
    out = agent.triage(issue, repo)
    if out["mode"] == "agent":
        CACHE[ck] = (time.time(), out)
    return {**out, "cached": False}


class DecisionReq(BaseModel):
    repo_id: str = "demo"
    number: int | None = None
    action: str = Field(..., pattern="^(approve|edit|reject)$")
    reply: str | None = Field(None, max_length=4000)
    labels: list[str] = []
    duplicate_of: int | None = None
    note: str | None = Field(None, max_length=500)


@app.post("/api/decision")
def api_decision(req: DecisionReq):
    rec = {**req.model_dump(), "at": int(time.time()),
           "status": "rejected" if req.action == "reject" else "posted (simulated)",
           "note_to_judges": "Simulated outbox. RepoTriage never calls a GitHub write API."}
    OUTBOX.appendleft(rec)
    return rec


@app.get("/api/outbox")
def api_outbox():
    return list(OUTBOX)


@app.get("/api/golden")
def api_golden():
    p = ROOT / "data" / "eval_results.json"
    return json.loads(p.read_text()) if p.exists() else {"available": False}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/{path:path}")
def static(path: str):
    f = (WEB / path).resolve()
    if WEB.resolve() in f.parents and f.is_file():
        return FileResponse(f)
    return FileResponse(WEB / "index.html")
