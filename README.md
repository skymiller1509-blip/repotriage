# RepoTriage

**An issue triage agent for open-source maintainers, with a human approval gate and Future AGI observability.**

For every incoming GitHub issue, RepoTriage:

1. **Finds likely duplicates** among existing issues, each with a similarity score and a one-line explanation.
2. **Suggests labels** (type: `bug` / `feature` / `question` / `docs`, plus `priority:high|medium|low`) with a reason for each.
3. **Drafts a friendly first reply** that thanks the reporter, points to the duplicate if there is one, and asks for missing details.

Nothing is ever posted on its own. A maintainer **approves, edits or rejects** every draft. In this demo, approved replies go to a *simulated* outbox, and the app has no code that writes to GitHub.

**Live demo:** https://repotriage-ten.vercel.app
**Built for:** Future AGI Hacks (Geek Room), track *Engineering at enterprise scale*

![RepoTriage triage view: likely duplicate with similarity score and reason, suggested labels with reasons, drafted first reply and the human approval gate](docs/screenshot-triage.png)

<details><summary>Trace &amp; evals tab (span waterfall with timings, 7 live checks)</summary>

![RepoTriage Trace & evals tab: span waterfall with step timings and the seven live checks](docs/screenshot-trace.png)

</details>

---

## The problem

Popular repositories get hundreds of issues a week. Maintainers spend that time on the same chores: searching for the original report, tagging the issue and writing yet another "thanks, this is a duplicate of #123". That work is repetitive and error-prone, and it burns people out. Fully automated bots make it worse: they close the wrong issues and sound robotic, so contributors stop trusting them.

RepoTriage does the legwork and leaves the decision to a person. Because every agent step is traced and evaluated, a team can measure whether the agent is good enough before trusting it at scale.

## How it works

```mermaid
flowchart LR
    U[Maintainer UI<br/>issue · reasoning · approval] -->|POST /api/triage| API[FastAPI<br/>Vercel function]
    API --> AG[Agent loop<br/>Groq · openai/gpt-oss-120b]
    AG -->|tool| S[search_similar_issues<br/>TF-IDF over existing issues]
    AG -->|tool| G[get_issue]
    AG -->|tool| T[get_label_taxonomy]
    AG -->|tool| D[draft_reply / submit_triage<br/>reply review: tone · PII · fake #refs]
    AG --> GR[Guardrails<br/>drop ungrounded duplicates,<br/>clamp labels to taxonomy,<br/>redact PII]
    GR --> EV[Live evals<br/>7 deterministic checks]
    EV --> U
    U -->|Approve / Edit / Reject| OB[(Simulated outbox<br/>never posts to GitHub)]
    AG -. traceAI spans + eval tags .-> FAGI[(Future AGI<br/>Observe + Evals)]
    GH[GitHub REST API<br/>public, read-only] -.optional.-> API
```

- **Retrieval:** a dependency-free TF-IDF index (unigrams + bigrams, title weighted 3x) scores every existing issue against the new one. Scores are cosine similarities in the range 0–1.
- **Agent:** Groq `openai/gpt-oss-120b` with tool calling. The orchestrator opens every run with `search_similar_issues` and `get_label_taxonomy` as the agent's first tool calls, which saves a round-trip on the rate-limited free tier. The model can search again with other wording or read a candidate in full with `get_issue`, then calls `submit_triage`. `submit_triage` checks the reply against the reply guidelines and sends it back once for revision if it finds a problem. A typical run takes **1 LLM call and about 1.5–3 s**.
- **Grounding guardrails (enforced in code, not just the prompt):**
  - A duplicate is kept only if the search tool actually returned it during the run, and its score always comes from retrieval, never from the model.
  - Labels must come from the taxonomy: exactly one type, one priority, and no priority on questions.
  - Emails, phone numbers and tokens are redacted from the reply, and any `#123` reference that is not a flagged duplicate is reported.
- **Resilience:** if a Groq call hits a 429, the agent retries once after a short wait, then falls back to `GROQ_FALLBACK_MODEL` (`openai/gpt-oss-20b`, which has a separate quota). If that also fails, the app shows an offline heuristic triage (retrieval threshold + keyword rules) and says so in the UI. Successful agent runs are cached per instance; **Re-run triage** forces a fresh live run.
- **Human gate:** Approve / Edit / Reject. Approved items land in the outbox drawer marked *simulated*.

### Use your own repo (optional)

Switch to **GitHub repo** and enter `owner/name` (e.g. `axios/axios`). RepoTriage loads up to 60 recent open issues through the **unauthenticated** GitHub REST API (PRs are filtered out) and triages the newest against the rest. It handles 404s, private repos and the 60-requests/hour rate limit with a clear message, and it **never writes**.

## Future AGI integration

RepoTriage uses Future AGI's real SDKs. **No keys are needed to run the app.** Tracing and cloud evals switch on automatically when both env vars are set:

```bash
FI_API_KEY=...      # Future AGI → Developer → Keys
FI_SECRET_KEY=...
FI_PROJECT_NAME=RepoTriage   # optional, default "RepoTriage"
```

| Piece | Package | What it does in RepoTriage |
|---|---|---|
| Tracing | `fi-instrumentation-otel` (traceAI core) | `register(project_name="RepoTriage", project_type=OBSERVE)`; `FITracer` spans for the run (**AGENT**), every tool call (**TOOL**, with name/description/parameters), guardrails (**GUARDRAIL**) and live evals (**EVALUATOR**). Spans carry `input.value` (the issue) and `output.value` (the reply). |
| LLM auto-instrumentation | `traceAI-openai` | `OpenAIInstrumentor().instrument(tracer_provider=...)`. Groq is called through the OpenAI SDK, so every LLM call (prompt, tool calls, tokens, latency) is captured. |
| Cloud evals on every trace | `fi_instrumentation.fi_types.EvalTag` | Attached at `register(eval_tags=...)`. Future AGI runs these on each trace with `turing_flash`: **groundedness**, **detect_hallucination**, **task_completion**, **tone**, **is_polite**, **pii**, **toxicity** (on the AGENT span) and **evaluate_function_calling** (on LLM spans). |
| Offline evals | `ai-evaluation` (`fi.evals`) | `scripts/run_evals.py` uses `LocalEvaluator` metrics with no key (`contains_any`, `contains_none`, `length_between`, `one_line`, `json_schema`). With keys it also runs `Evaluator().evaluate(...)` cloud templates on every golden-set reply. |

Without keys, the UI's **Trace & evals** tab shows the same span waterfall with local timings, the tool sequence, token counts and 7 live checks, plus a "Connect Future AGI" note. With keys it shows the Future AGI trace id.

Code: [`app/tracing.py`](app/tracing.py), [`scripts/run_evals.py`](scripts/run_evals.py).

### Live checks (run locally on every triage)

| Check | Passes when |
|---|---|
| `tool_selection` | The agent searched existing issues and read the taxonomy before deciding |
| `duplicate_grounding` | Every duplicate came from the search tool's results |
| `label_validity` | Exactly one type label, and all labels are in the taxonomy |
| `reply_grounding` | The reply only references the issue itself or flagged duplicates |
| `pii_free` | The reply has no emails, phone numbers or secrets |
| `tone` | The reply thanks the reporter and has no condescending phrases |
| `reply_length` | The reply is 25–200 words |

## Evaluation results (golden set)

`scripts/golden.json` has **16 hand-labelled incoming issues** for the demo library: 12 with a known duplicate among the 40 existing issues and 4 with none. Each case lists acceptable type labels and the expected priority (questions are not graded on priority).

<!-- EVAL_TABLE_START -->
| Metric | Baseline (TF-IDF threshold + keyword labels, no LLM) | RepoTriage agent |
|---|---:|---:|
| retrieval hit@1 | 100% | 100% |
| retrieval recall@3 | 100% | 100% |
| duplicate decision accuracy | 94% | 100% |
| duplicate precision | 100% | 100% |
| duplicate recall | 92% | 100% |
| duplicate f1 | 96% | 100% |
| type label accuracy | 94% | 100% |
| priority accuracy | 92% | 92% |
| live checks pass rate | – | 100% |
| tool selection correct | – | 100% |
| median latency ms | – | 1,422 ms |
| avg tokens | – | 1990 |

**Future AGI `ai-evaluation` local metrics on the agent's 16 outputs** (offline, no key):

| Metric | Score |
|---|---:|
| reply_thanks_reporter (contains_any) | 100% |
| reply_no_condescension (contains_none) | 100% |
| reply_length_ok (length_between) | 100% |
| dup_explanations_one_line (one_line) | 100% |
| triage_payload_schema (json_schema) | 100% |

_Generated 2026-12-27 10:30 UTC. Agent cases: 14 ran on `openai/gpt-oss-120b` and 2 on `openai/gpt-oss-20b`: the run hit Groq's 10-requests/minute free-tier limit and the agent used its fallback model, exactly as it does in production._

**Read these numbers with care.** The set is small (16 cases), and the same author wrote it together with the seeded issues, so it is in-distribution and optimistic. What it does show is where the LLM adds value over plain retrieval. The baseline misses #147 (an SSE request whose lexical overlap with the NDJSON/streaming request #130 is below the threshold) and mislabels a feature request as a question. The agent gets both right because it judges meaning rather than word overlap. Future AGI cloud evals (groundedness, hallucination, tone…) will be added once keys are available.
<!-- EVAL_TABLE_END -->

## Run locally

```bash
git clone https://github.com/skymiller1509-blip/repotriage && cd repotriage
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env    # add GROQ_API_KEY (optional: FI_API_KEY / FI_SECRET_KEY)
set -a && . ./.env && set +a
uvicorn app.server:app --reload --port 8000   # open http://localhost:8000
```

Without `GROQ_API_KEY` the app still works in offline heuristic mode.

```bash
pytest -q                                    # unit tests for retrieval, labels, guardrails, evals, GitHub parsing
python -m venv .venv-evals && . .venv-evals/bin/activate
pip install -r requirements-evals.txt         # ai-evaluation pins openai<2, so it gets its own venv
python scripts/run_evals.py                  # baseline vs agent + Future AGI metrics
```

**Deploy:** `vercel deploy --prod`. The app is a single Python serverless function (`api/index.py` + the rewrite in `vercel.json`). Set `GROQ_API_KEY`, and optionally `FI_API_KEY`/`FI_SECRET_KEY`, in the project's environment variables.

## Project layout

```
api/index.py            Vercel entrypoint
app/server.py           FastAPI routes (/api/triage, /api/decision, /api/github, /api/status, /api/golden)
app/agent.py            Groq tool-calling loop, tools, model fallback, heuristic fallback
app/search.py           TF-IDF issue index
app/guardrails.py       grounding/label/PII validation + live evals (pure functions)
app/taxonomy.py         label taxonomy + keyword baseline
app/tracing.py          local trace recorder + Future AGI traceAI/eval-tag wiring
app/github.py           read-only public issue fetch with rate-limit handling
app/data/               seeded demo repo (40 issues), inbox (16 issues), latest eval results
app/web/index.html      the dashboard (vanilla HTML/CSS/JS)
scripts/golden.json     labelled golden set
scripts/run_evals.py    offline evaluation
tests/                  pytest suite
```

## What is real and what is simulated

- **Real:** the Groq LLM agent and its tool calls, TF-IDF retrieval, guardrails, live checks, the Future AGI SDK integration (it activates as soon as keys are set), read-only GitHub fetching, and the golden-set metrics.
- **Simulated:** posting. Approve/Edit only adds the reply and labels to an in-memory outbox (per server instance, also remembered in your browser). No GitHub write API is ever called.
- **Fictional:** `nimbusdev/nimbus-fetch` and its 56 issues were written for this demo to resemble a typical JS HTTP-client tracker. Any resemblance to a real project is coincidental.
- **Not yet verified:** Future AGI cloud evals and trace export have not run against a live Future AGI account, because the author's account is still on the early-access waitlist. With placeholder keys, the exporter reaches `api.futureagi.com` and gets a 401, which confirms the wiring. Real numbers will be added once keys arrive.
- **Free-tier limits:** the hosted demo runs on Groq's free tier (about 10 requests/minute, 100/day per model). When the limit is hit, the app falls back to a second model and then to the heuristic mode, and says so on screen.

## License

MIT
