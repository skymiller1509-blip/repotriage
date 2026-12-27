# AGENTS.md
RepoTriage = GitHub issue triage agent (FastAPI + Groq + Future AGI traceAI).
- Tests: `pytest -q` · Evals: `python scripts/run_evals.py` (separate venv, requirements-evals.txt)
- Run: `uvicorn app.server:app --port 8000` (GROQ_API_KEY optional; FI_API_KEY/FI_SECRET_KEY enable Future AGI)
- Never commit keys; .env* is gitignored. Nothing may write to GitHub.
