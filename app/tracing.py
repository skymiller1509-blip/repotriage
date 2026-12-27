"""Tracing: always records local step timings; also exports to Future AGI (traceAI) when keys exist.

Future AGI switches on automatically when FI_API_KEY and FI_SECRET_KEY are set:
  * fi_instrumentation.register(project_name="RepoTriage", project_type=OBSERVE, eval_tags=[...])
  * traceai_openai.OpenAIInstrumentor instruments every Groq call (Groq is reached via the OpenAI SDK)
  * FITracer spans wrap the agent run (AGENT), each tool call (TOOL), guardrails (GUARDRAIL) and local evals (EVALUATOR)
  * eval_tags ask Future AGI to run its cloud evals (groundedness, hallucination, tone, PII, ...) on every trace
Without keys nothing is imported from Future AGI and the app runs exactly the same.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager

log = logging.getLogger("repotriage.tracing")

PROJECT_NAME = os.getenv("FI_PROJECT_NAME", "RepoTriage")

_state = {"init": False, "enabled": False, "provider": None, "tracer": None, "error": None, "eval_tags": []}


def fi_keys_present() -> bool:
    return bool(os.getenv("FI_API_KEY") and os.getenv("FI_SECRET_KEY"))


# Cloud evals Future AGI runs on each AGENT span (input.value = the issue, output.value = the drafted reply).
EVAL_TAG_SPECS = [
    ("GROUNDEDNESS", "AGENT", {"input": "input.value", "output": "output.value"}),
    ("DETECT_HALLUCINATION", "AGENT", {"input": "input.value", "output": "output.value"}),
    ("TASK_COMPLETION", "AGENT", {"input": "input.value", "output": "output.value"}),
    ("TONE", "AGENT", {"input": "output.value"}),
    ("IS_POLITE", "AGENT", {"input": "output.value"}),
    ("PII", "AGENT", {"input": "output.value"}),
    ("TOXICITY", "AGENT", {"input": "output.value"}),
    ("EVALUATE_FUNCTION_CALLING", "LLM", {"input": "input.value", "output": "output.value"}),
]


def _build_eval_tags():
    if os.getenv("FI_EVAL_TAGS", "1") in ("0", "false", "no"):
        return []
    from fi_instrumentation.fi_types import EvalName, EvalSpanKind, EvalTag, EvalTagType, ModelChoices

    tags = []
    for name, kind, mapping in EVAL_TAG_SPECS:
        try:
            tags.append(EvalTag(type=EvalTagType.OBSERVATION_SPAN, value=EvalSpanKind[kind],
                                eval_name=EvalName[name], model=ModelChoices.TURING_FLASH,
                                mapping=mapping, custom_eval_name=f"repotriage_{name.lower()}"))
        except Exception as e:  # one bad tag must not disable tracing
            log.warning("eval tag %s skipped: %s", name, type(e).__name__)
            _state.setdefault("eval_tag_errors", []).append(f"{name}: {str(e)[:120]}")
    return tags


def init_tracing() -> dict:
    """Idempotent. Turns Future AGI tracing on when keys are present."""
    if _state["init"]:
        return status()
    _state["init"] = True
    if not fi_keys_present():
        return status()
    try:
        from fi_instrumentation import FITracer, register
        from fi_instrumentation.fi_types import ProjectType
        from traceai_openai import OpenAIInstrumentor

        tags = _build_eval_tags()
        provider = register(project_name=PROJECT_NAME, project_type=ProjectType.OBSERVE,
                            eval_tags=tags or None, verbose=False, batch=True,
                            metadata={"app": "repotriage", "llm": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")})
        OpenAIInstrumentor().instrument(tracer_provider=provider)
        _state.update(enabled=True, provider=provider, tracer=FITracer(provider.get_tracer("repotriage")),
                      eval_tags=[t.custom_eval_name for t in tags])
    except Exception as e:
        _state["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        log.warning("Future AGI tracing disabled: %s", _state["error"])
    return status()


def status() -> dict:
    return {"future_agi_keys": fi_keys_present(), "tracing_enabled": _state["enabled"],
            "project": PROJECT_NAME, "eval_tags": _state["eval_tags"], "error": _state["error"],
            "eval_tag_errors": _state.get("eval_tag_errors", [])[:3]}


def flush():
    p = _state.get("provider")
    if p is not None:
        try:
            p.force_flush(timeout_millis=4000)
        except Exception:
            pass


def _short(v, n=400):
    if v is None:
        return None
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


class Trace:
    """Collects local steps for the UI's trace panel and mirrors them as Future AGI spans when enabled."""

    def __init__(self, name: str):
        self.name = name
        self.steps: list[dict] = []
        self.t0 = time.perf_counter()
        self.trace_id = None

    @contextmanager
    def span(self, name: str, kind: str = "CHAIN", input=None, tool: dict | None = None):
        rec = {"name": name, "kind": kind, "start_ms": round((time.perf_counter() - self.t0) * 1000, 1),
               "input": _short(input), "output": None, "ms": None, "status": "ok"}
        self.steps.append(rec)
        t = time.perf_counter()
        fi_cm = None
        holder = _SpanHolder(rec)
        if _state["enabled"]:
            try:
                from fi_instrumentation.fi_types import FiSpanKindValues
                fi_cm = _state["tracer"].start_as_current_span(name, fi_span_kind=FiSpanKindValues[kind])
                holder.fi = fi_cm.__enter__()
                if input is not None:
                    holder.fi.set_input(input if isinstance(input, str) else json.dumps(input, default=str))
                if tool and kind == "TOOL":
                    holder.fi.set_tool(name=tool["name"], description=tool.get("description"),
                                       parameters=tool.get("parameters", {}))
                if self.trace_id is None:
                    self.trace_id = format(holder.fi.get_span_context().trace_id, "032x")
            except Exception as e:
                log.debug("span start failed: %s", e)
                fi_cm = None
        try:
            yield holder
        except Exception as e:
            rec["status"] = f"error: {type(e).__name__}"
            if fi_cm is not None:
                fi_cm.__exit__(type(e), e, e.__traceback__)
                fi_cm = None
            raise
        finally:
            rec["ms"] = round((time.perf_counter() - t) * 1000, 1)
            if fi_cm is not None:
                try:
                    fi_cm.__exit__(None, None, None)
                except Exception:
                    pass

    def summary(self) -> dict:
        return {"name": self.name, "total_ms": round((time.perf_counter() - self.t0) * 1000, 1),
                "steps": self.steps, "future_agi": status(), "trace_id": self.trace_id}


class _SpanHolder:
    def __init__(self, rec):
        self.rec = rec
        self.fi = None

    def output(self, value):
        self.rec["output"] = _short(value)
        if self.fi is not None:
            try:
                self.fi.set_output(value if isinstance(value, str) else json.dumps(value, default=str))
            except Exception:
                pass

    def attr(self, key, value):
        self.rec.setdefault("attrs", {})[key] = value
        if self.fi is not None:
            try:
                self.fi.set_attribute(key, value)
            except Exception:
                pass
