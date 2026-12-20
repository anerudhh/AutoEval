# src/autoeval/tracing.py
"""
LangSmith tracing for the AutoEval graph.

LangGraph traces itself to LangSmith whenever tracing is switched on through
environment variables, so this module only has to:
  * switch tracing on/off and choose the project,
  * refuse to switch it on without an API key (otherwise every run spams
    authentication errors),
  * wrap raw LLM calls so they appear as `llm` runs nested under each node,
  * build the per-run config (name, tags, metadata) LangSmith shows.

Environment variables (both naming schemes are accepted by LangSmith):
  LANGSMITH_TRACING=true          (or LANGCHAIN_TRACING_V2=true)
  LANGSMITH_API_KEY=...           (or LANGCHAIN_API_KEY)
  LANGSMITH_PROJECT=autoeval      (or LANGCHAIN_PROJECT)
  LANGSMITH_ENDPOINT=...          (optional, for EU / self-hosted)
"""
from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional

from langsmith import traceable

DEFAULT_PROJECT = "autoeval"

_TRUE = {"1", "true", "yes", "on"}


def _env(*names: str) -> Optional[str]:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return None


def _has_api_key() -> bool:
    return _env("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY") is not None


def tracing_enabled() -> bool:
    flag = _env("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2") or ""
    return flag.strip().lower() in _TRUE and _has_api_key()


def configure_tracing(enabled: Optional[bool] = None, project: Optional[str] = None) -> bool:
    """
    Set up LangSmith tracing and return whether it is active.

    enabled=None  -> keep whatever the environment says
    enabled=True  -> turn tracing on (needs an API key in the environment)
    enabled=False -> turn tracing off for this process
    """
    if enabled is False:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    if enabled is True:
        os.environ["LANGSMITH_TRACING"] = "true"

    flag = (_env("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2") or "").strip().lower()
    if flag in _TRUE and not _has_api_key():
        warnings.warn(
            "LangSmith tracing requested but LANGSMITH_API_KEY is not set; tracing disabled.",
            stacklevel=2,
        )
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    if project:
        os.environ["LANGSMITH_PROJECT"] = project
    elif not _env("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"):
        os.environ["LANGSMITH_PROJECT"] = DEFAULT_PROJECT

    return tracing_enabled()


@traceable(run_type="llm", name="llm.generate")
def traced_generate(llm: Any, prompt: str, **gen_kwargs: Any) -> str:
    """
    Call `llm.generate(prompt, **gen_kwargs)` as a LangSmith `llm` run.

    When called inside a graph node, the run nests under that node's trace.
    Pass `langsmith_extra={"name": ..., "metadata": ...}` to label it.
    A no-op wrapper when tracing is off.
    """
    return llm.generate(prompt, **gen_kwargs)


def run_config(
    task: str,
    max_retries: int,
    llm: Any = None,
    run_name: str = "autoeval",
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the RunnableConfig passed to `graph.invoke` (shows up in LangSmith)."""
    md: Dict[str, Any] = {
        "task": task,
        "max_retries": max_retries,
        "llm_class": type(llm).__name__ if llm is not None else None,
        "llm_mode": getattr(llm, "_mode", None),
    }
    model_name = getattr(llm, "model_name", None)
    if model_name:
        md["ls_model_name"] = model_name
    if metadata:
        md.update(metadata)

    return {
        "run_name": run_name,
        "tags": ["autoeval", "critique-refine-verify", *(tags or [])],
        "metadata": md,
    }
