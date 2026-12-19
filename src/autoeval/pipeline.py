# src/autoeval/pipeline.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

from autoeval.graph import DEFAULT_MAX_RETRIES, build_graph, recursion_limit_for
from autoeval.tracing import run_config


class AutoEvalPipeline:
    """
    Draft -> Critique -> Refine -> Verify, looping back to Critique until the
    verifier passes the answer, the answer stops changing, or `max_retries`
    extra cycles are used up. Runs as a LangGraph graph (see autoeval.graph),
    traced to LangSmith when tracing is enabled (see autoeval.tracing).
    """

    def __init__(self, llm: Any = None, max_retries: int = DEFAULT_MAX_RETRIES):
        if llm is None:
            from autoeval.llm import UnslothLLM  # heavy import (torch), only when needed

            llm = UnslothLLM()
        self.llm = llm
        self.max_retries = max_retries
        self.graph = build_graph(llm)

    def run(
        self,
        task: str,
        return_prompts: bool = False,
        max_retries: Optional[int] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> dict:
        retries = self.max_retries if max_retries is None else max_retries
        config = run_config(task, retries, llm=self.llm, tags=tags, metadata=metadata)
        config["recursion_limit"] = recursion_limit_for(retries)

        state = self.graph.invoke({"task": task, "max_retries": retries}, config=config)

        out = {
            "task": task,
            "draft": state["draft"],
            # latest cycle's critique / verification
            "critique": state["critique"],
            "critique_structured": state["critique_structured"],
            "refined_answer": state["final_answer"],
            "verification": state["verification"],
            # loop outcome
            "verdict": state["verdict"],
            "iterations": state["iteration"],
            "stop_reason": state["stop_reason"],
            "history": state["history"],
        }

        if return_prompts:
            prompts = state["prompts"]
            # first prompt of each kind, matching the old {"gen", "critique", ...} shape
            first: Dict[str, str] = {}
            for p in prompts:
                first.setdefault(p["node"], p["prompt"])
            out["prompts"] = {
                "gen": first.get("generate"),
                "critique": first.get("critique"),
                "refine": first.get("refine"),
                "verify": first.get("verify"),
                "all": prompts,
            }

        return out
