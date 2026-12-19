# src/autoeval/graph.py
"""
The AutoEval critique-refine-verify loop as a LangGraph state machine.

    START
      |
   generate                      draft = answer
      |
   critique  <-------------+     critiques the current answer
      |                    |     (on retries, also sees the verifier's feedback)
  [route_after_critique]   |
      |  actionable        |
      v   critique         |
   refine                  |     answer = refined answer
      |                    |
      v                    |
   verify  <-- clean ------+-- (refine skipped when the critic found nothing to fix)
      |                    |
  [route_after_verify] ----+  retry: verdict != PASS, retries left, answer still changing
      |
      v  stop
   finalize                      final_answer, stop_reason
      |
     END

Termination (checked after every verify, first match wins):
  verified     -- the verifier's last line was "VERDICT: PASS"
  no_progress  -- refine ran but returned the answer unchanged
  max_retries  -- 1 + max_retries cycles have been verified
A recursion_limit derived from max_retries is also passed to LangGraph as a
hard backstop, so a routing bug can never loop forever.
"""
from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from langgraph.graph import END, START, StateGraph

from autoeval.critique_parser import is_clean_critique, parse_critique, parse_verdict
from autoeval.prompts import critique_prompt, gen_prompt, refine_prompt, verify_prompt
from autoeval.state import (
    AutoEvalInput,
    AutoEvalOutput,
    AutoEvalState,
    IterationRecord,
    StopReason,
)
from autoeval.tracing import traced_generate

DEFAULT_MAX_RETRIES = 2

# Sampling settings per node (same values as the original linear pipeline).
GEN_PARAMS: Dict[str, Dict[str, Any]] = {
    "generate": {"max_new_tokens": 300, "temperature": 0.7, "top_p": 0.9},
    "critique": {"max_new_tokens": 300, "temperature": 0.2, "top_p": 0.9},
    "refine": {"max_new_tokens": 350, "temperature": 0.4, "top_p": 0.9},
    "verify": {"max_new_tokens": 180, "temperature": 0.2, "top_p": 0.9},
}


# ---------------------------------------------------------------------------
# Termination logic (pure functions, easy to unit test)
# ---------------------------------------------------------------------------

def _max_retries(state: AutoEvalState) -> int:
    return max(0, int(state.get("max_retries", DEFAULT_MAX_RETRIES)))


def termination_reason(state: AutoEvalState) -> Optional[StopReason]:
    """Why the loop should stop after the latest verify, or None to retry."""
    if state.get("verdict") == "pass":
        return "verified"
    if state.get("refined") and (state.get("answer") or "").strip() == (
        state.get("previous_answer") or ""
    ).strip():
        return "no_progress"
    if state.get("iteration", 0) >= 1 + _max_retries(state):
        return "max_retries"
    return None


def route_after_critique(state: AutoEvalState) -> Literal["refine", "verify"]:
    """Skip the rewrite when the critic explicitly found nothing to fix."""
    return "verify" if is_clean_critique(state["critique_structured"]) else "refine"


def route_after_verify(state: AutoEvalState) -> Literal["critique", "finalize"]:
    return "finalize" if termination_reason(state) else "critique"


def recursion_limit_for(max_retries: int) -> int:
    """Graph steps needed in the worst case, plus slack: a hard loop backstop."""
    cycles = 1 + max(0, max_retries)
    # generate + finalize + (critique, refine, verify) per cycle
    return 2 + 3 * cycles + 5


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(llm: Any):
    """
    Compile the AutoEval loop around `llm`, any object with
    `generate(prompt, max_new_tokens=..., temperature=..., top_p=...) -> str`
    (e.g. `autoeval.llm.UnslothLLM`).
    """

    def call_llm(node: str, prompt: str, iteration: int) -> str:
        return traced_generate(
            llm,
            prompt,
            **GEN_PARAMS[node],
            langsmith_extra={
                "name": f"{node}.llm",
                "metadata": {"node": node, "iteration": iteration, **GEN_PARAMS[node]},
            },
        )

    def generate(state: AutoEvalState) -> Dict[str, Any]:
        prompt = gen_prompt(state["task"])
        draft = call_llm("generate", prompt, 0)
        return {
            "draft": draft,
            "answer": draft,
            "previous_answer": None,
            "refined": False,
            "iteration": 0,
            "prompts": [{"node": "generate", "iteration": 0, "prompt": prompt}],
        }

    def critique(state: AutoEvalState) -> Dict[str, Any]:
        it = state.get("iteration", 0)
        # On a retry, hand the verifier's rejection to the critic.
        feedback = state.get("verification") if it > 0 else None
        prompt = critique_prompt(state["task"], state["answer"], verifier_feedback=feedback)
        text = call_llm("critique", prompt, it)
        return {
            "critique": text,
            "critique_structured": parse_critique(text),
            "refined": False,
            "prompts": [{"node": "critique", "iteration": it, "prompt": prompt}],
        }

    def refine(state: AutoEvalState) -> Dict[str, Any]:
        it = state.get("iteration", 0)
        prompt = refine_prompt(state["task"], state["answer"], state["critique"])
        new_answer = call_llm("refine", prompt, it)
        return {
            "previous_answer": state["answer"],
            "answer": new_answer,
            "refined": True,
            "prompts": [{"node": "refine", "iteration": it, "prompt": prompt}],
        }

    def verify(state: AutoEvalState) -> Dict[str, Any]:
        it = state.get("iteration", 0)
        prompt = verify_prompt(state["answer"], task=state["task"])
        text = call_llm("verify", prompt, it)
        verdict = parse_verdict(text)
        record: IterationRecord = {
            "iteration": it + 1,
            "critique": state["critique"],
            "critique_structured": state["critique_structured"],
            "refined": bool(state.get("refined")),
            "answer": state["answer"],
            "verification": text,
            "verdict": verdict,
        }
        return {
            "verification": text,
            "verdict": verdict,
            "iteration": it + 1,
            "history": [record],
            "prompts": [{"node": "verify", "iteration": it, "prompt": prompt}],
        }

    def finalize(state: AutoEvalState) -> Dict[str, Any]:
        return {
            "final_answer": state["answer"],
            "stop_reason": termination_reason(state) or "max_retries",
        }

    g = StateGraph(AutoEvalState, input_schema=AutoEvalInput, output_schema=AutoEvalOutput)
    g.add_node("generate", generate)
    g.add_node("critique", critique)
    g.add_node("refine", refine)
    g.add_node("verify", verify)
    g.add_node("finalize", finalize)

    g.add_edge(START, "generate")
    g.add_edge("generate", "critique")
    g.add_conditional_edges(
        "critique", route_after_critique, {"refine": "refine", "verify": "verify"}
    )
    g.add_edge("refine", "verify")
    g.add_conditional_edges(
        "verify", route_after_verify, {"critique": "critique", "finalize": "finalize"}
    )
    g.add_edge("finalize", END)

    return g.compile()
