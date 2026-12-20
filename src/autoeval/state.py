# src/autoeval/state.py
"""
Typed shared state for the LangGraph critique-refine-verify loop.

Every node receives the full `AutoEvalState` and returns a partial update.
Plain keys are overwritten by each update; keys annotated with a reducer
(`operator.add`) accumulate across the whole run.
"""
from __future__ import annotations

import operator
from typing import Annotated, List, Literal, Optional, TypedDict

from autoeval.critique_parser import Verdict

StopReason = Literal["verified", "max_retries", "no_progress"]


class CritiqueStructured(TypedDict):
    issues: List[str]
    missing_details: List[str]
    risky_claims: List[str]
    rewrite_instructions: List[str]


class IterationRecord(TypedDict):
    """One completed critique -> (refine) -> verify cycle."""

    iteration: int
    critique: str
    critique_structured: CritiqueStructured
    refined: bool  # False when refine was skipped because the critique was clean
    answer: str
    verification: str
    verdict: Verdict


class PromptRecord(TypedDict):
    node: str
    iteration: int
    prompt: str


class AutoEvalInput(TypedDict, total=False):
    """What callers pass to `graph.invoke(...)`."""

    task: str  # required
    max_retries: int  # optional; extra cycles allowed after the first failed verify


class AutoEvalState(TypedDict, total=False):
    # ---- inputs ----
    task: str
    max_retries: int

    # ---- working values (overwritten each step) ----
    draft: str
    answer: str  # current candidate answer; draft at first, then each refinement
    previous_answer: Optional[str]  # candidate before the latest refine (progress check)
    refined: bool  # whether refine ran in the current cycle
    critique: str
    critique_structured: CritiqueStructured
    verification: str
    verdict: Verdict
    iteration: int  # number of completed verify steps

    # ---- outputs ----
    final_answer: str
    stop_reason: StopReason

    # ---- accumulated across the run ----
    history: Annotated[List[IterationRecord], operator.add]
    prompts: Annotated[List[PromptRecord], operator.add]


class AutoEvalOutput(TypedDict, total=False):
    """What `graph.invoke(...)` returns."""

    task: str
    draft: str
    final_answer: str
    critique: str
    critique_structured: CritiqueStructured
    verification: str
    verdict: Verdict
    iteration: int
    stop_reason: StopReason
    history: List[IterationRecord]
    prompts: List[PromptRecord]

