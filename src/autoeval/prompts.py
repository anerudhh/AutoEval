# src/autoeval/prompts.py
from __future__ import annotations

CRITIQUE_RUBRIC = """You are a strict but helpful reviewer.
Evaluate the DRAFT using this rubric and output exactly these sections:

1) Issues:
- bullets

2) Missing details:
- bullets

3) Risky/possibly false claims:
- bullets

4) Rewrite instructions:
- bullets

Be concise and specific.
"""


def gen_prompt(task: str) -> str:
    return f"""You are a helpful assistant.
TASK:
{task}

Write a clear, direct answer.
"""


def critique_prompt(task: str, draft: str, verifier_feedback: str | None = None) -> str:
    feedback = ""
    if verifier_feedback:
        feedback = f"""
A VERIFIER rejected the previous version of this answer with this feedback.
Make sure your critique covers every point it raised:
{verifier_feedback}
"""
    return f"""{CRITIQUE_RUBRIC}

TASK:
{task}

DRAFT:
{draft}
{feedback}
Now produce the critique in the required format.
If a section has nothing to report, write "- None".
"""


def refine_prompt(task: str, draft: str, critique: str) -> str:
    return f"""You are an expert editor.
TASK:
{task}

DRAFT:
{draft}

CRITIQUE:
{critique}

Rewrite the answer to address the critique.
Return ONLY the improved final answer.
"""


def verify_prompt(refined_answer: str, task: str | None = None) -> str:
    task_block = f"TASK:\n{task}\n\n" if task else ""
    return f"""You are a verifier.
Check the answer for:

- Factual correctness
- Internal consistency
- Unsupported or risky claims
- Whether it fully answers the task

Answer briefly using bullet points.
Then, on the last line, write exactly one of:
VERDICT: PASS
VERDICT: FAIL

{task_block}ANSWER:
{refined_answer}
"""
