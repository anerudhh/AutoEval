# src/autoeval/prompts.py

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


def critique_prompt(task: str, draft: str) -> str:
    return f"""{CRITIQUE_RUBRIC}

TASK:
{task}

DRAFT:
{draft}

Now produce the critique in the required format.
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


def verify_prompt(refined_answer: str) -> str:
    return f"""You are a verifier.
Check the answer for:

- Factual correctness
- Internal consistency
- Unsupported or risky claims

Answer briefly using bullet points.

ANSWER:
{refined_answer}
"""
