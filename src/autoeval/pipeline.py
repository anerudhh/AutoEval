# src/autoeval/pipeline.py
from autoeval.prompts import gen_prompt, critique_prompt, refine_prompt, verify_prompt
from autoeval.llm import UnslothLLM
from autoeval.critique_parser import parse_critique


class AutoEvalPipeline:
    """
    Day-3 pipeline:
    Draft -> Critique -> Refined -> Verify
    Plus: structured critique parsing and optional prompt capture.
    """

    def __init__(self):
        self.llm = UnslothLLM()

    def run(self, task: str, return_prompts: bool = False) -> dict:
        p_gen = gen_prompt(task)
        draft = self.llm.generate(
            p_gen,
            max_new_tokens=300,
            temperature=0.7,
            top_p=0.9,
        )

        p_crit = critique_prompt(task, draft)
        critique = self.llm.generate(
            p_crit,
            max_new_tokens=300,
            temperature=0.2,
            top_p=0.9,
        )

        p_ref = refine_prompt(task, draft, critique)
        refined_answer = self.llm.generate(
            p_ref,
            max_new_tokens=350,
            temperature=0.4,
            top_p=0.9,
        )

        p_ver = verify_prompt(refined_answer)
        verification = self.llm.generate(
            p_ver,
            max_new_tokens=180,
            temperature=0.2,
            top_p=0.9,
        )

        parsed = parse_critique(critique)

        out = {
            "task": task,
            "draft": draft,
            "critique": critique,
            "critique_structured": parsed,
            "refined_answer": refined_answer,
            "verification": verification,
        }

        if return_prompts:
            out["prompts"] = {
                "gen": p_gen,
                "critique": p_crit,
                "refine": p_ref,
                "verify": p_ver,
            }

        return out