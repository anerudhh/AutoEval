# scripts/run_autoeval.py
import argparse
import json
import os
import random
from typing import List

from autoeval.pipeline import AutoEvalPipeline
from autoeval.io import append_jsonl, now_iso
from autoeval.graph import DEFAULT_MAX_RETRIES
from autoeval.tracing import configure_tracing


def load_tasks_from_file(path: str) -> List[str]:
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                tasks.append(t)
    return tasks


def make_sft_example(prompt: str, completion: str) -> dict:
    """
    Simple SFT JSONL format:
    {"prompt": "...", "completion": "..."}
    Works across most training pipelines (TRL, HF, etc.).
    """
    return {"prompt": prompt, "completion": completion}


def main():
    parser = argparse.ArgumentParser(description="Run AutoEval (LangGraph critique-refine-verify loop).")
    parser.add_argument("--task", type=str, default=None, help="Single task to run.")
    parser.add_argument("--tasks_file", type=str, default=None, help="Path to a .txt file with one task per line.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_path", type=str, default="data/runs.jsonl")
    parser.add_argument("--make_dataset", action="store_true", help="Write SFT train/val JSONL files.")
    parser.add_argument("--train_path", type=str, default="data/train.jsonl")
    parser.add_argument("--val_path", type=str, default="data/val.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument(
        "--max_retries", type=int, default=DEFAULT_MAX_RETRIES,
        help="Extra critique-refine-verify cycles allowed after the first failed verification.",
    )
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--trace", dest="trace", action="store_true", default=None,
                       help="Enable LangSmith tracing (needs LANGSMITH_API_KEY).")
    trace.add_argument("--no_trace", dest="trace", action="store_false",
                       help="Disable LangSmith tracing even if the environment enables it.")
    parser.add_argument("--langsmith_project", type=str, default=None,
                        help="LangSmith project name (default: $LANGSMITH_PROJECT or 'autoeval').")
    args = parser.parse_args()

    tracing_on = configure_tracing(enabled=args.trace, project=args.langsmith_project)
    print(f"LangSmith tracing: {'on' if tracing_on else 'off'}")

    random.seed(args.seed)

    if not args.task and not args.tasks_file:
        raise SystemExit("Provide --task or --tasks_file")

    tasks = [args.task] if args.task else load_tasks_from_file(args.tasks_file)

    pipeline = AutoEvalPipeline(max_retries=args.max_retries)

    # If dataset mode: clear old files so each run is clean
    if args.make_dataset:
        for p in [args.train_path, args.val_path]:
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            if os.path.exists(p):
                os.remove(p)

    for idx, task in enumerate(tasks, start=1):
        print(f"\n=== Running task {idx}/{len(tasks)} ===")
        print(task)

        result = pipeline.run(task, return_prompts=True)

        # 1) Log full run
        log_record = {
            "ts": now_iso(),
            **result,
        }
        append_jsonl(args.log_path, log_record)

        # 2) Optionally create SFT examples:
        # Train generator/refiner? The best target is refined_answer.
        if args.make_dataset:
            # Use the generator prompt as the "prompt"
            sft_prompt = result["prompts"]["gen"]
            sft_completion = result["refined_answer"]

            example = make_sft_example(sft_prompt, sft_completion)

            # Split train/val
            if random.random() < args.val_ratio:
                append_jsonl(args.val_path, example)
            else:
                append_jsonl(args.train_path, example)

        # Print summary (not too spammy)
        print(f"\n--- Loop: {result['iterations']} cycle(s), verdict={result['verdict']}, "
              f"stop_reason={result['stop_reason']} ---")

        print("\n--- Refined Answer ---")
        print(result["refined_answer"][:1200])

        print("\n--- Verification ---")
        print(result["verification"][:800])

    print("\nDone.")
    print(f"Runs logged to: {args.log_path}")
    if args.make_dataset:
        print(f"Dataset written to: {args.train_path} and {args.val_path}")


if __name__ == "__main__":
    main()