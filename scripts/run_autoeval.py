# scripts/run_autoeval.py
import sys
from autoeval.pipeline import AutoEvalPipeline

if __name__ == "__main__":
    # If you pass a task via command line, use it.
    # Otherwise match your Colab example task.
    task = " ".join(sys.argv[1:]).strip()
    if not task:
        task = "Explain precision vs recall with an example."

    pipe = AutoEvalPipeline()
    out = pipe.run(task)

    print("\n=== DRAFT ===\n", out["draft"])
    print("\n=== CRITIQUE ===\n", out["critique"])
    print("\n=== FINAL ===\n", out["final"])
