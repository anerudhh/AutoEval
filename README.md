# AutoEval  
**A Self-Evaluating and Iterative LLM Evaluation System**

AutoEval is a modular LLM system that improves response quality through structured self-evaluation and refinement.  
Instead of producing a single answer, the system follows an iterative pipeline where an LLM generates, critiques, refines, and verifies its own outputs.

The project is designed to demonstrate LLM systems engineering, evaluation methodology, and prompt-driven agent design, rather than simple model usage or fine-tuning.

---

## Motivation

Large Language Models often produce answers that are:
- Confident but partially incorrect
- Incomplete or weakly reasoned
- Prone to hallucinations

AutoEval addresses these limitations by introducing an explicit evaluation loop, similar to human drafting and peer-review workflows.

---

## System Overview

AutoEval operates as a multi-stage pipeline, with each stage implemented as a dedicated agent.

User Task
↓
Generator → Initial Draft
↓
Critic → Error and Gap Analysis
↓
Refiner → Improved Answer
↓
Verifier → Consistency and Correctness Check
↓
Final Output

yaml
Copy code

Each agent uses a specialized prompt and can be swapped, tuned, or extended independently.

---

## Core Components

### Generator
Produces an initial response to the user task using best-effort reasoning.

### Critic
Analyzes the draft to identify:
- Logical gaps
- Missing assumptions
- Vague or unsupported claims
- Potential hallucinations

### Refiner
Incorporates critique feedback to produce a clearer, more accurate, and better-structured answer.

### Verifier (Optional)
Checks the refined output for internal consistency and factual reliability.

---

## Example Workflow

**Input**
Explain backpropagation to a beginner.

yaml
Copy code

**Processing**
1. Generate an initial explanation  
2. Critique vague or incomplete gradient-flow reasoning  
3. Refine the explanation with clearer intuition  
4. Verify conceptual correctness  

**Result**  
A significantly improved explanation with reduced ambiguity and stronger reasoning.

---

## Evaluation Strategy (Planned)

AutoEval is designed to support both qualitative and quantitative evaluation:

- Human preference comparison between baseline and AutoEval outputs
- Self-critique effectiveness
- Answer improvement score
- Hallucination reduction rate

---

## Technical Stack

- Python  
- Google Colab  
- Hugging Face Transformers  
- Unsloth (fast model loading and LoRA fine-tuning)  
- TRL (optional, for supervised fine-tuning)  
- JSON / JSONL for structured data storage  

---

## Project Structure

```text
AutoEval/
│
├── agents/
│   ├── generator.py
│   ├── critic.py
│   ├── refiner.py
│   └── verifier.py
│
├── prompts/
│   ├── generator_prompt.txt
│   ├── critic_prompt.txt
│   ├── refiner_prompt.txt
│   └── verifier_prompt.txt
│
├── data/
│   ├── train.jsonl
│   └── val.jsonl
│
├── pipeline.py
├── inference.py
├── train_lora.py
└── README.md
```
---
## Running AutoEval
Option 1: Run locally (CPU / mock mode)

This mode runs the full pipeline without requiring a GPU.
Model calls fall back to a safe mock mode, allowing development, testing, and logging.

export PYTHONPATH=src
python scripts/run_autoeval.py --task "Explain Bayes theorem like I'm 10."

Expected behavior:
Pipeline runs end-to-end
Outputs are generated in mock mode
Logs are written to data/runs.jsonl

Option 2: Run with real model inference (GPU – recommended)

For real LLM outputs, run AutoEval in a GPU-enabled environment such as Google Colab.

Typical workflow:
Clone or upload the repository to Colab
Install dependencies
Run the same command as above (no code changes required)

python scripts/run_autoeval.py --task "Explain Bayes theorem like I'm 10."

When a compatible GPU is available, AutoEval automatically uses Unsloth + LLaMA for real inference

---
## LangGraph Loop

The pipeline runs as a LangGraph state machine (`src/autoeval/graph.py`) instead of a fixed sequence:

```text
START -> generate -> critique --(actionable)--> refine -> verify --(stop)--> finalize -> END
                       ^   \--(clean critique)----------^   |
                       +--------------(retry)----------------+
```

- **Typed shared state**: `AutoEvalState` (`src/autoeval/state.py`) is a `TypedDict`. `history` (one record per cycle) and `prompts` use an `operator.add` reducer, so they build up over the run.
- **Conditional edges**:
  - `route_after_critique` skips the rewrite when the critic reports `- None` in every section.
  - `route_after_verify` loops back to `critique` until it is time to stop. On a retry, the critic is also given the verifier's feedback.
- **Termination**: the verifier ends with `VERDICT: PASS|FAIL`. The loop stops with a `stop_reason` of:
  - `verified`: the verdict is PASS.
  - `no_progress`: the refiner returned the answer unchanged.
  - `max_retries`: `1 + max_retries` cycles have run (default `max_retries=2`).

  A missing or unreadable verdict counts as a failure. A `recursion_limit` worked out from `max_retries` is a hard backstop.

```bash
python scripts/run_autoeval.py --task "Explain Bayes theorem like I'm 10." --max_retries 3
```

### LangSmith tracing

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your key>
export LANGSMITH_PROJECT=autoeval   # optional, default "autoeval"
```

Or pass `--trace` / `--no_trace` / `--langsmith_project NAME` to the script. Each task shows up as one `autoeval` trace:
- a child run for every node and routing decision;
- a nested `llm` run for every model call, with its node, iteration and sampling settings;
- metadata for the task, `max_retries` and the LLM mode.

If tracing is requested without an API key, tracing is turned off and a warning is printed.

In mock mode (no GPU/Unsloth), the verifier never prints a verdict, so every run uses up all its retries and ends with `max_retries`.

### Tests

```bash
pip install pytest && python -m pytest tests
```

---
## Design Principles

- Model-agnostic architecture
- Dataset-independent initialization
- Modular agent design
- Evaluation-driven improvement

---

## Future Extensions

- Retrieval-Augmented Generation (RAG)
- Automatic dataset creation from critiques
- Reinforcement Learning from AI Feedback (RLAIF)
- Fine-tuned LoRA adapters using Unsloth
- Web interface with traceable evaluation steps

---
