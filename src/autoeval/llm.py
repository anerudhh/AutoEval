# src/autoeval/llm.py
from __future__ import annotations

import torch

MODEL_NAME = "unsloth/llama-3.2-3b-instruct-bnb-4bit"
MAX_SEQ_LEN = 2048


class UnslothLLM:
    """
    Unsloth wrapper with a safe fallback when unsloth isn't available.
    This keeps the rest of your pipeline working on Windows.
    """

    def __init__(self, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = None
        self.tokenizer = None
        self._mode = "mock"

        try:
            from unsloth import FastLanguageModel  # local import so module doesn't crash

            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=MODEL_NAME,
                max_seq_length=MAX_SEQ_LEN,
                dtype=None,
                load_in_4bit=True,
            )
            FastLanguageModel.for_inference(self.model)

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            self._mode = "unsloth"
        except Exception as e:
            # Keep pipeline running even if unsloth isn't installed / supported here
            self._fallback_error = repr(e)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 300,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        # Fallback mock mode
        if self._mode != "unsloth":
    # Clean mock output: don't echo the whole prompt
            preview = prompt.splitlines()
            preview = "\n".join(preview[:12])  # small preview only
            return (
                "[MOCK MODE: Unsloth unavailable]\n"
                f"Reason: {getattr(self, '_fallback_error', 'unknown')}\n\n"
                "Prompt preview:\n"
                f"{preview}\n"
                "\n[End mock output]"
                )


        inputs = self.tokenizer(
            [prompt],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(self.device)

        do_sample = temperature is not None and temperature > 0

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                do_sample=do_sample,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return text[len(prompt):].strip() if text.startswith(prompt) else text.strip()
