"""A small wrapper around a pretrained, instruction-tuned language model.

AI attribution: this file was generated with the help of Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

Why a wrapper? Every eligibility method in this project (zero-shot, few-shot,
chain-of-thought, and later the LoRA fine-tuned model) needs the same three
steps: load a model, turn chat messages into a prompt, and generate text.
Putting them in one class means each method only has to write its prompt.

Usage:
    llm = LocalLLM("Qwen/Qwen2.5-0.5B-Instruct")
    reply = llm.chat([{"role": "user", "content": "Say hi"}])
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Small enough for a laptop (~1 GB). On a GPU, try "Qwen/Qwen2.5-1.5B-Instruct"
# or "Qwen/Qwen2.5-3B-Instruct" for better quality.
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    """Use a CUDA GPU if present, then Apple Silicon (mps), else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LocalLLM:
    """Load a Hugging Face chat model once and generate replies from messages."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        self.model_name = model_name
        self.device = device or pick_device()
        # Half precision halves memory on GPU/MPS; CPU needs float32.
        dtype = torch.float32 if self.device == "cpu" else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    def build_prompt(self, messages: list[dict]) -> str:
        """Turn [{"role": ..., "content": ...}] into the exact text the model was
        trained on (each model family has its own special tokens for turns)."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self.tokenizer(self.build_prompt(messages))["input_ids"])

    @torch.no_grad()
    def chat(self, messages: list[dict], max_new_tokens: int = 64,
             temperature: float = 0.0) -> str:
        """Generate a reply. temperature=0 means greedy decoding, which makes
        results deterministic and therefore comparable across prompt designs."""
        prompt = self.build_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
            **sampling,
        )
        # Only decode the newly generated tokens, not the prompt we fed in.
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
