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

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# transformers >= 5 downloads optional "hub kernels" (faster GPU routines) by
# default. On the course GPU machines that download fails and the package is
# optional, so we switch the feature off before any model is loaded.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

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

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 adapter_path: str | None = None):
        """adapter_path: optional folder with LoRA weights trained by lora.py.
        The adapter is merged into the base weights (W + B·A) so inference runs
        exactly like a normal model, with no extra cost."""
        self.model_name = model_name
        self.device = device or pick_device()
        # Half precision halves memory on GPU/MPS; CPU needs float32.
        dtype = torch.float32 if self.device == "cpu" else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path).merge_and_unload()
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

    @torch.no_grad()
    def score_options(self, messages: list[dict], options: list[str]) -> dict[str, float]:
        """Return the log-probability the model assigns to each option as its reply.

        Instead of letting the model write freely, we ask: "if your answer were
        exactly this string, how likely would it be?" For an option made of
        tokens t1..tn this is
            log P(t1 | prompt) + log P(t2 | prompt, t1) + ... + log P(tn | prompt, t1..tn-1)
        computed from a single forward pass over prompt + option.
        """
        prompt_ids = self.tokenizer(self.build_prompt(messages), return_tensors="pt")["input_ids"]
        scores = {}
        for option in options:
            option_ids = self.tokenizer(option, add_special_tokens=False, return_tensors="pt")["input_ids"]
            input_ids = torch.cat([prompt_ids, option_ids], dim=1).to(self.device)

            # The output at position i predicts token i+1, so the option's tokens
            # are predicted by the positions just before each of them.
            start = prompt_ids.shape[1]
            targets = input_ids[0, start:]

            # Memory note: the full model output would be a [sequence_length x
            # vocab_size] table (~1000 x 152k numbers, over 1 GB in float32).
            # We only need the few positions that predict the option's tokens,
            # so we run the transformer body, then apply the final vocabulary
            # layer (lm_head) to just those positions.
            hidden = self.model.base_model(input_ids).last_hidden_state[0, start - 1:-1]
            logits = self.model.get_output_embeddings()(hidden).float()   # [n_option_tokens, vocab_size]
            log_probs = torch.log_softmax(logits, dim=-1)
            scores[option] = log_probs.gather(1, targets.unsqueeze(1)).sum().item()
        return scores
