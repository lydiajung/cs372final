"""LoRA supervised fine-tuning (SFT) of the eligibility model.

AI attribution: this file was generated with Claude Code (Claude Opus 5.5)
and then reviewed and tested by the eligibility owner. See ATTRIBUTION.md.

Idea
----
Prompting leaves the model frozen. Fine-tuning trains it on our task: thousands
of TREC 2021 (patient, trial) -> label examples. With LoRA we freeze all 1.5B
original weights and learn a small low-rank update next to each attention
projection:  W x  ->  W x + (alpha / r) * B A x,  with A: r x d and B: d x r,
r = 16. Only ~0.5% of parameters are trained, so it fits on one GPU.

Each training example is an *instruction*: the same zero-shot prompt we already
use (zero_shot.build_messages) as the user turn, and the correct label as the
assistant reply. The loss is computed only on the label tokens (prompt tokens
get label -100, which PyTorch's cross-entropy ignores), so the model learns to
answer the question rather than to reproduce prompts.

The training loop is written out by hand (no Hugging Face Trainer) so every
step is visible: forward pass, masked loss, backward pass, gradient
accumulation, gradient clipping, optimizer step, learning-rate schedule,
validation and early stopping.
"""

from __future__ import annotations

import contextlib
import math
import re
import random
import time
from pathlib import Path

import os

import torch
from torch.utils.data import DataLoader

# transformers >= 5 downloads optional "hub kernels" (faster GPU routines) by
# default. On the course GPU machines that download fails and the package is
# optional, so we switch the feature off before any model is loaded.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from .zero_shot import LABEL_OPTIONS, build_messages

IGNORE_INDEX = -100   # positions with this label are skipped by the loss


def autocast(device: str, amp_dtype: torch.dtype | None):
    """Run the forward pass in 16-bit where safe (matrix multiplies) and in
    float32 where needed (softmax, loss). No-op when amp_dtype is None."""
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device, dtype=amp_dtype)


def make_grad_scaler(amp_dtype: torch.dtype | None):
    """float16 gradients can underflow to 0. The scaler multiplies the loss by a
    large factor before backward and divides it out before the optimizer step,
    skipping steps whose gradients overflowed. bfloat16 / float32 do not need it."""
    enabled = amp_dtype == torch.float16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ---------------------------------------------------------------------------
# Data: turn (patient, trial, label) into token ids
# ---------------------------------------------------------------------------

def encode_example(tokenizer, patient: str, trial: dict, label: str, max_length: int) -> dict | None:
    """Token ids for prompt + label, with the loss masked on the prompt.

    Returns None if the example is longer than max_length (skipped).
    """
    prompt = tokenizer.apply_chat_template(build_messages(patient, trial), tokenize=False,
                                           add_generation_prompt=True)
    prompt_ids = tokenizer(prompt)["input_ids"]
    answer_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(answer_ids) > max_length:
        return None
    return {"input_ids": prompt_ids + answer_ids,
            "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids,
            "prompt_ids": prompt_ids, "label": label}


def make_collate_fn(pad_token_id: int):
    """Pad a batch to its longest example. Padding is masked out of both the
    attention (attention_mask = 0) and the loss (label = -100)."""
    def collate(batch: list[dict]) -> dict:
        longest = max(len(ex["input_ids"]) for ex in batch)
        input_ids, labels, attention = [], [], []
        for ex in batch:
            pad = longest - len(ex["input_ids"])
            input_ids.append(ex["input_ids"] + [pad_token_id] * pad)
            labels.append(ex["labels"] + [IGNORE_INDEX] * pad)
            attention.append([1] * len(ex["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attention)}
    return collate


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def choose_precision(device: str) -> torch.dtype | None:
    """Which 16-bit type to use for mixed-precision training (None = plain float32).

    - Newer GPUs (Ampere+) support bfloat16: same range as float32, no scaling needed.
    - Older GPUs such as the RTX 2080 Ti only have fast float16, which needs a
      GradScaler so small gradients do not underflow to zero.
    - CPU / Apple MPS: plain float32 (only used for small smoke tests).
    """
    if device != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_lora_model(model_name: str, r: int, alpha: int, dropout: float, device: str,
                    gradient_checkpointing: bool = True):
    """Base model (frozen) + trainable LoRA adapters on the attention projections.

    Mixed precision: the frozen base weights are stored in 16-bit (half the
    memory, fast tensor cores), while peft keeps the small trainable LoRA
    weights in float32 so the optimizer updates stay accurate.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    dtype = choose_precision(device) or torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

    if gradient_checkpointing:
        # Recompute activations in the backward pass instead of storing them:
        # slower, but much less GPU memory for ~1000-token prompts.
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, config).to(device)
    # Make sure the trainable LoRA weights are float32 even if the base is 16-bit.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA: training {trainable:,} of {total:,} parameters ({100 * trainable / total:.2f}%); "
          f"base weights {dtype}, LoRA weights float32")
    return model


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validation_loss(model, loader, device: str, amp_dtype: torch.dtype | None = None) -> float:
    """Mean loss on the label tokens of the validation set."""
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device, amp_dtype):
            loss = model(**batch).loss
        n = (batch["labels"] != IGNORE_INDEX).sum().item()
        total += loss.item() * n
        count += n
    model.train()
    return total / max(count, 1)


@torch.no_grad()
def validation_accuracy(model, tokenizer, examples: list[dict], device: str,
                        amp_dtype: torch.dtype | None = None) -> float:
    """Pick the label with the highest log-probability (as LabelScorer does) and
    compare with the true label."""
    model.eval()
    option_ids = {opt: tokenizer(opt, add_special_tokens=False)["input_ids"] for opt in LABEL_OPTIONS}
    correct = 0
    for ex in examples:
        scores = {}
        for opt, ids in option_ids.items():
            input_ids = torch.tensor([ex["prompt_ids"] + ids], device=device)
            with autocast(device, amp_dtype):
                logits = model(input_ids=input_ids).logits[0, len(ex["prompt_ids"]) - 1:-1].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            scores[opt] = log_probs.gather(1, torch.tensor(ids, device=device).unsqueeze(1)).sum().item()
        correct += max(scores, key=scores.get) == ex["label"]
    model.train()
    return correct / len(examples)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(model, tokenizer, train_examples: list[dict], val_examples: list[dict], out_dir: Path,
          device: str, epochs: int = 2, lr: float = 2e-4, weight_decay: float = 0.01,
          batch_size: int = 4, grad_accum: int = 4, warmup_fraction: float = 0.05,
          max_grad_norm: float = 1.0, eval_every: int = 25, patience: int = 4, seed: int = 0) -> list[dict]:
    """Train LoRA weights; keep the adapter with the lowest validation loss.

    Returns the history: one dict per evaluation with step, epoch, train/val
    loss, val accuracy and learning rate (used for the training curves).
    """
    from transformers import get_cosine_schedule_with_warmup

    amp_dtype = choose_precision(device)       # bf16 / fp16 mixed precision on GPU, else float32
    scaler = make_grad_scaler(amp_dtype)
    torch.manual_seed(seed)
    random.seed(seed)
    collate = make_collate_fn(tokenizer.pad_token_id or tokenizer.eos_token_id)
    train_loader = DataLoader(train_examples, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_examples, batch_size=batch_size, shuffle=False, collate_fn=collate)

    # One optimizer step every grad_accum batches -> effective batch = batch_size * grad_accum.
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=weight_decay)
    # Linear warm-up for the first few steps, then cosine decay to 0.
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(warmup_fraction * total_steps), total_steps)
    print(f"Training: {len(train_examples)} examples, {epochs} epochs, {total_steps} optimizer steps "
          f"(effective batch {batch_size * grad_accum}), mixed precision: {amp_dtype or 'off'}")

    history, best_val, evals_without_improvement = [], float("inf"), 0
    step, running_loss, running_n, start = 0, 0.0, 0, time.time()
    model.train()
    stop = False
    for epoch in range(epochs):
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with autocast(device, amp_dtype):
                loss = model(**batch).loss        # cross-entropy on the label tokens only
            scaler.scale(loss / grad_accum).backward()   # accumulate gradients over grad_accum batches
            running_loss += loss.item()
            running_n += 1

            if (i + 1) % grad_accum != 0 and i + 1 != len(train_loader):
                continue
            scaler.unscale_(optimizer)            # back to true gradient size before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)   # avoid exploding updates
            scaler.step(optimizer)                # skipped automatically if fp16 gradients overflowed
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            if step % eval_every == 0 or step == total_steps:
                val_loss = validation_loss(model, val_loader, device, amp_dtype)
                val_acc = validation_accuracy(model, tokenizer, val_examples, device, amp_dtype)
                record = {"step": step, "epoch": epoch + (i + 1) / len(train_loader),
                          "train_loss": running_loss / running_n, "val_loss": val_loss,
                          "val_accuracy": val_acc, "lr": scheduler.get_last_lr()[0],
                          "minutes": (time.time() - start) / 60}
                history.append(record)
                running_loss, running_n = 0.0, 0
                print(f"  step {step}/{total_steps}  train_loss {record['train_loss']:.3f}  "
                      f"val_loss {val_loss:.3f}  val_acc {val_acc:.3f}  lr {record['lr']:.2e}  "
                      f"({record['minutes']:.1f} min)")

                # Save the history after every evaluation, so a cut-off run keeps it.
                import pandas as pd
                pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

                # Early stopping: save the best adapter; stop if val loss stops improving.
                if val_loss < best_val:
                    best_val, evals_without_improvement = val_loss, 0
                    model.save_pretrained(out_dir)
                    tokenizer.save_pretrained(out_dir)
                else:
                    evals_without_improvement += 1
                    if evals_without_improvement >= patience:
                        print(f"  early stopping: val loss has not improved for {patience} evaluations")
                        stop = True
                        break
        if stop:
            break
    print(f"Best validation loss {best_val:.3f}; adapter saved to {out_dir}")
    return history


_STEP_LINE = re.compile(r"step (\d+)/\d+\s+train_loss ([\d.]+)\s+val_loss ([\d.]+)\s+"
                        r"val_acc ([\d.]+)\s+lr ([\d.e+-]+)\s+\(([\d.]+) min\)")


def history_from_log(text: str) -> list[dict]:
    """Recover the training history from the printed 'step ...' lines of a log,
    for runs that were cut off before training_history.csv was written."""
    return [{"step": int(m[1]), "train_loss": float(m[2]), "val_loss": float(m[3]),
             "val_accuracy": float(m[4]), "lr": float(m[5]), "minutes": float(m[6])}
            for m in _STEP_LINE.finditer(text)]


def plot_history(history: list[dict], path: Path) -> None:
    """Training/validation loss and validation accuracy over optimizer steps."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as err:   # e.g. matplotlib/numpy version clash on a shared machine
        print(f"  (skipping plot: {err})")
        return
    steps = [h["step"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(steps, [h["train_loss"] for h in history], marker="o", label="train")
    ax1.plot(steps, [h["val_loss"] for h in history], marker="o", label="validation")
    ax1.set(xlabel="optimizer step", ylabel="loss (label tokens)", title="LoRA SFT loss")
    ax1.legend()
    ax2.plot(steps, [h["val_accuracy"] for h in history], marker="o", color="tab:green")
    ax2.axhline(1 / 3, linestyle="--", color="gray", label="chance (balanced)")
    ax2.set(xlabel="optimizer step", ylabel="accuracy", title="Validation accuracy (2021 held-out patients)",
            ylim=(0, 1))
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  saved training curves to {path}")
