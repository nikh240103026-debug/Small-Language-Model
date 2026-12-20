"""Validation loss and perplexity."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch.nn import functional as F

from slm.data import get_batch
from slm.model import GPT


@torch.no_grad()
def estimate_loss(
    model: GPT,
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    iters: int,
    device: str | torch.device = "cpu",
    autocast=None,
    generator: torch.Generator | None = None,
) -> float:
    """Mean loss over `iters` random batches. Cheap; used during training."""
    was_training = model.training
    model.eval()
    losses = torch.zeros(iters)
    for k in range(iters):
        x, y = get_batch(data, batch_size, block_size, device, generator)
        with autocast or nullcontext():
            _, loss = model(x, y)
        losses[k] = loss.item()
    model.train(was_training)
    return losses.mean().item()


@torch.no_grad()
def evaluate(
    model: GPT,
    data: torch.Tensor,
    block_size: int | None = None,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
    max_tokens: int | None = None,
    autocast=None,
) -> dict:
    """Exact loss over a whole split, in consecutive non-overlapping windows.

    Every token after the first is predicted exactly once, with between 0 and
    block_size - 1 tokens of context. Returns the mean loss per token (nats),
    perplexity = exp(loss), and the number of tokens scored.
    """
    block_size = block_size or model.cfg.block_size
    if max_tokens is not None:
        data = data[: max_tokens + 1]
    n_windows = (len(data) - 1) // block_size
    if n_windows == 0:
        raise ValueError(f"need more than block_size={block_size} tokens to evaluate")
    used = n_windows * block_size
    x_all = data[:used].view(n_windows, block_size)
    y_all = data[1 : used + 1].view(n_windows, block_size)

    was_training = model.training
    model.eval()
    total = 0.0
    for i in range(0, n_windows, batch_size):
        x = x_all[i : i + batch_size].to(device)
        y = y_all[i : i + batch_size].to(device)
        with autocast or nullcontext():
            logits, _ = model(x)
        total += F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        ).item()
    model.train(was_training)

    loss = total / used
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": used}


def bits_per_char(loss: float, tokens: int, chars: int) -> float:
    """Convert a per-token loss in nats to bits per character.

    Perplexity depends on the tokenizer; bits per character does not, so use it
    to compare a character-level run with a BPE run on the same text.
    """
    return loss * tokens / (chars * math.log(2))
