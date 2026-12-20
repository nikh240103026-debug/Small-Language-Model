"""Training checkpoints.

A checkpoint is one .pt file holding everything needed to resume training or
sample from the model:

    config        GPTConfig as a dict
    state_dict    model weights
    tokenizer     the tokenizer's to_dict() form, so a checkpoint stands alone
    optimizer     AdamW state (for resuming)
    step          number of optimizer steps taken
    best_val_loss lowest validation loss seen so far
    train_args    the training script's arguments

It has the same "config" and "state_dict" keys as GPT.save, so GPT.load also reads it.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch

from slm.model import GPT, GPTConfig
from slm.tokenizer import tokenizer_from_dict


def save_checkpoint(
    path: str | Path,
    model: GPT,
    tokenizer,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    best_val_loss: float = float("inf"),
    train_args: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # torch.compile wraps the model; save the original module's weights.
    raw = getattr(model, "_orig_mod", model)
    ckpt = {
        "config": asdict(raw.cfg),
        "state_dict": raw.state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "best_val_loss": best_val_loss,
        "train_args": train_args or {},
    }
    # Write then rename, so an interrupted save never leaves a broken file.
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Return (model, tokenizer, ckpt dict). The model is on `device` in eval mode."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tok_dict = ckpt.get("tokenizer")
    if tok_dict is None:
        raise ValueError(f"{path} has no tokenizer: it was not written by scripts/train.py")
    return model, tokenizer_from_dict(tok_dict), ckpt
