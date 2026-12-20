"""Turn the text files from scripts/prepare_data.py into token tensors and batches."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from slm.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer

Tokenizer = CharTokenizer | BPETokenizer


def build_tokenizer(train_text: str, kind: str, vocab_size: int = 1024) -> Tokenizer:
    if kind == "char":
        return CharTokenizer.train(train_text)
    if kind == "bpe":
        return BPETokenizer.train(train_text, vocab_size=vocab_size)
    raise ValueError(f"unknown tokenizer kind: {kind!r}")


def encode_file(tok: Tokenizer, path: Path, cache: Path) -> torch.Tensor:
    """Encode a text file to a 1-D LongTensor, caching the ids next to the run.

    The cache is reused only if it is newer than both the text and the tokenizer
    file, so retraining the tokenizer or re-running prepare_data.py invalidates it.
    """
    tok_file = cache.parent / "tokenizer.json"
    fresh = (
        cache.exists()
        and cache.stat().st_mtime >= path.stat().st_mtime
        and (not tok_file.exists() or cache.stat().st_mtime >= tok_file.stat().st_mtime)
    )
    if fresh:
        ids = np.load(cache)
    else:
        text = path.read_text(encoding="utf-8")
        if isinstance(tok, CharTokenizer):
            unknown = set(text) - set(tok.stoi)
            if unknown:
                # Validation text can contain characters the training text never had.
                text = "".join(c for c in text if c in tok.stoi)
                print(f"  dropped {len(unknown)} character(s) not in the vocabulary from {path.name}")
        dtype = np.uint16 if tok.vocab_size <= 65536 else np.int32
        ids = np.array(tok.encode(text), dtype=dtype)
        np.save(cache, ids)
    return torch.from_numpy(ids.astype(np.int64))


def load_splits(
    data_dir: str | Path, run_dir: str | Path, kind: str = "char", vocab_size: int = 1024
) -> tuple[Tokenizer, torch.Tensor, torch.Tensor]:
    """Return (tokenizer, train_ids, val_ids) for data_dir/{train,val}.txt.

    The tokenizer is trained on train.txt and saved to run_dir/tokenizer.json.
    If that file already exists (for example when resuming) it is reused.
    """
    data_dir, run_dir = Path(data_dir), Path(run_dir)
    train_path, val_path = data_dir / "train.txt", data_dir / "val.txt"
    for p in (train_path, val_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found: run scripts/prepare_data.py first")
    run_dir.mkdir(parents=True, exist_ok=True)

    tok_path = run_dir / "tokenizer.json"
    if tok_path.exists():
        tok = load_tokenizer(tok_path)
        print(f"Using tokenizer {tok_path} ({tok.kind}, {tok.vocab_size} tokens)")
    else:
        print(f"Training {kind} tokenizer on {train_path}")
        tok = build_tokenizer(train_path.read_text(encoding="utf-8"), kind, vocab_size)
        tok.save(tok_path)

    train = encode_file(tok, train_path, run_dir / "train_ids.npy")
    val = encode_file(tok, val_path, run_dir / "val_ids.npy")
    return tok, train, val


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample batch_size random windows: inputs x and next-token targets y, each (B, block_size)."""
    if len(data) <= block_size:
        raise ValueError(f"split has {len(data)} tokens, need more than block_size={block_size}")
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in starts])
    if torch.device(device).type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)
