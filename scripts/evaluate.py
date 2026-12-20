"""Score a checkpoint: loss, perplexity and bits per character on a text.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/shakespeare-char/best.pt
    python scripts/evaluate.py --checkpoint ... --text-file data/shakespeare/val.txt
    python scripts/evaluate.py --checkpoint ... --max-tokens 20000      # quicker, on part of the text

The text is scored in consecutive, non-overlapping windows of the model's
context length, so every token is predicted exactly once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slm.checkpoint import load_checkpoint  # noqa: E402
from slm.evaluate import bits_per_char, evaluate  # noqa: E402
from slm.tokenizer import CharTokenizer  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--text-file", type=Path,
                   help="text to score (default: the val.txt the checkpoint was trained with)")
    p.add_argument("--max-tokens", type=int, help="score only the first N tokens")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    args = p.parse_args(argv)

    model, tok, ckpt = load_checkpoint(args.checkpoint, args.device)
    text_file = args.text_file
    if text_file is None:
        data_dir = ckpt.get("train_args", {}).get("data_dir")
        if not data_dir:
            p.error("checkpoint does not record its data folder: pass --text-file")
        text_file = Path(data_dir) / "val.txt"

    text = text_file.read_text(encoding="utf-8")
    if isinstance(tok, CharTokenizer):
        text = "".join(c for c in text if c in tok.stoi)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    if args.max_tokens:
        ids = ids[: args.max_tokens + 1]

    res = evaluate(model, ids, batch_size=args.batch_size, device=args.device)
    chars = len(tok.decode(ids[1 : res["tokens"] + 1].tolist()))
    res["bits_per_char"] = bits_per_char(res["loss"], res["tokens"], chars)
    res["text_file"] = str(text_file)
    res["checkpoint_step"] = ckpt.get("step")

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"{args.checkpoint} (step {res['checkpoint_step']}) on {text_file}")
        print(f"  tokens scored  {res['tokens']:,}")
        print(f"  loss           {res['loss']:.4f} nats/token")
        print(f"  perplexity     {res['perplexity']:.2f}")
        print(f"  bits per char  {res['bits_per_char']:.3f}")
    return res


if __name__ == "__main__":
    main()
