"""Generate text from a trained checkpoint.

Usage:
    python scripts/generate.py --checkpoint checkpoints/shakespeare-char/best.pt
    python scripts/generate.py --checkpoint ... --prompt "ROMEO:" --max-new-tokens 300
    python scripts/generate.py --checkpoint ... --num-samples 3 --temperature 0.7 --top-k 20 --seed 1

--temperature below 1 makes output more predictable, above 1 more varied;
0 always picks the most likely token. --top-k samples only from the k most
likely tokens.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slm.checkpoint import load_checkpoint  # noqa: E402


def main(argv=None) -> list[str]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--prompt", default="\n", help="text to continue (default: a newline)")
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40, help="0 disables top-k filtering")
    p.add_argument("--seed", type=int, help="fix the random seed for repeatable output")
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tok, _ = load_checkpoint(args.checkpoint, args.device)
    try:
        start = tok.encode(args.prompt)
    except ValueError as e:
        p.error(f"prompt cannot be encoded: {e}")
    if not start:
        p.error("prompt is empty after encoding")

    idx = torch.tensor([start] * args.num_samples, dtype=torch.long, device=args.device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k or None,
    )
    samples = [tok.decode(row.tolist()) for row in out]
    for i, text in enumerate(samples):
        if args.num_samples > 1:
            print(f"--- sample {i + 1} ---")
        print(text)
    return samples


if __name__ == "__main__":
    main()
