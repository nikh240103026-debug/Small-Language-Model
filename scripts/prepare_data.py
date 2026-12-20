"""Download a small text dataset and split it into train / validation files.

Usage:
    python scripts/prepare_data.py                       # Tiny Shakespeare (~1 MB)
    python scripts/prepare_data.py --dataset tinystories # TinyStories validation file (~19 MB)
    python scripts/prepare_data.py --dataset tinystories --full  # full TinyStories train file (~1.9 GB)

Outputs go to data/<dataset>/:
    raw.txt    the downloaded text, unchanged
    train.txt  first (1 - val_fraction) of the text
    val.txt    the rest

Only the Python standard library is used, so this runs before `pip install`.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

DATASETS = {
    "shakespeare": {
        "url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "split_on": None,  # one continuous text: split by characters
    },
    "tinystories": {
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt",
        "full_url": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
        "split_on": "<|endoftext|>",  # split between stories so none is cut in half
    },
}

ROOT = Path(__file__).resolve().parent.parent


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"Already downloaded: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    tmp.rename(dest)


def split_text(text: str, val_fraction: float, separator: str | None) -> tuple[str, str]:
    if separator is None:
        cut = int(len(text) * (1 - val_fraction))
        return text[:cut], text[cut:]
    docs = [d.strip() for d in text.split(separator) if d.strip()]
    cut = int(len(docs) * (1 - val_fraction))
    joiner = f"\n{separator}\n"
    return joiner.join(docs[:cut]) + joiner, joiner.join(docs[cut:]) + joiner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="shakespeare")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="share of data held out for validation")
    parser.add_argument("--full", action="store_true", help="TinyStories only: use the full ~1.9 GB train file")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")

    spec = DATASETS[args.dataset]
    url = spec.get("full_url") if args.full else spec["url"]
    if url is None:
        parser.error(f"--full is not available for {args.dataset}")

    out = args.out_dir / args.dataset
    raw = out / "raw.txt"
    download(url, raw)

    text = raw.read_text(encoding="utf-8")
    train, val = split_text(text, args.val_fraction, spec["split_on"])
    (out / "train.txt").write_text(train, encoding="utf-8")
    (out / "val.txt").write_text(val, encoding="utf-8")

    print(f"{args.dataset}: {len(text):,} chars, {len(set(text))} unique characters")
    print(f"  train.txt  {len(train):,} chars")
    print(f"  val.txt    {len(val):,} chars")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
