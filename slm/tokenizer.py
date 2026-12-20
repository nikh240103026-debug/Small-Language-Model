"""Tokenizers: a character-level tokenizer and a small byte-level BPE.

Both share the same interface:

    tok = CharTokenizer.train(text)          # or BPETokenizer.train(text, vocab_size=1024)
    ids = tok.encode("hello")
    text = tok.decode(ids)
    tok.save("tokenizer.json")
    tok = load_tokenizer("tokenizer.json")

Only the Python standard library is used.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Splits text into word-like chunks before BPE, so merges never cross a word
# boundary. Simplified from GPT-2: a leading space stays attached to the word.
_PRETOKENIZE = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"""
)


class CharTokenizer:
    """One token per distinct character seen in the training text."""

    kind = "char"

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[c] for c in text]
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")


class BPETokenizer:
    """Byte-level byte-pair encoding.

    The base vocabulary is the 256 byte values, so any text can be encoded,
    including characters never seen in training. Training learns
    ``vocab_size - 256`` merges, most frequent pair first.
    """

    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, text: str, vocab_size: int = 1024, verbose: bool = False) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the byte alphabet)")

        # Work on unique chunks with their counts: far fewer than total chunks.
        chunk_counts = Counter(_PRETOKENIZE.findall(text))
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        counts = list(chunk_counts.values())

        merges: list[tuple[int, int]] = []
        for step in range(vocab_size - 256):
            pair_counts: Counter = Counter()
            for w, c in zip(words, counts):
                for pair in zip(w, w[1:]):
                    pair_counts[pair] += c
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)
            new_id = 256 + step
            merges.append(best)
            words = [_merge(w, best, new_id) if len(w) > 1 else w for w in words]
            if verbose and (step + 1) % 100 == 0:
                print(f"  merge {step + 1}/{vocab_size - 256}: {best} (count {pair_counts[best]})")
        return cls(merges)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            # Apply the earliest-learned merge present in the chunk.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            rank = self.ranks.get(pair)
            if rank is None:
                break
            ids = _merge(ids, pair, 256 + rank)
        if len(self._cache) < 100_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in _PRETOKENIZE.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        return cls([tuple(m) for m in d["merges"]])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def load_tokenizer(path: str | Path) -> CharTokenizer | BPETokenizer:
    return tokenizer_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def tokenizer_from_dict(d: dict) -> CharTokenizer | BPETokenizer:
    """Rebuild a tokenizer from its ``to_dict()`` form (as stored in checkpoints)."""
    kinds = {"char": CharTokenizer, "bpe": BPETokenizer}
    if d.get("kind") not in kinds:
        raise ValueError(f"unknown tokenizer kind: {d.get('kind')!r}")
    return kinds[d["kind"]].from_dict(d)
