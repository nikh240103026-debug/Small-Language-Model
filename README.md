# Small Language Model

A small GPT-style language model built from scratch in PyTorch, sized to train on a laptop or a single GPU.

## Status

Data preparation, tokenizers, the GPT model, training with checkpoints, evaluation and text generation are in place.

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a CUDA build of PyTorch, follow the install command for your platform at https://pytorch.org/get-started/locally/.

## Data

`scripts/prepare_data.py` downloads a dataset and splits it into training and validation text. It uses only the Python standard library.

```bash
python scripts/prepare_data.py                                # Tiny Shakespeare, about 1 MB (default)
python scripts/prepare_data.py --dataset tinystories          # TinyStories validation file, about 19 MB
python scripts/prepare_data.py --dataset tinystories --full    # full TinyStories train file, about 1.9 GB
python scripts/prepare_data.py --val-fraction 0.05            # change the held-out share (default 0.1)
```

Files are written to `data/<dataset>/`:

| File        | Contents                                   |
|-------------|--------------------------------------------|
| `raw.txt`   | the downloaded text, unchanged             |
| `train.txt` | the first 90% of the text                  |
| `val.txt`   | the last 10% of the text                   |

Tiny Shakespeare is one continuous text, so it is split by character position. TinyStories is split between stories (on `<|endoftext|>`), so no story is cut in half. The `data/` folder is git-ignored.

### Datasets

- **Tiny Shakespeare**: about 40,000 lines of Shakespeare, from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn).
- **TinyStories**: short synthetic stories written in simple English ([Eldan and Li, 2023](https://arxiv.org/abs/2305.07759)), from [Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories).

## Tokenizers

`slm/tokenizer.py` has two tokenizers with the same interface. Both use only the standard library.

- **`CharTokenizer`**: one token per character in the training text (65 tokens for Tiny Shakespeare). Simple and a good first baseline; it cannot encode characters it never saw.
- **`BPETokenizer`**: byte-level byte-pair encoding. It starts from the 256 byte values, so it can encode any text, and learns `vocab_size - 256` merges. Text is first split into word-like chunks so merges never cross a word boundary. On Tiny Shakespeare a 512-token vocabulary trains in about 6 seconds on a CPU and averages about 2 characters per token.

```python
from slm import BPETokenizer, CharTokenizer, load_tokenizer

text = open("data/shakespeare/train.txt").read()
tok = BPETokenizer.train(text, vocab_size=512)   # or CharTokenizer.train(text)
ids = tok.encode("To be, or not to be")
assert tok.decode(ids) == "To be, or not to be"
tok.save("tokenizer.json")
tok = load_tokenizer("tokenizer.json")           # works for either kind
```

## Model

`slm/model.py` is a GPT-style decoder-only transformer: token and learned position embeddings, pre-LayerNorm blocks with causal self-attention (PyTorch's `scaled_dot_product_attention`) and a GELU MLP, and an output layer tied to the token embedding.

| Config (`GPTConfig`)                  | Char vocab (65) | BPE vocab (1024) |
|---------------------------------------|-----------------|------------------|
| 6 layers, 8 heads, 256-dim (default)  | 4.8M params     | 5.1M params      |
| 4 layers, 8 heads, 256-dim            | 3.2M params     | 3.5M params      |

The default context (`block_size`) is 256 tokens and dropout is 0.1.

```python
import torch
from slm import GPT, GPTConfig

model = GPT(GPTConfig(vocab_size=tok.vocab_size, n_layer=6))
x = torch.tensor([tok.encode("ROMEO:")])
logits, loss = model(x, targets=None)            # pass targets (B, T) to get the loss
optimizer = model.configure_optimizer(lr=3e-4)   # AdamW, decay on weight matrices only
out = model.generate(x, max_new_tokens=200, temperature=0.8, top_k=40)
print(tok.decode(out[0].tolist()))
model.save("checkpoint.pt"); model = GPT.load("checkpoint.pt")
```

## Training

`scripts/train.py` trains on `data/<dataset>/train.txt`, checks validation loss as it goes, and saves checkpoints.

```bash
python scripts/prepare_data.py                    # once
python scripts/train.py                           # char-level Tiny Shakespeare, default 4.8M model
python scripts/train.py --tokenizer bpe --vocab-size 1024
python scripts/train.py --resume                  # continue an interrupted run
```

Quick run on a laptop CPU (0.8M parameters, a few minutes):

```bash
python scripts/train.py --n-layer 4 --n-head 4 --n-embd 128 --block-size 128 --max-iters 1500 --eval-interval 500
```

On a 4-core CPU this took about 4.5 minutes and reached a validation loss of 1.90 (perplexity 6.7, 2.74 bits per character). Samples already look like a play script with speaker names, though most words are still invented. The default 4.8M model and more steps do much better, but want a GPU or a long CPU run.

What it does:

- AdamW with linear warmup then cosine decay of the learning rate (`--lr`, `--min-lr`, `--warmup-iters`), gradient clipping, and optional gradient accumulation (`--grad-accum`).
- Every `--eval-interval` steps: estimates train and validation loss on `--eval-iters` random batches, prints validation perplexity and a short text sample, and appends a row to `log.csv`.
- Picks CUDA, then Apple MPS, then CPU. On CUDA it uses bfloat16 autocast where supported (`--dtype`); `--compile` turns on `torch.compile`.
- Ctrl+C saves `last.pt` before exiting, so `--resume` picks up where it stopped.
- At the end, scores the whole validation split with `best.pt` and writes `metrics.json`.

Run `python scripts/train.py --help` for every option. Outputs go to `checkpoints/<dataset>-<tokenizer>/` (git-ignored), or `--out-dir`:

| File             | Contents                                                       |
|------------------|----------------------------------------------------------------|
| `best.pt`        | checkpoint with the lowest validation loss                     |
| `last.pt`        | checkpoint at the latest evaluation, used by `--resume`        |
| `tokenizer.json` | the tokenizer trained on `train.txt` (also stored in each checkpoint) |
| `log.csv`        | step, train loss, val loss, val perplexity, learning rate, time |
| `metrics.json`   | final full-split validation loss, perplexity and bits per character |

A checkpoint holds the model config and weights, the tokenizer, the optimizer state, the step and the run's arguments, so it is all `generate.py` and `evaluate.py` need. `GPT.load` also reads it.

## Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/shakespeare-char/best.pt
python scripts/evaluate.py --checkpoint ... --text-file some_other.txt --max-tokens 50000
```

It scores the text in consecutive, non-overlapping windows so every token is predicted once, and reports:

- **loss**: mean cross-entropy per token, in nats.
- **perplexity**: `exp(loss)`; roughly, how many tokens the model is choosing between at each step. Lower is better. A model guessing uniformly over 65 characters scores 65.
- **bits per character**: the same loss measured per character of text. Perplexity depends on the tokenizer, so use this to compare a char run with a BPE run.

## Generating text

```bash
python scripts/generate.py --checkpoint checkpoints/shakespeare-char/best.pt --prompt "ROMEO:"
python scripts/generate.py --checkpoint ... --num-samples 3 --max-new-tokens 300 --temperature 0.7 --top-k 20 --seed 1
```

`--temperature` below 1 makes output more predictable and above 1 more varied; 0 always picks the most likely token. `--top-k` samples only from the k most likely tokens (0 turns it off).

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests check tokenizer round trips, the causal mask, that the model can overfit a tiny batch, generation and save/load, the learning rate schedule, that full-split evaluation matches the model's loss, and a tiny end-to-end run of training, resuming, evaluation and generation. They run in under 10 seconds on a CPU.

## Layout

```
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── prepare_data.py
│   ├── train.py         # training loop
│   ├── evaluate.py      # loss / perplexity of a checkpoint
│   └── generate.py      # sample text from a checkpoint
├── slm/
│   ├── __init__.py
│   ├── checkpoint.py    # save / load training checkpoints
│   ├── data.py          # tokenize splits, sample batches
│   ├── evaluate.py      # loss estimates and full-split perplexity
│   ├── model.py         # GPT model
│   └── tokenizer.py     # character and BPE tokenizers
└── tests/
    ├── test_model.py
    ├── test_tokenizer.py
    └── test_train.py
```
