# Small Language Model

A small GPT-style language model built from scratch in PyTorch, sized to train on a laptop or a single GPU.

## Status

Data preparation, tokenizers and the GPT model are in place. The training loop comes next.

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

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests check tokenizer round trips, the causal mask, that the model can overfit a tiny batch, generation and save/load. They run in a few seconds on a CPU.

## Layout

```
.
├── README.md
├── requirements.txt
├── scripts/
│   └── prepare_data.py
├── slm/
│   ├── __init__.py
│   ├── model.py         # GPT model
│   └── tokenizer.py     # character and BPE tokenizers
└── tests/
    ├── test_model.py
    └── test_tokenizer.py
```
