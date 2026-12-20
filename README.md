# Small Language Model

A small GPT-style language model built from scratch in PyTorch, sized to train on a laptop or a single GPU.

## Status

Project skeleton and data preparation are in place. Tokenizer, model and training loop come next.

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

## Layout

```
.
├── README.md
├── requirements.txt
└── scripts/
    └── prepare_data.py
```
