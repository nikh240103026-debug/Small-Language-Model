import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate as evaluate_script  # noqa: E402
import generate as generate_script  # noqa: E402
import train as train_script  # noqa: E402

from slm.checkpoint import load_checkpoint  # noqa: E402
from slm.data import get_batch  # noqa: E402
from slm.evaluate import evaluate  # noqa: E402
from slm.model import GPT, GPTConfig  # noqa: E402

TEXT = "the quick brown fox jumps over the lazy dog.\n" * 60


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "train.txt").write_text(TEXT * 3)
    (d / "val.txt").write_text(TEXT)
    return d


def tiny_args(data_dir, out_dir, *extra):
    return [
        "--data-dir", str(data_dir), "--out-dir", str(out_dir),
        "--n-layer", "2", "--n-head", "2", "--n-embd", "32", "--block-size", "32",
        "--batch-size", "8", "--max-iters", "60", "--eval-interval", "20", "--eval-iters", "5",
        "--log-interval", "20", "--warmup-iters", "5", "--lr", "3e-3", "--sample-tokens", "20",
        "--dropout", "0.0", "--device", "cpu", *extra,
    ]


def test_get_batch_targets_are_shifted_inputs():
    data = torch.arange(100)
    x, y = get_batch(data, 4, 8)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_evaluate_matches_model_loss():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=20, block_size=16, n_layer=1, n_head=2, n_embd=16, dropout=0.0))
    data = torch.randint(0, 20, (16 * 5 + 1,))
    res = evaluate(m, data, batch_size=2)
    _, loss = m.eval()(data[:-1].view(5, 16), data[1:].view(5, 16))
    assert res["tokens"] == 80
    assert res["loss"] == pytest.approx(loss.item(), rel=1e-5)
    assert res["perplexity"] == pytest.approx(math.exp(res["loss"]))


def test_lr_schedule():
    args = train_script.parse_args(["--lr", "1e-3", "--min-lr", "1e-4", "--warmup-iters", "10",
                                    "--max-iters", "110"])
    assert train_script.lr_at(0, args) == pytest.approx(1e-4)
    assert train_script.lr_at(9, args) == pytest.approx(1e-3)
    assert train_script.lr_at(60, args) == pytest.approx(5.5e-4)
    assert train_script.lr_at(110, args) == pytest.approx(1e-4)


def test_train_evaluate_generate_and_resume(data_dir, tmp_path, capsys):
    out = tmp_path / "run"
    metrics = train_script.main(tiny_args(data_dir, out))

    for name in ["best.pt", "last.pt", "tokenizer.json", "log.csv", "metrics.json"]:
        assert (out / name).exists(), name
    rows = (out / "log.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 4  # header + evals at steps 0, 20, 40, 60
    first_val, last_val = float(rows[1].split(",")[2]), float(rows[-1].split(",")[2])
    assert last_val < first_val - 1.0  # the repeated sentence is easy to learn
    assert metrics["val_perplexity"] == pytest.approx(math.exp(metrics["val_loss"]))
    assert json.loads((out / "metrics.json").read_text())["steps"] == 60

    model, tok, ckpt = load_checkpoint(out / "last.pt")
    assert ckpt["step"] == 60 and tok.kind == "char"

    res = evaluate_script.main(["--checkpoint", str(out / "best.pt")])
    assert res["loss"] == pytest.approx(metrics["val_loss"], rel=1e-4)

    samples = generate_script.main(["--checkpoint", str(out / "best.pt"), "--prompt", "the",
                                    "--max-new-tokens", "30", "--num-samples", "2", "--seed", "0"])
    assert len(samples) == 2 and all(s.startswith("the") and len(s) == 33 for s in samples)

    # Without --resume, an existing run is not overwritten.
    with pytest.raises(SystemExit):
        train_script.main(tiny_args(data_dir, out))
    # With it, training continues from step 60.
    train_script.main(tiny_args(data_dir, out, "--resume", "--max-iters", "80"))
    assert load_checkpoint(out / "last.pt")[2]["step"] == 80


def test_train_with_bpe(data_dir, tmp_path):
    out = tmp_path / "bpe"
    train_script.main(tiny_args(data_dir, out, "--tokenizer", "bpe", "--vocab-size", "300",
                                "--max-iters", "20"))
    _, tok, _ = load_checkpoint(out / "best.pt")
    assert tok.kind == "bpe" and tok.vocab_size <= 300
