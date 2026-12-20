"""Train the GPT model on a dataset prepared by scripts/prepare_data.py.

Usage:
    python scripts/train.py                                   # char-level Tiny Shakespeare, default model
    python scripts/train.py --tokenizer bpe --vocab-size 1024
    python scripts/train.py --n-layer 4 --batch-size 16 --block-size 128 --max-iters 2000   # quicker on a CPU
    python scripts/train.py --resume                          # continue from <out-dir>/last.pt

Every --eval-interval steps the script estimates training and validation loss,
logs them with validation perplexity to <out-dir>/log.csv, saves <out-dir>/last.pt
and, when validation loss improves, <out-dir>/best.pt. At the end it scores the
whole validation split with best.pt and writes <out-dir>/metrics.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slm.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from slm.data import get_batch, load_splits  # noqa: E402
from slm.evaluate import bits_per_char, estimate_loss, evaluate  # noqa: E402
from slm.model import GPT, GPTConfig  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--dataset", default="shakespeare", help="folder name under data/")
    g.add_argument("--data-dir", type=Path, help="folder with train.txt and val.txt (default data/<dataset>)")
    g.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    g.add_argument("--vocab-size", type=int, default=1024, help="BPE only")
    g.add_argument("--out-dir", type=Path, help="default checkpoints/<dataset>-<tokenizer>")

    g = p.add_argument_group("model")
    g.add_argument("--n-layer", type=int, default=6)
    g.add_argument("--n-head", type=int, default=8)
    g.add_argument("--n-embd", type=int, default=256)
    g.add_argument("--block-size", type=int, default=256, help="context length in tokens")
    g.add_argument("--dropout", type=float, default=0.1)

    g = p.add_argument_group("optimization")
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    g.add_argument("--max-iters", type=int, default=5000, help="optimizer steps")
    g.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    g.add_argument("--min-lr", type=float, default=1e-4, help="learning rate at the end of cosine decay")
    g.add_argument("--warmup-iters", type=int, default=100)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--grad-clip", type=float, default=1.0, help="0 disables clipping")

    g = p.add_argument_group("evaluation and checkpoints")
    g.add_argument("--eval-interval", type=int, default=250)
    g.add_argument("--eval-iters", type=int, default=50, help="batches per loss estimate")
    g.add_argument("--log-interval", type=int, default=25)
    g.add_argument("--sample-tokens", type=int, default=200, help="tokens to sample at each eval; 0 disables")
    g.add_argument("--final-eval-tokens", type=int, help="cap on validation tokens in the final full pass")
    g.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt")

    g = p.add_argument_group("system")
    g.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    g.add_argument("--dtype", choices=["auto", "float32", "bfloat16", "float16"], default="auto",
                   help="autocast dtype on CUDA (auto: bfloat16 if supported)")
    g.add_argument("--compile", action="store_true", help="torch.compile the model")
    g.add_argument("--seed", type=int, default=1337)

    args = p.parse_args(argv)
    args.data_dir = args.data_dir or ROOT / "data" / args.dataset
    args.out_dir = args.out_dir or ROOT / "checkpoints" / f"{args.dataset}-{args.tokenizer}"
    return args


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warmup, then cosine decay from lr to min_lr over the remaining steps."""
    if step < args.warmup_iters:
        return args.lr * (step + 1) / args.warmup_iters
    if step >= args.max_iters:
        return args.min_lr
    progress = (step - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (args.lr - args.min_lr)


def sample_text(model: GPT, tok, n_tokens: int, device: str) -> str:
    start = tok.encode("\n") if "\n" in getattr(tok, "stoi", {"\n": 0}) else [0]
    idx = torch.tensor([start], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=n_tokens, temperature=0.8, top_k=40)
    return tok.decode(out[0, len(start):].tolist())


def main(argv=None) -> dict:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    device_type = "cuda" if device.startswith("cuda") else device

    dtype = args.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device_type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device_type == "cuda" and dtype != "float32"
    autocast = (
        torch.autocast(device_type="cuda", dtype=getattr(torch, dtype)) if use_amp else nullcontext()
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == "float16")

    out_dir: Path = args.out_dir
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if not args.resume and last_path.exists():
        sys.exit(f"{last_path} exists. Pass --resume to continue it, or choose another --out-dir.")

    tok, train_data, val_data = load_splits(args.data_dir, out_dir, args.tokenizer, args.vocab_size)
    print(f"Tokens: train {len(train_data):,}, val {len(val_data):,} (vocab {tok.vocab_size})")

    step, best_val = 0, float("inf")
    if args.resume:
        if not last_path.exists():
            sys.exit(f"--resume: {last_path} not found")
        model, _, ckpt = load_checkpoint(last_path, device)
        model.train()
        step, best_val = ckpt["step"], ckpt["best_val_loss"]
        print(f"Resuming from {last_path} at step {step} (best val loss {best_val:.4f})")
    else:
        cfg = GPTConfig(
            vocab_size=tok.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )
        model = GPT(cfg).to(device)
    cfg = model.cfg
    print(f"Model: {model.num_params() / 1e6:.2f}M parameters, {cfg}")
    print(f"Device: {device}, dtype: {dtype}")

    optimizer = model.configure_optimizer(lr=args.lr, weight_decay=args.weight_decay)
    if args.resume and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    raw_model = model
    if args.compile:
        model = torch.compile(model)

    train_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    log_path = out_dir / "log.csv"
    new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "train_loss", "val_loss", "val_perplexity", "lr", "elapsed_s"])

    eval_gen = torch.Generator().manual_seed(args.seed + 1)
    tokens_per_step = args.batch_size * args.grad_accum * cfg.block_size
    t0 = time.time()
    t_last = t0
    model.train()

    def run_eval() -> None:
        nonlocal best_val
        train_loss = estimate_loss(model, train_data, args.batch_size, cfg.block_size,
                                   args.eval_iters, device, autocast, eval_gen)
        val_loss = estimate_loss(model, val_data, args.batch_size, cfg.block_size,
                                 args.eval_iters, device, autocast, eval_gen)
        ppl = math.exp(val_loss)
        elapsed = time.time() - t0
        print(f"step {step:6d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"val ppl {ppl:8.2f} | {elapsed:6.0f}s")
        log.writerow([step, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{ppl:.4f}",
                      f"{lr_at(step, args):.3e}", f"{elapsed:.1f}"])
        log_file.flush()
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(best_path, raw_model, tok, optimizer, step, best_val, train_args)
            print(f"  new best: saved {best_path.name}")
        save_checkpoint(last_path, raw_model, tok, optimizer, step, best_val, train_args)
        if args.sample_tokens:
            text = sample_text(raw_model, tok, args.sample_tokens, device)
            print("  sample: " + text.replace("\n", "\n          ")[:2000])

    try:
        while step < args.max_iters:
            if step % args.eval_interval == 0 and not (args.resume and step == ckpt["step"] and step > 0):
                run_eval()

            lr = lr_at(step, args)
            for group in optimizer.param_groups:
                group["lr"] = lr

            loss_sum = 0.0
            for _ in range(args.grad_accum):
                x, y = get_batch(train_data, args.batch_size, cfg.block_size, device)
                with autocast:
                    _, loss = model(x, y)
                    loss = loss / args.grad_accum
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_interval == 0:
                now = time.time()
                tok_s = tokens_per_step * args.log_interval / (now - t_last)
                t_last = now
                print(f"step {step:6d} | loss {loss_sum:.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s")
        run_eval()
    except KeyboardInterrupt:
        print("\nInterrupted: saving last.pt")
        save_checkpoint(last_path, raw_model, tok, optimizer, step, best_val, train_args)
        log_file.close()
        raise SystemExit(130)
    log_file.close()

    # Exact loss over the whole validation split with the best weights.
    best_model, _, best_ckpt = load_checkpoint(best_path, device)
    val_eval = val_data if args.final_eval_tokens is None else val_data[: args.final_eval_tokens + 1]
    res = evaluate(best_model, val_eval, batch_size=args.batch_size, device=device, autocast=autocast)
    chars = len(tok.decode(val_eval[1 : res["tokens"] + 1].tolist()))
    metrics = {
        "best_step": best_ckpt["step"],
        "val_loss": res["loss"],
        "val_perplexity": res["perplexity"],
        "val_bits_per_char": bits_per_char(res["loss"], res["tokens"], chars),
        "val_tokens": res["tokens"],
        "steps": step,
        "params": raw_model.num_params(),
        "train_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Final (best.pt from step {metrics['best_step']}, full validation split): "
          f"loss {res['loss']:.4f}, perplexity {res['perplexity']:.2f}, "
          f"{metrics['val_bits_per_char']:.3f} bits/char")
    print(f"Saved checkpoints and logs to {out_dir}")
    return metrics


if __name__ == "__main__":
    main()
