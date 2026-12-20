import torch

from slm.model import GPT, GPTConfig


def small_cfg(**kw):
    base = dict(vocab_size=50, block_size=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


def test_default_size_is_a_few_million():
    n = GPT(GPTConfig(vocab_size=65)).num_params()
    assert 3_000_000 < n < 8_000_000


def test_forward_shapes_and_loss():
    torch.manual_seed(0)
    cfg = small_cfg()
    m = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, 16))
    t = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = m(x, t)
    assert logits.shape == (3, 16, cfg.vocab_size)
    # An untrained model should be close to uniform: loss ~ ln(vocab).
    assert abs(loss.item() - torch.log(torch.tensor(50.0)).item()) < 0.5


def test_causal_mask():
    torch.manual_seed(0)
    m = GPT(small_cfg()).eval()
    x = torch.randint(0, 50, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 50  # change only future tokens
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)


def test_overfits_a_tiny_batch():
    torch.manual_seed(0)
    cfg = small_cfg()
    m = GPT(cfg)
    opt = m.configure_optimizer(lr=3e-3, weight_decay=0.0)
    x = torch.randint(0, cfg.vocab_size, (4, 17))
    inp, tgt = x[:, :-1], x[:, 1:]
    for _ in range(150):
        _, loss = m(inp, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_generate_and_save_load(tmp_path):
    torch.manual_seed(0)
    m = GPT(small_cfg())
    out = m.generate(torch.zeros((2, 1), dtype=torch.long), max_new_tokens=40, top_k=10)
    assert out.shape == (2, 41)  # longer than block_size: context is cropped
    path = tmp_path / "m.pt"
    m.save(str(path))
    m2 = GPT.load(str(path))
    x = torch.randint(0, 50, (1, 8))
    m.eval()
    assert torch.equal(m(x)[0], m2.eval()(x)[0])
