import pytest

from slm.tokenizer import BPETokenizer, CharTokenizer, load_tokenizer

TEXT = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?\n"
) * 20


def test_char_roundtrip(tmp_path):
    tok = CharTokenizer.train(TEXT)
    assert tok.vocab_size == len(set(TEXT))
    assert tok.decode(tok.encode(TEXT)) == TEXT
    tok.save(tmp_path / "t.json")
    tok2 = load_tokenizer(tmp_path / "t.json")
    assert isinstance(tok2, CharTokenizer)
    assert tok2.encode(TEXT) == tok.encode(TEXT)


def test_char_unknown_character():
    tok = CharTokenizer.train("abc")
    with pytest.raises(ValueError):
        tok.encode("abz")


def test_bpe_roundtrip_and_compression(tmp_path):
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    assert tok.vocab_size == 300
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode("utf-8")) / 2
    tok.save(tmp_path / "b.json")
    tok2 = load_tokenizer(tmp_path / "b.json")
    assert isinstance(tok2, BPETokenizer)
    assert tok2.encode(TEXT) == ids


def test_bpe_handles_unseen_text():
    tok = BPETokenizer.train(TEXT, vocab_size=280)
    s = "Ünïcödé text, 日本語 and emoji 🙂 never seen in training."
    assert tok.decode(tok.encode(s)) == s


def test_bpe_rejects_small_vocab():
    with pytest.raises(ValueError):
        BPETokenizer.train(TEXT, vocab_size=100)
