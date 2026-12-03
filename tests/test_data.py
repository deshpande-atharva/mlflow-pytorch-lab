"""Data loading / preprocessing tests. Pure-function tests run on small
in-memory fixtures (no network); the real dataset is exercised by the
training script itself, not by CI."""

from mlflow_pytorch_lab.data import build_vocab, encode_text, tokenize

SAMPLES = [
    "The graphics card renders polygons in real time",
    "The pitcher threw a fastball and the batter struck out",
    "Patients with diabetes need regular blood sugar monitoring",
    "The senate debated the new tax bill today",
]


def test_tokenize_lowercases_and_filters_short_tokens():
    assert tokenize("Hello WORLD! a I go") == ["hello", "world", "go"]


def test_build_vocab_reserves_pad_and_unk():
    vocab = build_vocab(SAMPLES, vocab_size=10)
    assert vocab["<pad>"] == 0
    assert vocab["<unk>"] == 1
    assert "graphics" in vocab
    assert len(vocab) <= 12  # 10 most frequent + pad + unk


def test_encode_text_uses_unk_for_unseen_words():
    vocab = build_vocab(SAMPLES, vocab_size=100)
    ids = encode_text("graphics zzzzzqqq", vocab)
    assert ids[0] == vocab["graphics"]
    assert ids[1] == 1  # <unk>


def test_encode_text_truncates_to_max_len():
    vocab = build_vocab(SAMPLES, vocab_size=100)
    ids = encode_text(" ".join(["graphics"] * 300), vocab, max_len=10)
    assert len(ids) == 10
