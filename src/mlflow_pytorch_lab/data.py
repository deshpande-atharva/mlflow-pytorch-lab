"""20 Newsgroups text classification — real data loading and preprocessing.

Dataset: the 20 Newsgroups corpus (Lang, 1995), distributed with
scikit-learn and fetched from its public mirror. We use a 4-category
subset so the full pipeline trains on CPU in minutes:

  - comp.graphics
  - rec.sport.baseball
  - sci.med
  - talk.politics.misc

Source: https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset
Download mirror: https://ndownloader.figshare.com/files/5975967
(handled automatically by sklearn.datasets.fetch_20newsgroups).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from sklearn.datasets import fetch_20newsgroups

CATEGORIES = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med",
    "talk.politics.misc",
]

TOKEN_RE = re.compile(r"[a-z]{2,}")

DEFAULT_VOCAB_SIZE = 5_000


def load_dataset(categories: list[str] | None = None):
    """Fetch the 20 Newsgroups train/test splits (headers, footers and
    quoted replies stripped so the classifier learns content, not
    metadata). Returns (train_texts, train_labels, test_texts,
    test_labels, target_names)."""
    categories = categories or CATEGORIES
    train = fetch_20newsgroups(
        subset="train",
        categories=categories,
        remove=("headers", "footers", "quotes"),
    )
    test = fetch_20newsgroups(
        subset="test",
        categories=categories,
        remove=("headers", "footers", "quotes"),
    )
    return (
        list(train.data),
        list(train.target),
        list(test.data),
        list(test.target),
        list(train.target_names),
    )


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer: alphabetic tokens of length >= 2."""
    return TOKEN_RE.findall(text.lower())


def build_vocab(texts: list[str], vocab_size: int = DEFAULT_VOCAB_SIZE) -> dict[str, int]:
    """Most-frequent-token vocabulary. Index 0 is <pad>, 1 is <unk>."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, _ in counter.most_common(vocab_size):
        vocab[token] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 256) -> list[int]:
    """Encode text to token ids, truncated to max_len tokens."""
    return [vocab.get(tok, 1) for tok in tokenize(text)[:max_len]]


def save_vocab(vocab: dict[str, int], path: str | Path) -> None:
    Path(path).write_text(json.dumps(vocab, sort_keys=True))


def load_vocab(path: str | Path) -> dict[str, int]:
    return {k: int(v) for k, v in json.loads(Path(path).read_text()).items()}
