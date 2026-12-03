"""Model tests: forward-pass shapes and a real (tiny) training step."""

import torch
import torch.nn as nn

from mlflow_pytorch_lab.data import build_vocab
from mlflow_pytorch_lab.models import (
    NewsClassifier,
    evaluate,
    make_loader,
    train_epoch,
)

TEXTS = [
    "graphics card renders polygons",
    "pitcher threw a fastball",
    "patients need blood sugar monitoring",
    "senate debated the tax bill",
    "opengl shader compiles quickly",
    "batter hit a home run",
    "doctor prescribed the medicine",
    "congress passed the budget",
]
LABELS = [0, 1, 2, 3, 0, 1, 2, 3]


def test_forward_pass_output_shape():
    vocab = build_vocab(TEXTS, vocab_size=50)
    model = NewsClassifier(len(vocab), emb_dim=16, num_classes=4, dropout=0.1)
    loader = make_loader(TEXTS, LABELS, vocab, batch_size=4, shuffle=False)
    text, offsets, labels = next(iter(loader))
    out = model(text, offsets)
    assert out.shape == (4, 4)


def test_training_step_runs_and_loss_is_finite():
    vocab = build_vocab(TEXTS, vocab_size=50)
    model = NewsClassifier(len(vocab), emb_dim=16, num_classes=4)
    loader = make_loader(TEXTS, LABELS, vocab, batch_size=4, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss = train_epoch(model, loader, opt, nn.CrossEntropyLoss())
    assert loss == loss  # not NaN
    assert loss > 0
    acc, preds, trues = evaluate(model, make_loader(TEXTS, LABELS, vocab, shuffle=False))
    assert 0.0 <= acc <= 1.0
    assert len(preds) == len(TEXTS) == len(trues)
