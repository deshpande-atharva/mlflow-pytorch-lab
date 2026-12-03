"""PyTorch text classifier: an embedding-bag neural network.

Architecture: token ids -> nn.EmbeddingBag (mean pooling over the
document's tokens) -> Dropout -> Linear -> class logits. Small enough
to train on CPU in minutes, and a genuine neural network trained with
backprop — not inference-only.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class NewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int]):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        from .data import encode_text

        return encode_text(self.texts[idx], self.vocab), self.labels[idx]


def collate_batch(batch):
    """Pad variable-length token lists for nn.EmbeddingBag (offsets)."""
    texts, labels = zip(*batch)
    offsets = [0]
    flat: list[int] = []
    for tokens in texts:
        flat.extend(tokens if tokens else [1])  # empty doc -> <unk>
        offsets.append(len(flat))
    return (
        torch.tensor(flat, dtype=torch.int64),
        torch.tensor(offsets[:-1], dtype=torch.int64),
        torch.tensor(labels, dtype=torch.int64),
    )


class NewsClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.EmbeddingBag(vocab_size, emb_dim, mode="mean")
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)

    def forward(self, text: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.embedding(text, offsets)))


def make_loader(
    texts: list[str],
    labels: list[int],
    vocab: dict[str, int],
    batch_size: int = 64,
    shuffle: bool = True,
) -> DataLoader:
    return DataLoader(
        NewsDataset(texts, labels, vocab),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_batch,
    )


def train_epoch(model, loader, optimizer, criterion, device: str = "cpu") -> float:
    model.train()
    total_loss = 0.0
    for text, offsets, labels in loader:
        text, offsets, labels = text.to(device), offsets.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(text, offsets), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device: str = "cpu") -> tuple[float, list[int], list[int]]:
    """Returns (accuracy, predicted labels, true labels)."""
    model.eval()
    correct = 0
    preds: list[int] = []
    trues: list[int] = []
    for text, offsets, labels in loader:
        out = model(text.to(device), offsets.to(device))
        pred = out.argmax(dim=1).cpu().tolist()
        preds.extend(pred)
        trues.extend(labels.tolist())
        correct += sum(int(p == t) for p, t in zip(pred, labels.tolist()))
    return correct / len(loader.dataset), preds, trues
