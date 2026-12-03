"""Evaluate a registered model version/alias on the held-out test split.

Usage:
    python -m mlflow_pytorch_lab.evaluate [--alias champion] [--version 1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import torch
from mlflow.tracking import MlflowClient
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .data import CATEGORIES, encode_text, load_dataset, load_vocab
from .models import make_loader, evaluate as torch_evaluate
from .train import DEFAULT_TRACKING_URI, MODEL_NAME


def load_registered(model_name: str, alias: str | None, version: str | None,
                    tracking_uri: str):
    """Load a registered PyTorch model + its vocab artifact."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    ref = alias or version
    uri = f"models:/{model_name}@{alias}" if alias else f"models:/{model_name}/{version}"
    model = mlflow.pytorch.load_model(uri)
    mv = client.get_model_version_by_alias(model_name, alias) if alias \
        else client.get_model_version(model_name, version)
    vocab_path = client.download_artifacts(mv.run_id, "vocab/vocab.json")
    vocab = load_vocab(vocab_path)
    print(f"Loaded {model_name} {ref}: version {mv.version}, run {mv.run_id}")
    return model, vocab, mv.version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--version", default=None)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    args = parser.parse_args()

    model, vocab, version = load_registered(
        MODEL_NAME, args.alias, args.version, args.tracking_uri)
    _, _, test_texts, test_labels, target_names = load_dataset()
    loader = make_loader(test_texts, test_labels, vocab, shuffle=False)
    acc, preds, trues = torch_evaluate(model, loader)
    print(f"model={MODEL_NAME} version={version} alias={args.alias}")
    print(f"test_accuracy={acc:.4f} test_f1_macro={f1_score(trues, preds, average='macro'):.4f}")
    print(classification_report(trues, preds, target_names=target_names))
    print("\nSample predictions:")
    for text, true, pred in list(zip(test_texts, test_labels, preds))[:5]:
        print(f"  true={target_names[true]:<22} pred={target_names[pred]:<22} "
              f"text={text[:80]!r}")


if __name__ == "__main__":
    main()
