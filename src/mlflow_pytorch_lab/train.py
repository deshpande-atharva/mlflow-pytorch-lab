"""Experiment runner: sklearn baselines + PyTorch hyperparameter grid,
every run tracked in MLflow; the best model is registered in the
MLflow Model Registry.

Usage:
    python -m mlflow_pytorch_lab.train [--epochs 5] [--vocab-size 5000]
    MLFLOW_TRACKING_URI defaults to a local SQLite backend
    (``sqlite:///mlflow.db``; MLflow 3.x puts the plain file store in
    maintenance mode, so SQLite is the supported local backend).
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from .data import CATEGORIES, build_vocab, load_dataset, save_vocab
from .models import NewsClassifier, evaluate, make_loader, train_epoch

EXPERIMENT_NAME = "news-classification"
MODEL_NAME = "news-classifier"
# SQLite backend: MLflow 3.x puts the plain file store in maintenance
# mode, so the local tracking + registry backend is a SQLite DB file.
DEFAULT_TRACKING_URI = "sqlite:///" + str(Path(__file__).resolve().parents[2] / "mlflow.db")

# Hyperparameter grid for the PyTorch model (2 x 2 x 2 = 8 runs).
TORCH_GRID = {
    "lr": [1e-3, 5e-3],
    "emb_dim": [64, 128],
    "dropout": [0.0, 0.3],
}


def sklearn_baseline(name, estimator, train_texts, train_labels, test_texts, test_labels):
    """Train one sklearn baseline inside its own MLflow run."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_param("model", name)
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=10_000)), ("clf", estimator)])
        pipe.fit(train_texts, train_labels)
        preds = pipe.predict(test_texts)
        acc = accuracy_score(test_labels, preds)
        f1 = f1_score(test_labels, preds, average="macro")
        mlflow.log_metric("test_accuracy", acc)
        mlflow.log_metric("test_f1_macro", f1)
        # MLflow 3.x saves sklearn models via skops, which refuses to
        # persist tree-based models unless their types are explicitly
        # trusted. This model was trained locally in this same run, so
        # trusting sklearn's own Tree storage is safe here.
        mlflow.sklearn.log_model(
            pipe, "model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"[{name}] test_accuracy={acc:.4f} test_f1_macro={f1:.4f}")
        return {"name": name, "run_id": run.info.run_id,
                "test_accuracy": acc, "test_f1_macro": f1}


def torch_run(params, train_texts, train_labels, test_texts, test_labels,
              vocab, num_classes, epochs, device="cpu"):
    """Train one PyTorch config inside its own MLflow run."""
    run_name = (
        f"torch_lr{params['lr']}_dim{params['emb_dim']}_drop{params['dropout']}"
    )
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**params, "model": "NewsClassifier(EmbeddingBag)", "epochs": epochs})
        torch.manual_seed(42)
        model = NewsClassifier(len(vocab), params["emb_dim"], num_classes, params["dropout"])
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
        criterion = nn.CrossEntropyLoss()
        train_loader = make_loader(train_texts, train_labels, vocab, shuffle=True)
        test_loader = make_loader(test_texts, test_labels, vocab, shuffle=False)
        for epoch in range(epochs):
            loss = train_epoch(model, train_loader, optimizer, criterion, device)
            acc, _, _ = evaluate(model, test_loader, device)
            mlflow.log_metric("train_loss", loss, step=epoch)
            mlflow.log_metric("test_accuracy", acc, step=epoch)
            print(f"[{run_name}] epoch {epoch + 1}/{epochs} loss={loss:.4f} test_acc={acc:.4f}")
        acc, preds, trues = evaluate(model, test_loader, device)
        f1 = f1_score(trues, preds, average="macro")
        mlflow.log_metric("test_accuracy_final", acc)
        mlflow.log_metric("test_f1_macro", f1)
        # pickle format: the model class stays importable from the
        # installed package (mlflow_pytorch_lab.models). MLflow 3.x
        # defaults to the "pt2" traced format, which needs an input
        # example and returns a traced program instead of the module.
        mlflow.pytorch.log_model(model, "model", serialization_format="pickle")
        with tempfile.TemporaryDirectory() as tmp:
            vocab_path = Path(tmp) / "vocab.json"
            save_vocab(vocab, vocab_path)
            mlflow.log_artifact(str(vocab_path), "vocab")
        print(f"[{run_name}] FINAL test_accuracy={acc:.4f} test_f1_macro={f1:.4f}")
        return {
            "name": run_name,
            "run_id": run.info.run_id,
            "test_accuracy": acc,
            "test_f1_macro": f1,
            "params": params,
        }


def register_best(results, client: MlflowClient):
    """Register the best PyTorch run's model as champion and the
    runner-up PyTorch model as challenger (canary target).

    Only PyTorch runs are registered: the FastAPI server loads models
    via mlflow.pytorch, so the registry entries must be torch models.
    (The sklearn baselines are still fully tracked — including their
    model artifacts — in their own MLflow runs.)"""
    torch_results = [r for r in results if r["name"].startswith("torch_")]
    ranked = sorted(torch_results, key=lambda r: r["test_accuracy"], reverse=True)
    best = ranked[0]
    best_uri = f"runs:/{best['run_id']}/model"
    version = mlflow.register_model(best_uri, MODEL_NAME)
    client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    print(f"Registered champion: {MODEL_NAME} v{version.version} "
          f"({best['name']}, test_accuracy={best['test_accuracy']:.4f})")
    if len(ranked) > 1:
        second = ranked[1]
        v2 = mlflow.register_model(f"runs:/{second['run_id']}/model", MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "challenger", v2.version)
        print(f"Registered challenger: {MODEL_NAME} v{v2.version} "
              f"({second['name']}, test_accuracy={second['test_accuracy']:.4f})")
    return sorted(results, key=lambda r: r["test_accuracy"], reverse=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=5000)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--skip-grid", action="store_true",
                        help="run baselines only (smoke test)")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    train_texts, train_labels, test_texts, test_labels, target_names = load_dataset()
    print(f"Loaded 20 Newsgroups subset: {len(train_texts)} train / "
          f"{len(test_texts)} test, classes={target_names}")
    vocab = build_vocab(train_texts, args.vocab_size)
    print(f"Vocab size: {len(vocab)}")

    results = []
    results.append(sklearn_baseline(
        "logreg_tfidf",
        LogisticRegression(max_iter=1000, C=1.0),
        train_texts, train_labels, test_texts, test_labels))
    results.append(sklearn_baseline(
        "random_forest_tfidf",
        RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=42),
        train_texts, train_labels, test_texts, test_labels))

    if not args.skip_grid:
        for lr, emb_dim, dropout in itertools.product(
                TORCH_GRID["lr"], TORCH_GRID["emb_dim"], TORCH_GRID["dropout"]):
            results.append(torch_run(
                {"lr": lr, "emb_dim": emb_dim, "dropout": dropout},
                train_texts, train_labels, test_texts, test_labels,
                vocab, len(CATEGORIES), args.epochs))

    ranked = register_best(results, client)
    print("\n=== Results (by test accuracy) ===")
    for r in ranked:
        print(f"{r['test_accuracy']:.4f}  {r['name']}  f1={r['test_f1_macro']:.4f}")
    Path("results.json").write_text(json.dumps(ranked, indent=2, default=str))
    print("Wrote results.json")


if __name__ == "__main__":
    main()
