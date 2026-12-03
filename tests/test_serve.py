"""Serving tests: routing logic (pure) + API endpoints via TestClient
with a tiny in-process trained model (no MLflow server needed)."""

import torch
from fastapi.testclient import TestClient

import mlflow_pytorch_lab.serve as serve
from mlflow_pytorch_lab.data import build_vocab
from mlflow_pytorch_lab.models import NewsClassifier, make_loader, train_epoch
import torch.nn as nn

TEXTS = [
    "graphics card renders polygons",
    "pitcher threw a fastball",
    "patients need blood sugar monitoring",
    "senate debated the tax bill",
]
LABELS = [0, 1, 2, 3]


def _tiny_loaded(alias: str, version: str) -> serve.LoadedModel:
    vocab = build_vocab(TEXTS, vocab_size=50)
    model = NewsClassifier(len(vocab), emb_dim=16, num_classes=4)
    loader = make_loader(TEXTS, LABELS, vocab, batch_size=4, shuffle=True)
    train_epoch(model, loader, torch.optim.Adam(model.parameters(), lr=1e-2),
                nn.CrossEntropyLoss())
    return serve.LoadedModel(alias, model, vocab, version)


def _client(monkeypatch):
    monkeypatch.setitem(serve.MODELS, "champion", _tiny_loaded("champion", "1"))
    monkeypatch.setitem(serve.MODELS, "challenger", _tiny_loaded("challenger", "2"))
    return TestClient(serve.app)


def test_route_model_header_forces_challenger():
    assert serve.route_model("anything", "challenger", 0.0) == "challenger"


def test_route_model_zero_fraction_never_canaries():
    assert serve.route_model("some text here", None, 0.0) == "champion"


def test_route_model_full_fraction_always_canaries():
    assert serve.route_model("some text here", None, 1.0) == "challenger"


def test_route_model_is_deterministic():
    text = "deterministic routing check"
    assert serve.route_model(text, None, 0.5) == serve.route_model(text, None, 0.5)


def test_health_endpoint(monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["models"] == {"champion": "1", "challenger": "2"}


def test_predict_returns_label_and_alias(monkeypatch):
    client = _client(monkeypatch)
    r = client.post("/predict", json={"text": "graphics card renders polygons"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in serve.CATEGORIES
    assert len(body["probabilities"]) == 4
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-5
    assert body["model_alias"] in ("champion", "challenger")


def test_predict_canary_header_routes_to_challenger(monkeypatch):
    client = _client(monkeypatch)
    r = client.post("/predict", json={"text": "graphics card renders polygons"},
                    headers={"X-Canary": "challenger"})
    assert r.status_code == 200
    assert r.json()["model_alias"] == "challenger"
    assert r.json()["model_version"] == "2"


def test_predict_empty_text_still_responds(monkeypatch):
    client = _client(monkeypatch)
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 200
    assert r.json()["label"] in serve.CATEGORIES
