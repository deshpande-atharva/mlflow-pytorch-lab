"""FastAPI serving for the registered news classifier, with a real
canary mechanism.

Two registered-model aliases are served side by side:

  - champion   — the best model by test accuracy (default traffic)
  - challenger — the runner-up PyTorch model (canary target)

Routing (deterministic, per request):
  1. Header ``X-Canary: challenger`` forces the challenger (explicit
     opt-in for testing the canary).
  2. Otherwise the request text is hashed (SHA-256) into a bucket in
     [0, 1); buckets below CANARY_FRACTION (default 0.10) go to the
     challenger, the rest to the champion. Same text always routes to
     the same model, so the split is stable and measurable.

Every response reports which model alias/version served it, so canary
traffic is observable in logs and client-side metrics.

Usage:
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db CANARY_FRACTION=0.10 \
        uvicorn mlflow_pytorch_lab.serve:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import torch
from fastapi import FastAPI, Header
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from .data import encode_text, load_vocab
from .models import NewsClassifier  # noqa: F401  (needed for torch.load of the model class)
from .train import DEFAULT_TRACKING_URI, MODEL_NAME

CATEGORIES = [
    "comp.graphics",
    "rec.sport.baseball",
    "sci.med",
    "talk.politics.misc",
]


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    label: str
    probabilities: list[float]
    model_alias: str
    model_version: str


class LoadedModel:
    def __init__(self, alias: str, model, vocab: dict, version: str):
        self.alias = alias
        self.model = model
        self.vocab = vocab
        self.version = version

    @torch.no_grad()
    def predict(self, text: str) -> tuple[str, list[float]]:
        ids = encode_text(text, self.vocab)
        if not ids:
            ids = [1]
        tensor = torch.tensor(ids, dtype=torch.int64)
        offsets = torch.tensor([0], dtype=torch.int64)
        logits = self.model(tensor, offsets)
        probs = torch.softmax(logits, dim=1)[0].tolist()
        idx = int(torch.argmax(logits, dim=1).item())
        return CATEGORIES[idx], probs


def route_model(text: str, canary_header: str | None, canary_fraction: float) -> str:
    """Pure routing decision, unit-testable without any model loaded."""
    if canary_header == "challenger":
        return "challenger"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return "challenger" if bucket < canary_fraction else "champion"


def _load_alias(client: MlflowClient, alias: str) -> LoadedModel | None:
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None
    model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}@{alias}")
    vocab_path = client.download_artifacts(mv.run_id, "vocab/vocab.json")
    return LoadedModel(alias, model, load_vocab(vocab_path), str(mv.version))


# Registry of loaded models, keyed by alias. Populated at startup.
MODELS: dict[str, LoadedModel] = {}


def get_canary_fraction() -> float:
    return float(os.environ.get("CANARY_FRACTION", "0.10"))


def load_models(tracking_uri: str | None = None) -> dict[str, LoadedModel]:
    """Load champion (+ challenger if registered) from the MLflow registry."""
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    loaded: dict[str, LoadedModel] = {}
    for alias in ("champion", "challenger"):
        entry = _load_alias(client, alias)
        if entry is not None:
            loaded[alias] = entry
    if "champion" not in loaded:
        raise RuntimeError(
            f"No model registered under alias 'champion' for {MODEL_NAME}. "
            "Run `python -m mlflow_pytorch_lab.train` first."
        )
    return loaded


@asynccontextmanager
async def lifespan(app: FastAPI):
    MODELS.update(load_models())
    yield
    MODELS.clear()


app = FastAPI(title="news-classifier", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": {alias: m.version for alias, m in MODELS.items()},
        "canary_fraction": get_canary_fraction(),
    }


@app.get("/models")
def models():
    return {
        alias: {"version": m.version, "vocab_size": len(m.vocab)}
        for alias, m in MODELS.items()
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, x_canary: str | None = Header(default=None)):
    alias = route_model(req.text, x_canary, get_canary_fraction())
    entry = MODELS.get(alias) or MODELS["champion"]
    label, probs = entry.predict(req.text)
    return PredictResponse(
        label=label,
        probabilities=probs,
        model_alias=entry.alias,
        model_version=entry.version,
    )
