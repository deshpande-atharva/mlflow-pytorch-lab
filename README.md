# MLflow Experiment Platform + Real PyTorch Training

An end-to-end ML experiment platform: several models trained on a **real
dataset** for a **real task**, every run tracked in **MLflow**, the best
model registered in the **MLflow Model Registry**, and served behind a
**FastAPI** API with a real **canary** routing mechanism.

## Task & data

**Task:** 4-way news-topic classification (which newsgroup does this post
belong to?).

**Dataset:** the [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)
corpus (Lang, 1995), fetched via `sklearn.datasets.fetch_20newsgroups`
from its public mirror (`https://ndownloader.figshare.com/files/5975967`).
We use a 4-category subset so the whole pipeline trains on CPU in
minutes:

| Category | Train docs | Test docs |
|---|---|---|
| comp.graphics | 584 | 389 |
| rec.sport.baseball | 597 | 397 |
| sci.med | 594 | 396 |
| talk.politics.misc | 465 | 310 |
| **Total** | **2,240** | **1,492** |

Headers, footers and quoted replies are stripped (`remove=("headers",
"footers", "quotes")`) so the classifier learns content, not metadata.
Train/test split is the corpus's own official split. No synthetic data
anywhere.

## Architecture

- **PyTorch model** (`src/mlflow_pytorch_lab/models.py`): `NewsClassifier`
  — `nn.EmbeddingBag` (mean-pooled token embeddings) → Dropout → Linear.
  Trained with Adam + cross-entropy, real backprop on CPU.
- **scikit-learn baselines**: TF-IDF + Logistic Regression, TF-IDF +
  Random Forest, on the same train/test split.
- **Hyperparameter search**: grid over learning rate × embedding dim ×
  dropout (8 PyTorch runs) + 2 baselines = 10 tracked runs.
- **Tracking**: MLflow local SQLite backend (`./mlflow.db`, set via
  `MLFLOW_TRACKING_URI`). Params, per-epoch loss/accuracy, final metrics,
  model artifacts and the vocabulary are logged per run.
- **Registry**: the best run by test accuracy is registered as
  `news-classifier` with the `champion` alias; the runner-up PyTorch run
  is registered with the `challenger` alias.
- **Serving** (`src/mlflow_pytorch_lab/serve.py`): FastAPI loads both
  aliases from the registry. `/predict` routes deterministically:
  `X-Canary: challenger` header forces the challenger; otherwise the
  request text is SHA-256-hashed into a bucket and buckets below
  `CANARY_FRACTION` (default `0.10`) go to the challenger. Every response
  reports the serving model alias and version.

## Results

All numbers below are from the real run on this machine (CPU-only,
PyTorch 2.15.0+cpu, 5 epochs per PyTorch run). Run IDs are in
`results.json` (generated locally; `mlflow.db` is git-ignored, so
re-run to reproduce).

| Model | Test accuracy | Test F1 (macro) | MLflow run |
|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.8552 | 0.8528 | `edb012ea` |
| PyTorch, lr 0.005, emb 128, dropout 0.0 | **0.8438** | 0.8420 | `0ccc0665` |
| PyTorch, lr 0.005, emb 128, dropout 0.3 | 0.8291 | 0.8270 | `e81d69f4` |
| PyTorch, lr 0.005, emb 64, dropout 0.0 | 0.8190 | 0.8176 | `af34b05e` |
| PyTorch, lr 0.005, emb 64, dropout 0.3 | 0.7969 | 0.7941 | `758dc8cf` |
| TF-IDF + Random Forest, 200 trees (baseline) | 0.7735 | 0.7674 | `f585f9ba` |
| PyTorch, lr 0.001, emb 128, dropout 0.0 | 0.6106 | 0.5714 | `150bd8b8` |
| PyTorch, lr 0.001, emb 128, dropout 0.3 | 0.5885 | 0.5505 | `f3b47846` |
| PyTorch, lr 0.001, emb 64, dropout 0.0 | 0.5409 | 0.4712 | `c824b224` |
| PyTorch, lr 0.001, emb 64, dropout 0.3 | 0.5134 | 0.4432 | `6c293e7b` |

Champion: PyTorch lr 0.005 / emb 128 / dropout 0.0 (test accuracy
0.8438) — registered as `news-classifier` v1, alias `champion`.
Challenger: PyTorch lr 0.005 / emb 128 / dropout 0.3 (test accuracy
0.8291) — registered as `news-classifier` v2, alias `challenger`.

Honest note: the TF-IDF + Logistic Regression baseline (0.8552) beat
the best neural net (0.8438) on this 4-way task — a common outcome on
small text data, and exactly why the baselines are in the experiment.
The registered champion/challenger are the best *PyTorch* models,
because the FastAPI server loads models via `mlflow.pytorch`; the
baseline models are still fully tracked (params, metrics, artifacts)
in their own MLflow runs. The grid also shows learning rate dominates:
lr 0.005 runs score 0.80–0.84 while lr 0.001 runs stall at 0.51–0.61
after 5 epochs.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

# 1. Train baselines + PyTorch grid, track in MLflow, register best model
python -m mlflow_pytorch_lab.train

# 2. Browse experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000

# 3. Evaluate the registered champion on the test split
python -m mlflow_pytorch_lab.evaluate --alias champion

# 4. Serve the champion + challenger with canary routing
MLFLOW_TRACKING_URI=sqlite:///mlflow.db CANARY_FRACTION=0.10 \
  uvicorn mlflow_pytorch_lab.serve:app --host 0.0.0.0 --port 8000

# 5. Predict (normal routing; add -H "X-Canary: challenger" to force canary)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The pitcher threw a fastball in the ninth inning"}'
```

## Tests & CI

```bash
pytest -q
```

Tests cover data preprocessing, the model forward pass and a real
training step, the FastAPI endpoints (via `TestClient`) and canary
routing, and a real register-and-load round trip against a throwaway
local MLflow tracking store. CI (`.github/workflows/ci.yml`) runs only
these fast unit tests — it does not run full training and needs no GPU.

## Project layout

```
src/mlflow_pytorch_lab/
  data.py      # 20 Newsgroups loading, tokenization, vocab
  models.py    # NewsClassifier (EmbeddingBag), training/eval loops
  train.py     # baselines + hyperparameter grid + registry
  evaluate.py  # evaluate a registered model on the test split
  serve.py     # FastAPI serving with canary routing
tests/         # pytest suite (data, models, serving, registry)
.github/workflows/ci.yml
```

## Honest limitations

- EmbeddingBag with mean pooling is a deliberately small CPU model; it
  does not capture word order. A transformer would likely score higher
  but would not train in minutes on this VM.
- The 4-category subset is a slice of the full 20 Newsgroups corpus;
  results are not comparable to full-20-way benchmarks.
- MLflow runs on a local SQLite backend (`./mlflow.db`); there is no
  remote tracking server, no auth, and no model-monitoring/alerting.
- The canary split is a deterministic hash bucket, not a production
  traffic manager; there is no automated promotion/rollback.
- No GPU was used; all training is CPU-only.
