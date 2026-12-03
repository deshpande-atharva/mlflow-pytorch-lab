"""Registry test: log a tiny PyTorch model to a throwaway local MLflow
tracking dir, register it, set the champion alias, and load it back
through the registry URI — the same code path the server uses."""

import mlflow
import torch
from mlflow.tracking import MlflowClient

from mlflow_pytorch_lab.data import build_vocab
from mlflow_pytorch_lab.models import NewsClassifier


def test_register_and_load_via_alias(tmp_path):
    tracking = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("registry-test")
    vocab = build_vocab(["graphics card renders", "pitcher threw fastball"], vocab_size=20)
    model = NewsClassifier(len(vocab), emb_dim=8, num_classes=4)

    with mlflow.start_run() as run:
        mlflow.pytorch.log_model(model, "model", serialization_format="pickle")
    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", "test-classifier")
    client.set_registered_model_alias("test-classifier", "champion", version.version)

    loaded = mlflow.pytorch.load_model("models:/test-classifier@champion")
    assert isinstance(loaded, NewsClassifier)
    loaded.eval()
    with torch.no_grad():
        out = loaded(torch.tensor([2, 3, 4]), torch.tensor([0]))
    assert out.shape == (1, 4)

    mv = client.get_model_version_by_alias("test-classifier", "champion")
    assert mv.version == version.version
