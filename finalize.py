"""第15章　選択したRunを再現してから最終モデルを作る。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from models import build_model
from track import record, restore
from train import evaluate, make_schedule, seed_training, train_epoch


def check_replay(source_id, replay_id, epochs):
    client = mlflow.MlflowClient()
    old, new = (client.get_run(i) for i in (source_id, replay_id))
    if old.info.status != "FINISHED" or old.data.params != new.data.params:
        raise ValueError("Check source status and parameters")
    if old.data.tags.get("split_sha256") != new.data.tags["split_sha256"]:
        raise ValueError("Data split changed")

    def curve(run_id, metric):
        points = client.get_metric_history(run_id, metric)
        return sorted((point.step, point.value) for point in points)

    for metric in ("valid_accuracy", "learning_rate"):
        expected = curve(source_id, metric)
        if [step for step, _ in expected] != list(range(1, epochs + 1)):
            raise ValueError("Incomplete source history")
        if expected != curve(replay_id, metric):
            raise ValueError(f"History changed: {metric}")


def fit_final(cfg, indices):
    data = FashionMNIST("data", train=True, transform=ToTensor())
    if len(indices) != 6000 or len(set(indices)) != 6000:
        raise ValueError("Expected 6000 unique training indices")
    order = torch.Generator().manual_seed(cfg.seed.training)
    loader = DataLoader(Subset(data, indices), batch_size=cfg.batch_size,
                        shuffle=True, generator=order)
    seed_training(cfg.seed.training)
    model = build_model(cfg.model_name, cfg.activation)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = make_schedule(optimizer, cfg.schedule, cfg.epochs)
    for step in range(1, cfg.epochs + 1):
        rate = optimizer.param_groups[0]["lr"]
        train_epoch(model, loader, optimizer)
        mlflow.log_metric("learning_rate", rate, step=step)
        if scheduler is not None:
            scheduler.step()
    return model


def finalize(source_id):
    cfg = restore(source_id)
    mlflow.set_experiment("fashion")
    replay_id, _ = record(cfg, parent=source_id)
    check_replay(source_id, replay_id, cfg.epochs)
    path = mlflow.artifacts.download_artifacts(
        run_id=replay_id, artifact_path="split.json"
    )
    ids = json.loads(Path(path).read_text())
    indices = ids["train"] + ids["valid"]
    tags = {"source_run_id": source_id, "replay_run_id": replay_id}
    with mlflow.start_run(run_name="final-" + cfg.model_name, tags=tags) as final:
        mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "config.yaml")
        mlflow.log_text(json.dumps(indices), "train_ids.json")
        mlflow.log_params({"model_name": cfg.model_name, "lr": cfg.lr,
                           "epochs": cfg.epochs, "batch_size": cfg.batch_size,
                           "activation": cfg.activation, "schedule": cfg.schedule,
                           "train_size": len(indices), "optimizer": "Adam"})
        model = fit_final(cfg, indices)
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.pt"
            torch.save(model.state_dict(), weights)
            mlflow.log_artifact(str(weights))
        saved = mlflow.artifacts.download_artifacts(
            run_id=final.info.run_id, artifact_path="weights.pt"
        )
        restored = build_model(cfg.model_name, cfg.activation)
        restored.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True))
        for key, value in model.state_dict().items():
            if not torch.equal(value, restored.state_dict()[key]):
                raise ValueError(f"Weight mismatch: {key}")
        test = FashionMNIST("data", train=False, transform=ToTensor())
        loader = DataLoader(test, batch_size=cfg.batch_size, shuffle=False)
        score = evaluate(restored, loader)
        mlflow.log_metric("test_accuracy", score)
        mlflow.log_param("test_size", len(test))
        mlflow.log_text(json.dumps(test.classes), "classes.json")
        print("final", final.info.run_id, len(indices), len(test), score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source_run_id")
    finalize(parser.parse_args().source_run_id)
