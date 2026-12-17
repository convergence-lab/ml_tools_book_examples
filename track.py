import hashlib
import json

import hydra
import mlflow
from omegaconf import OmegaConf

from models import build_model
from settings import checked
from train import run


def record(cfg, parent=None):
    cfg = checked(cfg)
    params = OmegaConf.to_container(cfg, resolve=True)
    seeds = params.pop("seed")
    name = f"{cfg.model_name}-{cfg.activation}-{cfg.schedule}"
    with mlflow.start_run(run_name=name, nested=mlflow.active_run() is not None) as active:
        if parent:
            mlflow.set_tag("source_run_id", parent)
        mlflow.log_params(params)
        mlflow.log_params({f"seed.{k}": v for k, v in seeds.items()})
        mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "config.yaml")

        def log_epoch(step, rate, score):
            mlflow.log_metrics(
                {"learning_rate": rate, "valid_accuracy": score},
                step=step,
            )

        ids, history, _ = run(
            **params, **seeds, factory=build_model, on_epoch=log_epoch
        )
        raw = json.dumps(ids)
        mlflow.log_text(raw, "split.json")
        mlflow.set_tag("split_sha256", hashlib.sha256(raw.encode()).hexdigest())
        print(active.info.run_id, history)
        return active.info.run_id, history[-1]


def restore(run_id):
    path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="config.yaml")
    return OmegaConf.load(path)


@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg):
    mlflow.set_experiment("fashion")
    record(cfg)


if __name__ == "__main__":
    main()
