"""第5章　合成した設定で実験を実行する。"""
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf

from models import build_model
from settings import checked
from train import run


def prepare(cfg):
    names = [
        "lr", "batch_size", "epochs", "model_name", "seed",
        "activation", "schedule",
    ]
    expected = set(names) | {"profile", "model"}
    if set(cfg) != expected:
        raise ValueError("unexpected configuration keys")
    return checked(OmegaConf.create({k: cfg[k] for k in names}))


@hydra.main(version_base=None, config_path="conf",
            config_name="experiment")
def main(cfg):
    job = prepare(cfg)
    out = Path(HydraConfig.get().runtime.output_dir)
    OmegaConf.save(job, out / "job.yaml", resolve=True)
    params = OmegaConf.to_container(job, resolve=True)
    seeds = params.pop("seed")
    _, history, _ = run(
        **params, **seeds, factory=build_model,
        root=to_absolute_path("data"),
    )
    result = out / "scores.txt"
    result.write_text("\n".join(map(str, history)) + "\n")
    print(out, job.model_name, job.lr, history)


if __name__ == "__main__":
    main()
