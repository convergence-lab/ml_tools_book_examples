"""第4章　設定を検証してから学習を始める。"""
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
import sys

from omegaconf import OmegaConf


@dataclass
class Seed:
    split: int = 42
    training: int = 123


@dataclass
class Settings:
    seed: Seed = field(default_factory=Seed)
    lr: float = 0.001
    batch_size: int = 64
    epochs: int = 10
    model_name: str = "mlp"
    activation: str = "swish"
    schedule: str = "cosine"


def checked(raw):
    schema = OmegaConf.structured(Settings)
    resolved = OmegaConf.to_container(
        raw, resolve=True, throw_on_missing=True
    )
    cfg = OmegaConf.merge(schema, resolved)
    if not isfinite(cfg.lr) or cfg.lr <= 0:
        raise ValueError("lr must be finite and positive")
    if cfg.epochs < 1 or cfg.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if cfg.model_name not in {"mlp", "cnn"}:
        raise ValueError("unknown model")
    if cfg.activation not in {"swish", "relu"}:
        raise ValueError("unknown activation")
    if cfg.schedule not in {"cosine", "constant"}:
        raise ValueError("unknown schedule")
    for value in (cfg.seed.split, cfg.seed.training):
        if not 0 <= value < 2**32:
            raise ValueError("seed outside allowed range")
    return cfg


def load_settings(overrides):
    path = Path(__file__).with_name("config.yaml")
    base = OmegaConf.load(path)
    patch = OmegaConf.from_dotlist(overrides)
    return checked(OmegaConf.merge(base, patch))


if __name__ == "__main__":
    cfg = load_settings(sys.argv[1:])
    print(OmegaConf.to_yaml(cfg))
    OmegaConf.save(cfg, "resolved.yaml", resolve=True)
