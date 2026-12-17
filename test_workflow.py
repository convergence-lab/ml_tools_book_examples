"""データのダウンロードを必要としない確認。"""
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment import prepare
from models import build_model
from settings import load_settings
from train import evaluate, make_schedule, split_indices, train_epoch


def test_split():
    ids = split_indices(60000, 42)
    assert len(set(ids["train"])) == 5000
    assert len(set(ids["valid"])) == 1000
    assert set(ids["train"]).isdisjoint(ids["valid"])


@pytest.mark.parametrize("bad", ["epochs=0", "lr=-1", "batch_size=0"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        load_settings([bad])


def test_composition():
    folder = Path(__file__).resolve().parent / "conf"
    with initialize_config_dir(
        config_dir=str(folder), version_base=None
    ):
        cfg = compose(
            config_name="experiment",
            overrides=["model=cnn", "profile=full"],
        )
        job = prepare(cfg)
    assert (job.model_name, job.lr, job.epochs) == ("cnn", 0.003, 10)
    assert job.activation == "swish"
    assert job.schedule == "cosine"


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_update(name):
    torch.manual_seed(123)
    x = torch.rand(9, 1, 28, 28)
    y = torch.arange(9)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)
    model = build_model(name)
    assert model(x[:1]).shape == (1, 10)
    assert sum(isinstance(m, nn.SiLU) for m in model) == 2
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    before = model[-1].weight.detach().clone()
    train_epoch(model, loader, opt)
    assert not torch.equal(before, model[-1].weight)
    assert torch.isfinite(model[-1].weight).all()
    assert 0 <= evaluate(model, loader) <= 1


@pytest.mark.parametrize("mode", ["cosine", "constant"])
def test_rates(mode):
    p = nn.Parameter(torch.ones(1))
    opt = torch.optim.Adam([p], lr=0.003)
    scheduler = make_schedule(opt, mode, 10)
    rates = []
    for _ in range(10):
        rates.append(opt.param_groups[0]["lr"])
        opt.zero_grad()
        p.square().sum().backward()
        opt.step()
        if scheduler is not None:
            scheduler.step()
    assert rates[0] == 0.003
    if mode == "constant":
        assert len(set(rates)) == 1
    else:
        assert all(x > y for x, y in zip(rates, rates[1:]))
        assert rates[5] == pytest.approx(0.0015)
        assert rates[-1] > 0
        assert opt.param_groups[0]["lr"] == 0
