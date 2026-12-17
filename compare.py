"""第14章　2×2×2条件で学習率と正解率を照合する。"""
from itertools import product

from models import build_model
from train import run


def main():
    reference = None
    axes = ("mlp", "cnn"), ("relu", "swish"), ("constant", "cosine")
    for model, activation, schedule in product(*axes):
        rates = []

        def collect(step, rate, accuracy):
            rates.append(rate)

        ids, history, _ = run(
            lr=0.003, model_name=model, factory=build_model,
            activation=activation, schedule=schedule,
            on_epoch=collect,
        )
        if reference is None:
            reference = ids
        assert ids == reference
        assert len(history) == len(rates) == 10
        assert rates[0] == 0.003
        if schedule == "constant":
            assert len(set(rates)) == 1
        else:
            assert all(a > b for a, b in zip(rates, rates[1:]))
        print(model, activation, schedule, history[-1])


if __name__ == "__main__":
    main()
