"""Compare predictions on the same validation images."""
from torch import no_grad
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from train import run
from models import build_model


def predictions(name):
    ids, history, model = run(model_name=name, factory=build_model, lr=0.003)
    data = FashionMNIST("data", train=True, transform=ToTensor())
    loader = DataLoader(Subset(data, ids["valid"]), batch_size=64)
    model.eval()
    rows = {}
    predicted_shirts = 0
    coat_as_shirt = 0
    with no_grad():
        for images, labels in loader:
            for y, pred in zip(labels.tolist(), model(images).argmax(1).tolist()):
                predicted_shirts += data.classes[pred] == "Shirt"
                coat_as_shirt += data.classes[y] == "Coat" and data.classes[pred] == "Shirt"
                index = ids["valid"][len(rows)]
                rows[index] = (data.classes[y], y == pred)
    assert len(rows) == 1000
    assert sum(ok for _, ok in rows.values()) / len(rows) == history[-1]
    print(name, "predicted Shirt", predicted_shirts, "Coat as Shirt", coat_as_shirt)
    return rows


if __name__ == "__main__":
    a, b = predictions("mlp"), predictions("cnn")
    assert a.keys() == b.keys()
    counts = {}
    for index, (label, mlp) in a.items():
        assert b[index][0] == label
        row = counts.setdefault(label, [0, 0, 0, 0])
        row[2 * mlp + b[index][1]] += 1
    print("class: neither, CNN only, MLP only, both")
    for key in sorted(counts):
        print(key, *counts[key])
    print("total", *map(sum, zip(*counts.values())))
    for name in ("mlp", "cnn"):
        print(name, sum(p.numel() for p in build_model(name).parameters()))
