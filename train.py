import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_indices(size, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randperm(size, generator=g).tolist()
    return {"valid": ids[:1000], "train": ids[1000:6000]}


def activation_layer(name):
    if name == "swish":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(name)


def model_for(name, activation="swish"):
    if name == "mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(784, 64),
            activation_layer(activation), nn.Linear(64, 32),
            activation_layer(activation), nn.Linear(32, 10),
        )
    raise ValueError(name)


def train_epoch(model, loader, optimizer):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    for images, labels in loader:
        optimizer.zero_grad()
        scores = model(images)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        predicted = model(images).argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += len(labels)
    return correct / total


def make_schedule(optimizer, schedule, epochs):
    if schedule == "constant":
        return None
    if schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=0.0
        )
    raise ValueError(schedule)


def run(root="data", split=42, training=123, lr=0.001,
        batch_size=64, epochs=10, model_name="mlp",
        activation="swish", schedule="cosine",
        factory=model_for, on_epoch=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    FashionMNIST.mirrors = [
        "https://raw.githubusercontent.com/"
        "zalandoresearch/fashion-mnist/master/data/fashion/"
    ]
    data = FashionMNIST(root, train=True, download=True,
                        transform=ToTensor())
    ids = split_indices(len(data), split)
    order = torch.Generator().manual_seed(training)
    train = DataLoader(
        Subset(data, ids["train"]), batch_size=batch_size,
        shuffle=True, generator=order, num_workers=0,
    )
    valid = DataLoader(
        Subset(data, ids["valid"]), batch_size=batch_size,
        shuffle=False, num_workers=0,
        generator=torch.Generator().manual_seed(split),
    )
    seed_training(training)
    model = factory(model_name, activation)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = make_schedule(optimizer, schedule, epochs)
    history = []
    for epoch in range(1, epochs + 1):
        rate = optimizer.param_groups[0]['lr']
        train_epoch(model, train, optimizer)
        history.append(evaluate(model, valid))
        if on_epoch is not None:
            on_epoch(epoch, rate, history[-1])
        if scheduler is not None:
            scheduler.step()
    return ids, history, model


if __name__ == "__main__":
    ids, history, model = run()
    raw = json.dumps(ids).encode()
    Path("split.json").write_bytes(raw)
    print("split", hashlib.sha256(raw).hexdigest())
    print("valid_accuracy", history)
