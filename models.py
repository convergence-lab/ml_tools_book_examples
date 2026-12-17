"""第13章　Fashion-MNIST用のMLPとCNN。"""

from torch import nn

from train import activation_layer, model_for


def build_cnn(activation="swish"):
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        activation_layer(activation),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        activation_layer(activation),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10),
    )


def build_model(name, activation="swish"):
    if name == "cnn":
        return build_cnn(activation)
    if name == "mlp":
        return model_for("mlp", activation)
    raise ValueError(f"Unknown model: {name}")
