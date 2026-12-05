"""Модели для эксперимента.

Вместо четырёх копипастных классов - один CNN с флагами, чтобы между
вариантами менялась ровно одна вещь. Плюс «широкий» MLP как контроль:
он по числу параметров близок к CNN, и сравнение «MLP vs CNN» не смешивается
с «в CNN просто больше параметров».
"""
from __future__ import annotations

from typing import Callable

from torch import nn


class MLP(nn.Module):
    """Flatten -> Linear -> ReLU -> Linear."""

    def __init__(self, hidden: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """Два блока Conv(3x3) -> [BatchNorm] -> ReLU -> MaxPool, затем классификатор.

    use_bn  - добавлять ли BatchNorm2d после каждой свёртки.
    p_drop  - вероятность Dropout перед каждым из двух Linear (0 = без Dropout).
    """

    def __init__(self, use_bn: bool = False, p_drop: float = 0.0, num_classes: int = 10):
        super().__init__()

        def block(c_in: int, c_out: int) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(c_in, c_out, 3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.ReLU(), nn.MaxPool2d(2)]
            return layers

        def drop() -> list[nn.Module]:
            return [nn.Dropout(p_drop)] if p_drop > 0 else []

        self.net = nn.Sequential(
            *block(1, 32),
            *block(32, 64),
            nn.Flatten(),
            *drop(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            *drop(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# Имена сохранены из исходной тетради; 1b_MLP_wide - новый контроль по параметрам.
MODEL_CONFIGS: dict[str, Callable[[], nn.Module]] = {
    "1_MLP": lambda: MLP(hidden=128),
    "1b_MLP_wide": lambda: MLP(hidden=512),
    "2_SimpleCNN": lambda: CNN(use_bn=False, p_drop=0.0),
    "3_CNN_BN": lambda: CNN(use_bn=True, p_drop=0.0),
    "3b_CNN_Dropout": lambda: CNN(use_bn=False, p_drop=0.3),
    "4_CNN_Full": lambda: CNN(use_bn=True, p_drop=0.3),
}


def build_model(name: str) -> nn.Module:
    try:
        return MODEL_CONFIGS[name]()
    except KeyError:
        raise KeyError(f"Неизвестная модель {name!r}. Доступны: {sorted(MODEL_CONFIGS)}") from None


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
