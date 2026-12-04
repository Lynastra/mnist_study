"""Данные: загрузка MNIST, фиксированный train/val split, загрузчики с воспроизводимым порядком батчей."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081


def split_train_val(dataset: Dataset, val_size: int = 10_000, split_seed: int = 42):
    """Делит датасет на train/val. Split зависит ТОЛЬКО от split_seed,
    поэтому все модели и все seed'ы обучения видят одни и те же val-данные."""
    n = len(dataset)
    if not 0 < val_size < n:
        raise ValueError(f"val_size должен быть в диапазоне (0, {n}), получено {val_size}")
    gen = torch.Generator().manual_seed(split_seed)
    train, val = random_split(dataset, [n - val_size, val_size], generator=gen)
    return train, val


def to_normalized_tensors(raw: torch.Tensor, targets: torch.Tensor) -> TensorDataset:
    """uint8 [N,28,28] -> float32 [N,1,28,28], нормализованные как ToTensor()+Normalize(mean, std).
    Делается один раз при загрузке: так каждая эпоха не тратит время CPU на декодирование картинок
    (на Colab с 2 vCPU это иначе становится узким местом вместо GPU)."""
    x = raw.float().div(255.0).sub(MNIST_MEAN).div(MNIST_STD).unsqueeze(1)
    return TensorDataset(x, targets.long())


def load_mnist(root: str = "./data", val_size: int = 10_000, split_seed: int = 42):
    """Возвращает (train, val, test). torchvision импортируется здесь,
    чтобы тесты и остальной код не зависели от него и от скачивания."""
    from torchvision import datasets

    full_train = datasets.MNIST(root, train=True, download=True)
    test = datasets.MNIST(root, train=False, download=True)
    full_train = to_normalized_tensors(full_train.data, full_train.targets)
    test = to_normalized_tensors(test.data, test.targets)
    train, val = split_train_val(full_train, val_size, split_seed)
    return train, val, test


def make_synthetic(n_train: int = 2000, n_val: int = 500, n_test: int = 500,
                   seed: int = 0, noise: float = 1.5, num_classes: int = 10):
    """Синтетика формата MNIST (1x28x28): у каждого класса свой шаблон + шум.
    Нужна для быстрых тестов и smoke-прогона пайплайна без скачивания данных."""
    g = torch.Generator().manual_seed(seed)
    templates = torch.randn(num_classes, 1, 28, 28, generator=g)

    def make(n: int) -> TensorDataset:
        y = torch.randint(0, num_classes, (n,), generator=g)
        x = templates[y] + noise * torch.randn(n, 1, 28, 28, generator=g)
        return TensorDataset(x, y)

    return make(n_train), make(n_val), make(n_test)


def make_loaders(train: Dataset, val: Dataset, test: Dataset,
                 batch_size: int = 64, seed: int = 0, num_workers: int = 0):
    """Порядок батчей в train зависит от seed (отдельный генератор, а не глобальный RNG)."""
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=g, num_workers=num_workers)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
