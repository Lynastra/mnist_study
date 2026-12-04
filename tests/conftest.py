import pytest
import torch

from mnist_exp.data import make_synthetic


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


@pytest.fixture(scope="session")
def tiny_data():
    """Маленькая синтетика формата MNIST: тесты не качают данные и идут секунды."""
    return make_synthetic(n_train=256, n_val=64, n_test=64, seed=0, noise=6.0)
