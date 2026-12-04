import pytest
import torch
from torch.utils.data import TensorDataset

from mnist_exp.data import MNIST_MEAN, MNIST_STD, make_loaders, make_synthetic, split_train_val, to_normalized_tensors


@pytest.fixture
def ds():
    return TensorDataset(torch.arange(100).float().unsqueeze(1), torch.arange(100))


def test_split_sizes_and_no_overlap(ds):
    train, val = split_train_val(ds, val_size=20)
    assert (len(train), len(val)) == (80, 20)
    assert set(train.indices).isdisjoint(val.indices)
    assert set(train.indices) | set(val.indices) == set(range(100))


def test_split_depends_only_on_split_seed(ds):
    a, _ = split_train_val(ds, 20, split_seed=1)
    b, _ = split_train_val(ds, 20, split_seed=1)
    c, _ = split_train_val(ds, 20, split_seed=2)
    assert list(a.indices) == list(b.indices)
    assert list(a.indices) != list(c.indices)


@pytest.mark.parametrize("bad", [0, 100, 150, -5])
def test_split_rejects_bad_val_size(ds, bad):
    with pytest.raises(ValueError):
        split_train_val(ds, bad)


def _first_labels(loader):
    return next(iter(loader))[1].tolist()


def test_train_batch_order_is_reproducible_per_seed(tiny_data):
    tr, va, te = tiny_data
    a = _first_labels(make_loaders(tr, va, te, 32, seed=1)[0])
    b = _first_labels(make_loaders(tr, va, te, 32, seed=1)[0])
    c = _first_labels(make_loaders(tr, va, te, 32, seed=2)[0])
    assert a == b
    assert a != c


def test_val_and_test_loaders_are_not_shuffled(tiny_data):
    tr, va, te = tiny_data
    _, val_loader, test_loader = make_loaders(tr, va, te, 32, seed=0)
    for loader in (val_loader, test_loader):
        first = [y.tolist() for _, y in loader]
        second = [y.tolist() for _, y in loader]
        assert first == second


def test_synthetic_has_mnist_format_and_all_classes(tiny_data):
    tr, _, _ = tiny_data
    x, y = tr.tensors
    assert x.shape[1:] == (1, 28, 28)
    assert set(y.tolist()) == set(range(10))


def test_synthetic_is_reproducible():
    a = make_synthetic(10, 5, 5, seed=3)[0].tensors[0]
    b = make_synthetic(10, 5, 5, seed=3)[0].tensors[0]
    assert torch.equal(a, b)


def test_to_normalized_tensors_matches_totensor_plus_normalize_formula():
    raw = torch.tensor([[[0, 255], [51, 102]]], dtype=torch.uint8)            # [1, 2, 2]
    raw = torch.nn.functional.pad(raw, (0, 26, 0, 26))                        # -> [1, 28, 28], остальное 0
    ds = to_normalized_tensors(raw, torch.tensor([7]))
    x, y = ds.tensors
    assert x.shape == (1, 1, 28, 28) and x.dtype == torch.float32
    assert y.dtype == torch.long and y.item() == 7
    expect = lambda v: (v / 255 - MNIST_MEAN) / MNIST_STD
    assert x[0, 0, 0, 0].item() == pytest.approx(expect(0))
    assert x[0, 0, 0, 1].item() == pytest.approx(expect(255))
    assert x[0, 0, 1, 0].item() == pytest.approx(expect(51))
