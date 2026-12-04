import pytest
import torch
from torch import nn

from mnist_exp.data import make_loaders
from mnist_exp.models import CNN, MLP, build_model
from mnist_exp.train import evaluate, fit, set_seed, train_epoch

CRIT = nn.CrossEntropyLoss()


@pytest.fixture
def loaders(tiny_data):
    return make_loaders(*tiny_data, batch_size=32, seed=0)


def test_set_seed_makes_initialization_reproducible():
    set_seed(5)
    a = build_model("4_CNN_Full")
    set_seed(5)
    b = build_model("4_CNN_Full")
    set_seed(6)
    c = build_model("4_CNN_Full")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not all(torch.equal(p, q) for p, q in zip(a.parameters(), c.parameters()))


def test_evaluate_does_not_touch_weights_and_leaves_eval_mode(loaders, device):
    model = CNN(use_bn=True, p_drop=0.3).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    res = evaluate(model, loaders[1], CRIT, device)
    after = model.state_dict()
    assert not model.training
    assert all(torch.equal(before[k], after[k]) for k in before)   # в т.ч. running stats BatchNorm
    assert len(res["preds"]) == len(res["labels"]) == 64
    assert 0.0 <= res["acc"] <= 1.0


def test_evaluate_is_repeatable(loaders, device):
    model = CNN(use_bn=True, p_drop=0.3)
    a, b = evaluate(model, loaders[1], CRIT, device), evaluate(model, loaders[1], CRIT, device)
    assert a["loss"] == b["loss"]


def test_train_epoch_updates_weights_and_loss_goes_down(loaders, device):
    set_seed(0)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    before = [p.clone() for p in model.parameters()]
    first, _ = train_epoch(model, loaders[0], opt, CRIT, device)
    for _ in range(4):
        last, _ = train_epoch(model, loaders[0], opt, CRIT, device)
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    assert last < first


def test_fit_returns_weights_of_best_epoch(loaders, device):
    set_seed(0)
    model = CNN(use_bn=True, p_drop=0.3)
    res = fit(model, loaders[0], loaders[1], device=device, epochs=4, patience=None, verbose=False)
    best = min(r["val_loss"] for r in res.history)
    assert res.best_val_loss == pytest.approx(best)
    assert res.history[res.best_epoch - 1]["val_loss"] == pytest.approx(best)
    # главное: в модели лежат именно веса лучшей эпохи, а не последней
    assert evaluate(model, loaders[1], CRIT, device)["loss"] == pytest.approx(best, abs=1e-5)


def test_fit_early_stopping(loaders, device):
    # lr=0 -> веса не меняются -> val loss не улучшается после 1-й эпохи
    set_seed(0)
    res = fit(MLP(), loaders[0], loaders[1], device=device, epochs=10, lr=0.0, patience=2, verbose=False)
    assert res.stopped_early
    assert res.best_epoch == 1
    assert len(res.history) == 3        # эпоха 1 + 2 эпохи терпения


def test_fit_without_patience_runs_all_epochs(loaders, device):
    set_seed(0)
    res = fit(MLP(), loaders[0], loaders[1], device=device, epochs=3, patience=None, verbose=False)
    assert len(res.history) == 3
    assert not res.stopped_early


def test_fit_records_train_metrics_in_eval_mode_when_asked(loaders, device):
    set_seed(0)
    with_eval = fit(MLP(), *loaders[:2], device=device, epochs=1, verbose=False, eval_train=True)
    set_seed(0)
    without = fit(MLP(), *loaders[:2], device=device, epochs=1, verbose=False, eval_train=False)
    assert "train_loss" in with_eval.history[0]
    assert "train_loss" not in without.history[0]


def test_same_seed_gives_same_history(tiny_data, device):
    def run():
        set_seed(3)
        tr, va, te = make_loaders(*tiny_data, batch_size=32, seed=3)
        model = build_model("4_CNN_Full")          # BatchNorm + Dropout: самый «шумный» вариант
        return fit(model, tr, va, device=device, epochs=2, patience=None, verbose=False).history

    a, b = run(), run()
    for ra, rb in zip(a, b):
        assert ra["val_loss"] == pytest.approx(rb["val_loss"], abs=1e-5)
        assert ra["train_loss_running"] == pytest.approx(rb["train_loss_running"], abs=1e-5)
