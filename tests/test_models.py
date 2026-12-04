import pytest
import torch
import torch.nn.functional as F
from torch import nn

from mnist_exp.models import CNN, MLP, MODEL_CONFIGS, build_model, count_params

ALL = sorted(MODEL_CONFIGS)


@pytest.mark.parametrize("name", ALL)
def test_output_shape_and_finite(name):
    out = build_model(name).eval()(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("name", ALL)
def test_eval_mode_is_deterministic(name):
    m = build_model(name).eval()
    x = torch.randn(4, 1, 28, 28)
    assert torch.allclose(m(x), m(x))


@pytest.mark.parametrize("name", ALL)
def test_gradients_flow_to_every_parameter(name):
    m = build_model(name).train()
    F.cross_entropy(m(torch.randn(8, 1, 28, 28)), torch.randint(0, 10, (8,))).backward()
    for pname, p in m.named_parameters():
        assert p.grad is not None, pname
        assert torch.isfinite(p.grad).all(), pname


@pytest.mark.parametrize("use_bn,p_drop", [(False, 0.0), (True, 0.0), (False, 0.3), (True, 0.3)])
def test_cnn_flags_add_exactly_the_requested_layers(use_bn, p_drop):
    mods = list(CNN(use_bn=use_bn, p_drop=p_drop).modules())
    assert any(isinstance(m, nn.BatchNorm2d) for m in mods) == use_bn
    assert any(isinstance(m, nn.Dropout) for m in mods) == (p_drop > 0)


def test_dropout_only_active_in_train_mode():
    m = CNN(p_drop=0.5)
    x = torch.randn(4, 1, 28, 28)
    m.train()
    assert not torch.allclose(m(x), m(x))   # маски разные
    m.eval()
    assert torch.allclose(m(x), m(x))


def test_param_counts_are_what_we_expect():
    assert count_params(build_model("1_MLP")) == 101_770
    assert count_params(build_model("2_SimpleCNN")) == 421_642
    # BatchNorm добавляет weight+bias на 32 и 64 канала
    assert count_params(build_model("3_CNN_BN")) == 421_642 + 2 * (32 + 64)
    # Dropout параметров не добавляет
    assert count_params(build_model("4_CNN_Full")) == count_params(build_model("3_CNN_BN"))


def test_wide_mlp_is_a_fair_size_control_for_cnn():
    mlp_wide, cnn = count_params(build_model("1b_MLP_wide")), count_params(build_model("2_SimpleCNN"))
    assert abs(mlp_wide - cnn) / cnn < 0.1


def test_unknown_model_gives_helpful_error():
    with pytest.raises(KeyError, match="Доступны"):
        build_model("nope")


@pytest.mark.parametrize("model", [MLP(), CNN(use_bn=True)], ids=["mlp", "cnn_bn"])
def test_can_overfit_tiny_batch(model):
    """Sanity check: если модель не заучивает 16 случайных примеров, в пайплайне баг."""
    torch.manual_seed(0)
    x, y = torch.randn(16, 1, 28, 28), torch.randint(0, 10, (16,))
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    model.train()
    for _ in range(150):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
