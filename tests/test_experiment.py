import json
import math

import pandas as pd
import pytest

from mnist_exp import experiment
from mnist_exp.experiment import BEST, DIFFERENT, TOO_FEW, WITHIN_NOISE, compare_to_best, summarize


def _runs(acc_by_model):
    rows = [{"model": m, "seed": s, "n_params": 1, "best_epoch": 3, "best_val_loss": 0.1, "test_acc": a,
             "test_f1": a, "train_time_s": 1.0}
            for m, accs in acc_by_model.items() for s, a in enumerate(accs)]
    return pd.DataFrame(rows)


def test_summarize_mean_and_std():
    s = summarize(_runs({"a": [0.98, 0.99, 1.00]}))
    assert s.loc["a", "test_acc_mean"] == pytest.approx(0.99)
    assert s.loc["a", "test_acc_std"] == pytest.approx(0.01)   # ddof=1
    assert s.loc["a", "n_seeds"] == 3


def test_compare_flags_noise_vs_real_difference():
    runs = _runs({
        "best": [0.990, 0.991, 0.989],
        "close": [0.989, 0.992, 0.988],     # разница меньше шума
        "far": [0.970, 0.971, 0.969],       # заметно хуже
    })
    cmp = compare_to_best(summarize(runs))
    assert cmp.loc["best", "vs_best"] == BEST
    assert cmp.loc["close", "vs_best"] == WITHIN_NOISE
    assert cmp.loc["far", "vs_best"] == DIFFERENT
    assert cmp.loc["far", "diff_vs_best"] < 0


def test_compare_with_one_seed_refuses_to_judge():
    cmp = compare_to_best(summarize(_runs({"a": [0.99], "b": [0.98]})))
    assert cmp.loc["b", "vs_best"] == TOO_FEW
    assert math.isnan(cmp.loc["b", "test_acc_std"])


def test_smoke_full_pipeline_on_synthetic_data(tmp_path):
    summary = experiment.main([
        "--synthetic", "--out", str(tmp_path), "--seeds", "0", "1", "--epochs", "2",
        "--models", "1_MLP", "4_CNN_Full", "--device", "cpu"])
    runs = pd.read_csv(tmp_path / "runs.csv")
    assert len(runs) == 4                                   # 2 модели x 2 seed'а
    assert set(summary.index) == {"1_MLP", "4_CNN_Full"}
    for f in ["summary.csv", "histories.json", "confusion.npz", "report.md",
              "learning_curves.png", "seed_scatter.png", "confusion.png"]:
        assert (tmp_path / f).exists(), f
    assert "синтетические" in (tmp_path / "report.md").read_text(encoding="utf-8")


def _cli(out, seeds, epochs="1", resume=True):
    args = ["--synthetic", "--out", str(out), "--seeds", *map(str, seeds), "--epochs", epochs,
            "--models", "1_MLP", "--device", "cpu", "--no-report"]
    return experiment.main(args + (["--resume"] if resume else []))


def test_resume_skips_finished_runs_and_appends_new_ones(tmp_path):
    _cli(tmp_path, [0])
    first = pd.read_csv(tmp_path / "runs.csv")
    _cli(tmp_path, [0, 1])
    second = pd.read_csv(tmp_path / "runs.csv")
    assert sorted(second["seed"]) == [0, 1]                       # seed 0 не задвоился
    old = second[second["seed"] == 0].iloc[0]
    assert old["train_time_s"] == first.iloc[0]["train_time_s"]   # и не пересчитывался
    assert set(json.loads((tmp_path / "histories.json").read_text())) == {"1_MLP|0", "1_MLP|1"}


def test_resume_refuses_changed_settings(tmp_path):
    _cli(tmp_path, [0], epochs="1")
    with pytest.raises(SystemExit, match="config.json"):
        _cli(tmp_path, [1], epochs="2")


def test_without_resume_results_are_overwritten(tmp_path):
    _cli(tmp_path, [0, 1], resume=False)
    _cli(tmp_path, [0], resume=False)
    assert list(pd.read_csv(tmp_path / "runs.csv")["seed"]) == [0]


def test_runs_are_saved_after_every_run(tmp_path, monkeypatch):
    """Если сессия оборвётся на втором прогоне, первый должен уже лежать на диске."""
    real = experiment.run_one
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("сессия Colab отвалилась")
        return real(*a, **kw)

    monkeypatch.setattr(experiment, "run_one", flaky)
    with pytest.raises(RuntimeError):
        _cli(tmp_path, [0, 1])
    assert list(pd.read_csv(tmp_path / "runs.csv")["seed"]) == [0]
