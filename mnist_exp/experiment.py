"""Запуск эксперимента: каждая модель x несколько seed'ов, результаты в CSV/JSON/графики.

Примеры:
    python -m mnist_exp.experiment                       # все модели, 3 seed'а, MNIST
    python -m mnist_exp.experiment --seeds 0 1 2 3 4 --epochs 15
    python -m mnist_exp.experiment --models 2_SimpleCNN 4_CNN_Full --seeds 0 1 2
    python -m mnist_exp.experiment --synthetic --epochs 2   # быстрый прогон без скачивания
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch import nn

from .data import load_mnist, make_loaders, make_synthetic
from .models import MODEL_CONFIGS, build_model, count_params
from .train import evaluate, fit, get_device, set_seed

BEST = "лучшая"
WITHIN_NOISE = "в пределах шума"
DIFFERENT = "отличается"
TOO_FEW = "мало seed'ов"


def run_one(name: str, seed: int, train_ds, val_ds, test_ds, *, device, epochs: int, lr: float,
            batch_size: int, patience: int | None, eval_train: bool = True, verbose: bool = True):
    """Один прогон (модель, seed). Возвращает (строка результатов, история, матрица ошибок)."""
    set_seed(seed)  # до создания модели: инициализация весов определяется seed'ом
    train_loader, val_loader, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size, seed)
    model = build_model(name).to(device)

    t0 = time.perf_counter()
    result = fit(model, train_loader, val_loader, device=device, epochs=epochs, lr=lr,
                 patience=patience, eval_train=eval_train, verbose=verbose)
    elapsed = time.perf_counter() - t0

    # В model загружены веса лучшей эпохи по val loss; тест смотрим один раз, после выбора.
    test = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    y, p = test["labels"], test["preds"]
    best_rec = result.history[result.best_epoch - 1]
    row = {
        "model": name,
        "seed": seed,
        "n_params": count_params(model),
        "epochs_run": len(result.history),
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "best_val_acc": best_rec["val_acc"],
        "test_loss": test["loss"],
        "test_acc": test["acc"],
        "test_precision": precision_score(y, p, average="macro", zero_division=0),
        "test_recall": recall_score(y, p, average="macro", zero_division=0),
        "test_f1": f1_score(y, p, average="macro", zero_division=0),
        "train_time_s": elapsed,
    }
    cm = confusion_matrix(y, p, labels=list(range(10)))
    return row, result.history, cm


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Среднее и разброс по seed'ам для каждой модели (std - выборочное, ddof=1)."""
    g = runs.groupby("model")
    summary = g.agg(
        n_seeds=("seed", "nunique"),
        n_params=("n_params", "first"),
        best_epoch_mean=("best_epoch", "mean"),
        val_loss_mean=("best_val_loss", "mean"),
        val_loss_std=("best_val_loss", "std"),
        test_acc_mean=("test_acc", "mean"),
        test_acc_std=("test_acc", "std"),
        test_acc_min=("test_acc", "min"),
        test_acc_max=("test_acc", "max"),
        test_f1_mean=("test_f1", "mean"),
        test_f1_std=("test_f1", "std"),
        time_mean_s=("train_time_s", "mean"),
    )
    return summary


def compare_to_best(summary: pd.DataFrame) -> pd.DataFrame:
    """Грубая проверка: отличается ли модель от лучшей по test acc больше, чем на 2 стандартные ошибки.
    Это эвристика (при малом числе seed'ов нормальное приближение неточно), но она не даёт
    объявить победителем разницу, которая меньше разброса между запусками."""
    s = summary.copy()
    best = s["test_acc_mean"].idxmax()
    b = s.loc[best]
    diffs, labels = [], []
    for name, r in s.iterrows():
        diff = r["test_acc_mean"] - b["test_acc_mean"]
        diffs.append(diff)
        if name == best:
            labels.append(BEST)
        elif r["n_seeds"] < 2 or b["n_seeds"] < 2 or math.isnan(r["test_acc_std"]) or math.isnan(b["test_acc_std"]):
            labels.append(TOO_FEW)
        else:
            se = math.sqrt(r["test_acc_std"] ** 2 / r["n_seeds"] + b["test_acc_std"] ** 2 / b["n_seeds"])
            labels.append(WITHIN_NOISE if abs(diff) <= 2 * se else DIFFERENT)
    s["diff_vs_best"] = diffs
    s["vs_best"] = labels
    return s


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=10, help="максимум эпох (есть early stopping)")
    p.add_argument("--patience", type=int, default=3, help="эпох без улучшения val loss до остановки")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--models", nargs="+", default=list(MODEL_CONFIGS), choices=list(MODEL_CONFIGS))
    p.add_argument("--synthetic", action="store_true", help="синтетические данные вместо MNIST (для проверки пайплайна)")
    p.add_argument("--device", default=None, help="cpu / cuda / mps; по умолчанию автоопределение")
    p.add_argument("--no-train-eval", action="store_true", help="не считать train-метрики в eval-режиме (быстрее)")
    p.add_argument("--no-report", action="store_true", help="не строить графики и report.md")
    p.add_argument("--resume", action="store_true",
                   help="дописывать к результатам в --out: уже посчитанные (модель, seed) пропускаются")
    return p.parse_args(argv)


CONFIG_KEYS = ("epochs", "patience", "lr", "batch_size", "synthetic", "no_train_eval")


def _save(out: Path, rows, histories, cms) -> None:
    """Сохраняем после КАЖДОГО прогона (runs.csv последним: по нему определяется, что уже готово),
    чтобы разрыв сессии в Colab не стоил всего эксперимента."""
    (out / "histories.json").write_text(json.dumps(histories, ensure_ascii=False))
    np.savez(out / "confusion.npz", **cms)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)


def main(argv=None) -> pd.DataFrame:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in CONFIG_KEYS}
    cfg_path = out / "config.json"

    rows, histories, cms = [], {}, {}
    if args.resume and (out / "runs.csv").exists():
        if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
            raise SystemExit("--resume: настройки отличаются от тех, с которыми начат прогон в этой папке "
                             "(см. config.json). Верните прежние настройки или укажите другую папку --out.")
        rows = pd.read_csv(out / "runs.csv").to_dict("records")
        histories = json.loads((out / "histories.json").read_text())
        with np.load(out / "confusion.npz") as z:
            cms = {k: z[k] for k in z.files}
        print(f"resume: уже готово {len(rows)} прогонов")
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    done = {(r["model"], int(r["seed"])) for r in rows}

    device = get_device(args.device)
    print(f"device: {device}")
    if args.synthetic:
        train_ds, val_ds, test_ds = make_synthetic(noise=6.0)
    else:
        train_ds, val_ds, test_ds = load_mnist(args.data_dir)
    print(f"train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")

    for name in args.models:
        for seed in args.seeds:
            if (name, seed) in done:
                print(f"\n=== {name} | seed {seed}: уже посчитано, пропускаю ===")
                continue
            print(f"\n=== {name} | seed {seed} ===")
            row, hist, cm = run_one(
                name, seed, train_ds, val_ds, test_ds, device=device, epochs=args.epochs, lr=args.lr,
                batch_size=args.batch_size, patience=args.patience, eval_train=not args.no_train_eval)
            rows.append(row)
            histories[f"{name}|{seed}"] = hist
            cms[f"{name}|{seed}"] = cm
            done.add((name, seed))
            _save(out, rows, histories, cms)
            print(f"  -> test acc {row['test_acc']:.4f}, F1 {row['test_f1']:.4f}, best epoch {row['best_epoch']}")

    runs = pd.DataFrame(rows)
    summary = compare_to_best(summarize(runs))
    summary.to_csv(out / "summary.csv")

    cols = ["n_params", "n_seeds", "val_loss_mean", "test_acc_mean", "test_acc_std", "vs_best"]
    print("\n" + "=" * 70 + "\nИТОГ (test acc - доля, std по seed'ам)\n" + "=" * 70)
    print(summary[cols].to_string(float_format=lambda v: f"{v:.4f}"))

    if not args.no_report:
        from .report import make_report
        make_report(out, config={"epochs": args.epochs, "patience": args.patience, "lr": args.lr,
                                 "batch_size": args.batch_size, "seeds": sorted(runs["seed"].unique().tolist()),
                                 "synthetic": args.synthetic})
        print(f"\nОтчёт и графики: {out.resolve()}")
    return summary


if __name__ == "__main__":
    main()
