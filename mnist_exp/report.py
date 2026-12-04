"""Графики и report.md по сохранённым результатам (runs.csv, summary.csv, histories.json, confusion.npz)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # без pyplot: не меняем backend, в т.ч. в Jupyter/Colab
from matplotlib.ticker import MaxNLocator


def _stack(histories: dict, model: str, key: str) -> np.ndarray:
    """Матрица [seed, epoch] со значением key; у более рано остановленных прогонов хвост = NaN."""
    series = [[r[key] for r in h] for k, h in histories.items() if k.split("|")[0] == model]
    width = max(len(s) for s in series)
    arr = np.full((len(series), width), np.nan)
    for i, s in enumerate(series):
        arr[i, : len(s)] = s
    return arr


def plot_learning_curves(histories: dict, models: list[str], path: Path) -> None:
    fig = Figure(figsize=(17, 4.5))
    axes = fig.subplots(1, 3)
    for model in models:
        val_loss = _stack(histories, model, "val_loss")
        val_acc = _stack(histories, model, "val_acc")
        has_train = "train_loss" in next(iter(histories.values()))[0]
        panels = [(axes[0], val_loss, "Val loss (среднее ± std по seed'ам)"),
                  (axes[1], val_acc, "Val accuracy")]
        if has_train:
            panels.append((axes[2], val_loss - _stack(histories, model, "train_loss"),
                           "Разрыв val loss − train loss (оба в eval-режиме)"))
        for ax, arr, title in panels:
            mean, std = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
            x = np.arange(1, len(mean) + 1)
            line, = ax.plot(x, mean, marker="o", label=model)
            ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=line.get_color())
            ax.set_title(title)
            ax.set_xlabel("эпоха")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, alpha=0.3)
    axes[0].legend()
    if not has_train:
        axes[2].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_seed_scatter(runs: pd.DataFrame, path: Path) -> None:
    """Test acc каждого прогона отдельной точкой: видно, больше ли разброс между seed'ами, чем между моделями."""
    models = list(runs["model"].unique())
    fig = Figure(figsize=(8, 4.5))
    ax = fig.subplots()
    for i, m in enumerate(models):
        vals = runs.loc[runs["model"] == m, "test_acc"].to_numpy() * 100
        ax.scatter(np.full_like(vals, i, dtype=float), vals, alpha=0.7, s=40)
        ax.hlines(vals.mean(), i - 0.25, i + 0.25, color="black", linewidth=2)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=20)
    ax.set_ylabel("test accuracy, %")
    ax.set_title("Test acc по seed'ам (точки) и среднее (чёрная линия)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def plot_confusions(cms: dict, path: Path) -> None:
    """Матрицы ошибок (сумма по seed'ам) с обнулённой диагональю, чтобы были видны именно ошибки."""
    names = list(cms)
    cols = min(3, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig = Figure(figsize=(5 * cols, 4.5 * rows))
    axes = fig.subplots(rows, cols, squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        cm = np.array(cms[name], dtype=float)
        np.fill_diagonal(cm, 0)
        im = ax.imshow(cm, cmap="Reds")
        ax.set_title(f"{name}: только ошибки (сумма по seed'ам)")
        ax.set_xlabel("предсказано")
        ax.set_ylabel("истинный класс")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def _fmt(mean: float, std: float, scale: float = 100.0, nd: int = 2) -> str:
    if pd.isna(std):
        return f"{mean * scale:.{nd}f}"
    return f"{mean * scale:.{nd}f} ± {std * scale:.{nd}f}"


def write_report_md(summary: pd.DataFrame, path: Path, config: dict) -> None:
    lines = [
        "# Результаты эксперимента",
        "",
        f"Seed'ы: {config['seeds']}; максимум эпох: {config['epochs']}, early stopping patience: {config['patience']}; "
        f"lr: {config['lr']}; batch size: {config['batch_size']}"
        + ("; **синтетические данные (проверка пайплайна, не MNIST!)**" if config.get("synthetic") else ""),
        "",
        "Тест оценивается один раз, на весах лучшей по val loss эпохи. ± это std по seed'ам.",
        "",
        "| Модель | Параметров | Лучшая эпоха (ср.) | Val loss | Test acc, % | Test F1, % | Относительно лучшей |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in summary.iterrows():
        lines.append(
            f"| {name} | {int(r['n_params']):,} | {r['best_epoch_mean']:.1f} | "
            f"{_fmt(r['val_loss_mean'], r['val_loss_std'], 1, 4)} | "
            f"{_fmt(r['test_acc_mean'], r['test_acc_std'])} | {_fmt(r['test_f1_mean'], r['test_f1_std'])} | {r['vs_best']} |"
        )
    lines += [
        "",
        "«в пределах шума» значит: разница средних не больше двух стандартных ошибок. Такие различия нельзя "
        "выдавать за эффект архитектуры без большего числа seed'ов.",
        "",
        "Графики: `learning_curves.png`, `seed_scatter.png`, `confusion.png`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_report(out_dir, config: dict) -> None:
    out = Path(out_dir)
    runs = pd.read_csv(out / "runs.csv")
    summary = pd.read_csv(out / "summary.csv", index_col="model")
    histories = json.loads((out / "histories.json").read_text())
    with np.load(out / "confusion.npz") as z:      # ключи вида "модель|seed"; суммируем по seed'ам
        per_run = {k: z[k] for k in z.files}
    cms: dict = {}
    for model in summary.index:
        cms[model] = sum(v for k, v in per_run.items() if k.split("|")[0] == model)
    models = list(summary.index)

    plot_learning_curves(histories, models, out / "learning_curves.png")
    plot_seed_scatter(runs, out / "seed_scatter.png")
    plot_confusions(cms, out / "confusion.png")
    write_report_md(summary, out / "report.md", config)
