"""Обучение и оценка. Никаких глобальных переменных: device и всё остальное передаётся явно."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Фиксирует все источники случайности. Вызывать ПЕРЕД созданием модели,
    иначе инициализация весов зависит от того, что выполнялось раньше."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, loader, optimizer, criterion, device):
    """Одна эпоха обучения. Возвращает (loss, acc) как среднее по ОБРАЗЦАМ (acc - доля 0..1).
    ВАЖНО: метрики считаются в train-режиме (с включённым Dropout, BatchNorm по батчу)
    и пока веса меняются, поэтому для сравнения с val они не годятся - см. fit(eval_train=True)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        n = y.size(0)
        total_loss += loss.item() * n
        correct += (out.argmax(1) == y).sum().item()
        total += n
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> dict:
    """Оценка в eval-режиме. Возвращает loss, acc, preds, labels. Веса не меняет."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds, labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out = model(X)
        n = y.size(0)
        total_loss += criterion(out, y).item() * n
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        total += n
        preds.append(pred.cpu())
        labels.append(y.cpu())
    return {
        "loss": total_loss / total,
        "acc": correct / total,
        "preds": torch.cat(preds).numpy(),
        "labels": torch.cat(labels).numpy(),
    }


@dataclass
class FitResult:
    history: list[dict]
    best_epoch: int          # 1-based
    best_val_loss: float
    stopped_early: bool


def fit(model, train_loader, val_loader, *, device, epochs: int = 10, lr: float = 1e-3,
        patience: int | None = 3, eval_train: bool = True, verbose: bool = True,
        checkpoint_path: str | None = None) -> FitResult:
    """Обучает модель и ВОЗВРАЩАЕТ в неё веса лучшей эпохи по val loss.

    patience - сколько эпох подряд без улучшения val loss терпим (None = все epochs эпох).
    eval_train - дополнительно считать train loss/acc в eval-режиме (честное сравнение с val).
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[dict] = []
    best_val, best_epoch, best_state = float("inf"), 0, None
    bad_epochs, stopped_early = 0, False

    for epoch in range(1, epochs + 1):
        run_loss, run_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val = evaluate(model, val_loader, criterion, device)
        rec = {
            "epoch": epoch,
            "train_loss_running": run_loss,
            "train_acc_running": run_acc,
            "val_loss": val["loss"],
            "val_acc": val["acc"],
        }
        if eval_train:
            tr = evaluate(model, train_loader, criterion, device)
            rec["train_loss"], rec["train_acc"] = tr["loss"], tr["acc"]
        history.append(rec)

        if val["loss"] < best_val:
            best_val, best_epoch = val["loss"], epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            if checkpoint_path:
                torch.save(best_state, checkpoint_path)
        else:
            bad_epochs += 1

        if verbose:
            tr_txt = f" | train(eval) loss {rec['train_loss']:.4f}" if eval_train else ""
            star = " *" if best_epoch == epoch else ""
            print(f"  epoch {epoch:2d}: running loss {run_loss:.4f}{tr_txt} | "
                  f"val loss {val['loss']:.4f}, acc {val['acc']:.4f}{star}")

        if patience is not None and bad_epochs >= patience:
            stopped_early = True
            if verbose:
                print(f"  early stop: {patience} эпох без улучшения, лучшая эпоха {best_epoch}")
            break

    model.load_state_dict(best_state)
    return FitResult(history, best_epoch, best_val, stopped_early)
