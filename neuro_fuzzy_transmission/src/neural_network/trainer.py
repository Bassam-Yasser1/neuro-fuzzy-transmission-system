"""Mini-batch training loop with validation history, early stopping and regression metrics.

Targets are given in *model output units* (0..1 per output); use :func:`to_unit_targets` to
convert demand (0..100) / style (0..1) labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.neural_network.losses import mse, mse_grad
from src.neural_network.model import NeuralNetwork
from src.neural_network.optimizers import SGD


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 0.01
    momentum: float = 0.9
    patience: int = 15                 # early stopping on validation loss; 0 = off
    seed: int = 0
    output_weights: Sequence[float] = (1.0, 1.0)
    anchor_lambda: float = 0.0         # L2 pull towards the starting weights (fine-tuning)


@dataclass
class TrainHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    best_epoch: int = -1
    stopped_early: bool = False

    def as_dict(self) -> Dict:
        return {"train_loss": self.train_loss, "val_loss": self.val_loss,
                "best_epoch": self.best_epoch, "stopped_early": self.stopped_early}


def to_unit_targets(model: NeuralNetwork, Y: np.ndarray) -> np.ndarray:
    return np.asarray(Y, dtype=float) / model.output_scale


def evaluate_loss(model: NeuralNetwork, X: np.ndarray, Yu: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    return mse(model.forward(model.normalize(X)), Yu, weights)


def train(model: NeuralNetwork, X: np.ndarray, Yu: np.ndarray, X_val: Optional[np.ndarray] = None,
          Y_val: Optional[np.ndarray] = None, cfg: TrainConfig = TrainConfig(),
          log_every: int = 0, log=print, anchor_params=None) -> TrainHistory:
    """Train in place on raw features ``X`` and unit targets ``Yu``; restores the best weights.

    Normalisation statistics are NOT changed here: call ``model.fit_normalization`` on the training
    split first (base training); fine-tuning keeps the base model's statistics.  With
    ``cfg.anchor_lambda > 0`` the weights are pulled towards ``anchor_params`` (default: the
    starting weights).
    """
    X = np.asarray(X, float)
    Yu = np.asarray(Yu, float)
    if len(X) != len(Yu) or len(X) == 0:
        raise ValueError("X and Y must be non-empty and the same length")
    rng = np.random.default_rng(cfg.seed)
    w = np.asarray(cfg.output_weights, float)
    Xn = model.normalize(X)
    Xn_val = model.normalize(X_val) if X_val is not None and len(X_val) else None
    anchor = None
    if cfg.anchor_lambda > 0:
        anchor = [p.copy() for p in anchor_params] if anchor_params is not None else model.get_params()
    opt = SGD(model.layers, cfg.learning_rate, cfg.momentum, anchor=anchor, anchor_lambda=cfg.anchor_lambda)
    hist = TrainHistory()
    best, best_params, bad = np.inf, model.get_params(), 0
    n = len(Xn)
    # Training loss per epoch is measured on a fixed random subset (at most 50k samples) to save time.
    loss_idx = np.sort(rng.choice(n, size=min(n, 50_000), replace=False))
    for epoch in range(cfg.epochs):
        order = rng.permutation(n)
        for start in range(0, n, cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            pred = model.forward(Xn[idx], train=True)
            model.backward(mse_grad(pred, Yu[idx], w))
            opt.step()
        hist.train_loss.append(mse(model.forward(Xn[loss_idx]), Yu[loss_idx], w))
        if Xn_val is not None:
            val = mse(model.forward(Xn_val), Y_val, w)
            hist.val_loss.append(val)
        else:
            val = hist.train_loss[-1]
        if val < best - 1e-7:
            best, best_params, bad, hist.best_epoch = val, model.get_params(), 0, epoch
        else:
            bad += 1
        if log_every and (epoch % log_every == 0 or epoch == cfg.epochs - 1):
            log(f"epoch {epoch:4d}  train {hist.train_loss[-1]:.5f}" + (f"  val {val:.5f}" if Xn_val is not None else ""))
        if cfg.patience and bad >= cfg.patience:
            hist.stopped_early = True
            break
    model.set_params(best_params)
    return hist


def regression_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """MAE, MSE, RMSE and R^2 of one output (same units as the inputs)."""
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    err = pred - target
    mse_v = float(np.mean(err ** 2))
    var = float(np.var(target))
    return {"mae": float(np.mean(np.abs(err))), "mse": mse_v, "rmse": float(np.sqrt(mse_v)),
            "r2": float(1.0 - mse_v / var) if var > 1e-12 else float("nan")}
