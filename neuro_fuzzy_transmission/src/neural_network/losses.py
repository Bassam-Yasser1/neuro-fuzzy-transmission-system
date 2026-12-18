"""Mean squared error and its derivative, with optional per-output weights."""
from __future__ import annotations

from typing import Optional

import numpy as np


def mse(pred: np.ndarray, target: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Mean over samples of the (weighted) mean over outputs of the squared error."""
    err2 = (pred - target) ** 2
    if weights is not None:
        err2 = err2 * weights / np.mean(weights)
    return float(np.mean(err2))

# derivative of the loss of the prediction
def mse_grad(pred: np.ndarray, target: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """dL/dpred for :func:`mse` (same shape as ``pred``)."""
    g = 2.0 * (pred - target) / pred.size
    if weights is not None:
        g = g * weights / np.mean(weights)
    return g
