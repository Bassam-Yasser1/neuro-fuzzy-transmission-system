"""Mini-batch gradient descent with optional (classical) momentum and L2 anchoring.

``anchor`` (used for per-profile fine-tuning) pulls every weight towards a reference set of
weights (the shared base model): the update adds ``anchor_lambda * (w - w_ref)`` to each gradient,
i.e. the L2-SP penalty ``anchor_lambda / 2 * ||w - w_ref||^2``.  It keeps a profile's network close
to what the base model knows while it adapts to one driver.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from src.neural_network.layers import Dense


class SGD:
    def __init__(self, layers: Sequence[Dense], learning_rate: float = 0.01, momentum: float = 0.0,
                 anchor: Optional[List[np.ndarray]] = None, anchor_lambda: float = 0.0) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.layers = list(layers)
        self.lr = float(learning_rate)
        self.momentum = float(momentum)
        self.anchor = anchor
        self.anchor_lambda = float(anchor_lambda)
        if anchor is not None and len(anchor) != 2 * len(self.layers):
            raise ValueError("anchor must hold (W, b) for every layer")
        self._v = [np.zeros_like(p) for layer in self.layers for p in (layer.W, layer.b)]

    def step(self) -> None:
        i = 0
        for layer in self.layers:
            for name, grad_name in (("W", "dW"), ("b", "db")):
                p = getattr(layer, name)
                g = getattr(layer, grad_name)
                if self.anchor is not None and self.anchor_lambda > 0:
                    g = g + self.anchor_lambda * (p - self.anchor[i])
                self._v[i] = self.momentum * self._v[i] - self.lr * g
                p += self._v[i]
                i += 1
