"""Fully connected layer with forward and backward propagation."""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.neural_network.activations import ACTIVATIONS

# forward and backpropagation logic

class Dense:
    """``a = activation(x @ W + b)``; ``W`` has shape (n_in, n_out).

    Initialisation: He-normal (std = sqrt(2 / n_in)) for ReLU layers, small Xavier-normal
    (std = sqrt(1 / n_in)) otherwise (the sigmoid output layer).  Biases start at zero.
    """

    def __init__(self, n_in: int, n_out: int, activation: str, rng: Optional[np.random.Generator] = None) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; expected one of {tuple(ACTIVATIONS)}")
        if n_in < 1 or n_out < 1:
            raise ValueError("layer sizes must be >= 1")
        rng = rng or np.random.default_rng(0)
        std = np.sqrt(2.0 / n_in) if activation == "relu" else np.sqrt(1.0 / n_in)
        self.W = rng.normal(0.0, std, size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.activation = activation
        self._f, self._df = ACTIVATIONS[activation]
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = self._z = self._a = None

    @property
    def n_in(self) -> int:
        return self.W.shape[0]

    @property
    def n_out(self) -> int:
        return self.W.shape[1]

    def forward(self, x: np.ndarray, train: bool = False) -> np.ndarray:
        z = x @ self.W + self.b
        a = self._f(z)
        if train:                       # cache only what backward needs
            self._x, self._z, self._a = x, z, a
        return a

    def backward(self, grad_a: np.ndarray) -> np.ndarray:
        """Given dL/da (batch, n_out), store dL/dW and dL/db and return dL/dx (batch, n_in)."""
        if self._x is None:
            raise RuntimeError("backward() called before forward(train=True)")
        grad_z = grad_a * self._df(self._z, self._a)
        self.dW = self._x.T @ grad_z
        self.db = grad_z.sum(axis=0)
        return grad_z @ self.W.T
