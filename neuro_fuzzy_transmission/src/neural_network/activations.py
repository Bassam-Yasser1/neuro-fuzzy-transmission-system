"""Activation functions and their derivatives (NumPy, element-wise)."""
from __future__ import annotations

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def relu_grad(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    """d relu / dz, given the pre-activation ``z`` (and activation ``a``, unused)."""
    return (z > 0.0).astype(z.dtype)


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable: never exponentiates a large positive number.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def sigmoid_grad(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    """d sigmoid / dz expressed through the activation ``a = sigmoid(z)``."""
    return a * (1.0 - a)


def linear(z: np.ndarray) -> np.ndarray:
    return z


def linear_grad(z: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.ones_like(z)


ACTIVATIONS = {
    "relu": (relu, relu_grad),
    "sigmoid": (sigmoid, sigmoid_grad),
    "linear": (linear, linear_grad),
}
