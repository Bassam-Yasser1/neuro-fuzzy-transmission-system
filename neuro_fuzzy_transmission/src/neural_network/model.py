"""Feed-forward network model: layers + input normalisation + output scaling + JSON save/load.

The network maps the six ordered features (``FEATURE_NAMES``) to two sigmoid outputs in 0..1:

* ``demand`` - driver acceleration demand, scaled to 0..100 %;
* ``style``  - driving style, 0 = calm .. 1 = aggressive (unscaled).

Inputs are standardised with the mean / std of the *training split* (stored in the model file and
reloaded with it).  ``predict`` takes raw (clipped) features; training works on normalised inputs
and 0..1 targets.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.neural_network.layers import Dense
from src.utils.config import FEATURE_NAMES

MODEL_FORMAT = "neuro-fuzzy-mlp/1"
OUTPUT_NAMES = ("demand", "style")
OUTPUT_SCALE = (100.0, 1.0)


class NeuralNetwork:
    def __init__(self, layer_sizes: Sequence[int] = (6, 16, 12, 2), hidden_activation: str = "relu",
                 output_activation: str = "sigmoid", seed: int = 0,
                 output_names: Sequence[str] = OUTPUT_NAMES, output_scale: Sequence[float] = OUTPUT_SCALE) -> None:
        sizes = [int(s) for s in layer_sizes]
        if len(sizes) < 2:
            raise ValueError("need at least an input and an output size")
        if sizes[0] != len(FEATURE_NAMES):
            raise ValueError(f"input size must be {len(FEATURE_NAMES)} (the fixed feature order)")
        if sizes[-1] != len(output_names) or len(output_scale) != len(output_names):
            raise ValueError("output size, output_names and output_scale must agree")
        rng = np.random.default_rng(seed)
        self.layers: List[Dense] = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            act = output_activation if i == len(sizes) - 2 else hidden_activation
            self.layers.append(Dense(n_in, n_out, act, rng))
        self.layer_sizes = tuple(sizes)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.output_names = tuple(output_names)
        self.output_scale = np.asarray(output_scale, dtype=float)
        self.x_mean = np.zeros(sizes[0])
        self.x_std = np.ones(sizes[0])
        self.metadata: Dict[str, Any] = {}

    # ------------------------------------------------------------------ normalisation
    def fit_normalization(self, X: np.ndarray) -> None:
        """Set the input mean / std from (training) data; constant columns get std 1."""
        X = np.asarray(X, dtype=float)
        self.x_mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.x_std = np.where(std > 1e-9, std, 1.0)

    def normalize(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.x_mean) / self.x_std

    # ------------------------------------------------------------------ propagation
    def forward(self, Xn: np.ndarray, train: bool = False) -> np.ndarray:
        """Normalised inputs (batch, 6) -> outputs in 0..1 (batch, n_out)."""
        a = Xn
        for layer in self.layers:
            a = layer.forward(a, train)
        return a

    def backward(self, grad_out: np.ndarray) -> None:
        g = grad_out
        for layer in reversed(self.layers):
            g = layer.backward(g)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Raw features (batch, 6) or (6,) -> scaled outputs (batch, n_out) or (n_out,)."""
        X = np.asarray(X, dtype=float)
        single = X.ndim == 1
        out = self.forward(self.normalize(X.reshape(1, -1) if single else X)) * self.output_scale
        return out[0] if single else out

    # ------------------------------------------------------------------ parameters
    def get_params(self) -> List[np.ndarray]:
        return [p.copy() for layer in self.layers for p in (layer.W, layer.b)]

    def set_params(self, params: Sequence[np.ndarray]) -> None:
        if len(params) != 2 * len(self.layers):
            raise ValueError("parameter count does not match the architecture")
        for i, layer in enumerate(self.layers):
            W, b = np.asarray(params[2 * i], float), np.asarray(params[2 * i + 1], float)
            if W.shape != layer.W.shape or b.shape != layer.b.shape:
                raise ValueError(f"layer {i}: parameter shapes do not match")
            layer.W, layer.b = W.copy(), b.copy()

    def copy(self) -> "NeuralNetwork":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": MODEL_FORMAT,
            "feature_names": list(FEATURE_NAMES),
            "layer_sizes": list(self.layer_sizes),
            "hidden_activation": self.hidden_activation,
            "output_activation": self.output_activation,
            "output_names": list(self.output_names),
            "output_scale": self.output_scale.tolist(),
            "normalization": {"mean": self.x_mean.tolist(), "std": self.x_std.tolist()},
            "layers": [{"W": l.W.tolist(), "b": l.b.tolist(), "activation": l.activation} for l in self.layers],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NeuralNetwork":
        if d.get("format") != MODEL_FORMAT:
            raise ValueError(f"unsupported model format {d.get('format')!r}")
        if tuple(d["feature_names"]) != FEATURE_NAMES:
            raise ValueError("model feature order does not match the runtime feature order")
        m = cls(d["layer_sizes"], d["hidden_activation"], d["output_activation"],
                output_names=d["output_names"], output_scale=d["output_scale"])
        m.set_params([np.asarray(x, float) for l in d["layers"] for x in (l["W"], l["b"])])
        m.x_mean = np.asarray(d["normalization"]["mean"], float)
        m.x_std = np.asarray(d["normalization"]["std"], float)
        m.metadata = dict(d.get("metadata") or {})
        if m.x_mean.shape != (len(FEATURE_NAMES),) or m.x_std.shape != (len(FEATURE_NAMES),) or np.any(m.x_std <= 0):
            raise ValueError("invalid normalisation statistics in model file")
        return m

    def save(self, path: os.PathLike) -> None:
        """Atomic write (temp file + rename) so a crash never leaves a half-written model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=1)
                fh.write("\n")
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    @classmethod
    def load(cls, path: os.PathLike) -> "NeuralNetwork":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def try_load(path: Optional[os.PathLike]) -> Optional[NeuralNetwork]:
    """Load a model, or return None if the file is missing or unreadable."""
    if path is None:
        return None
    try:
        return NeuralNetwork.load(path)
    except (OSError, ValueError, KeyError, TypeError):
        return None
