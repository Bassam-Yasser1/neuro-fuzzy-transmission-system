"""Driver-acceleration-demand estimators (output 0..100 %).

Interface: ``predict(features) -> float`` with the six ordered features from
:class:`FeatureExtractor`.  The trained neural network (Track B) will implement the same
interface; until then a transparent heuristic stands in.  Results produced with the heuristic
are development-only and must not be reported as Neuro-Fuzzy results.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np

from src.utils.config import HybridConfig, load_hybrid_config


class DemandEstimator(Protocol):
    def predict(self, features: np.ndarray) -> float: ...


class HeuristicDemandEstimator:
    """Placeholder: throttle position plus a boost while the pedal is being pushed down,
    scaled down by brake pressure.

        demand = clip((throttle + rate_gain * max(throttle_rate, 0)) * (1 - brake / 100), 0, 100)
    """

    def __init__(self, rate_gain: float = 0.25) -> None:
        self.rate_gain = float(rate_gain)

    def predict(self, features: np.ndarray) -> float:
        f = np.asarray(features, dtype=float)
        if f.shape != (6,):
            raise ValueError(f"expected 6 features, got shape {f.shape}")
        throttle, rate, brake = f[0], f[1], f[4]
        demand = (throttle + self.rate_gain * max(rate, 0.0)) * (1.0 - brake / 100.0)
        return float(min(max(demand, 0.0), 100.0))


def create_estimator(config: Optional[HybridConfig] = None) -> DemandEstimator:
    cfg = config or load_hybrid_config()
    if cfg.estimator_type == "heuristic":
        return HeuristicDemandEstimator(cfg.heuristic_rate_gain)
    raise NotImplementedError(
        "estimator.type = 'neural_network' needs the trained model from Track B "
        "(steps 7-9); use 'heuristic' until then")
