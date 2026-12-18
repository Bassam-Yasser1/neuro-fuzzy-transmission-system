"""Driver-acceleration-demand estimators (output 0..100 %).

Interface: ``predict(features) -> float`` with the six ordered features from
:class:`FeatureExtractor`.  Estimators that also estimate the driving style implement
``predict_full(features) -> (demand 0..100, style 0..1)``; the hybrid controller then uses the
style to bias the shift score.

* :class:`NeuralDemandEstimator` - the trained custom NumPy network (shared base model or a
  driver profile's personalised copy).
* :class:`HeuristicDemandEstimator` - transparent fallback used when no trained model exists.
  Results produced with it are development-only and must not be reported as Neuro-Fuzzy results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol, Tuple

import numpy as np

from src.neural_network.model import NeuralNetwork
from src.utils import paths
from src.utils.config import HybridConfig, load_hybrid_config
from src.utils.log import get_logger

log = get_logger(__name__)

# interface for the Estimator with a "predict" function
# to depend on abstraction
# both HeuristicDemandEstimator and NeuralDemandEstimator implement it
class DemandEstimator(Protocol):
    def predict(self, features: np.ndarray) -> float: ...

# fallback, generation of dataset, comparisons for eval of nn
class HeuristicDemandEstimator:
    """Placeholder: throttle position plus a boost while the pedal is being pushed down,
    scaled down by brake pressure.

        demand = clip((throttle + rate_gain * max(throttle_rate, 0)) * (1 - brake / 100), 0, 100)
    """

#   rate_gain is the the effectivness of throttle_rate on the demand
#   default value for rate_gain = 0.25
    def __init__(self, rate_gain: float = 0.25) -> None:
        self.rate_gain = float(rate_gain)

#   predict only depend on 3 features: throttle, throttle_rate, brake
    def predict(self, features: np.ndarray) -> float:
        f = np.asarray(features, dtype=float)
        if f.shape != (6,):
            raise ValueError(f"expected 6 features, got shape {f.shape}")
        throttle, rate, brake = f[0], f[1], f[4]

#       apply demand calculations
        demand = (throttle + self.rate_gain * max(rate, 0.0)) * (1.0 - brake / 100.0)

#       return demand value 
        return float(min(max(demand, 0.0), 100.0))


class NeuralDemandEstimator:
    """Wraps a trained :class:`NeuralNetwork` (outputs: demand 0..100, style 0..1)."""

    def __init__(self, model: NeuralNetwork) -> None:
        self.model = model
        md = model.metadata or {}
        self.learned_style = md.get("learned_style")         # profile models only
        self.profile_id = md.get("profile_id")

#   depends on the full 6 features
    def predict_full(self, features: np.ndarray) -> Tuple[float, float]:
        f = np.asarray(features, dtype=float)
        if f.shape != (6,):
            raise ValueError(f"expected 6 features, got shape {f.shape}")

#       call the nn to get the prediction
        demand, style = self.model.predict(f)

#       return the prediction: demand (0 - 100), style (0 - 1)
        return float(min(max(demand, 0.0), 100.0)), float(min(max(style, 0.0), 1.0))

#   this method calls predict_full and only gets the demand 
#   to implement the interface we need to have this method
    def predict(self, features: np.ndarray) -> float:
        return self.predict_full(features)[0]

# get the model path to use it to predict
def resolve_model_path(config: HybridConfig) -> Path:
    p = Path(config.model_path)
    return p if p.is_absolute() else paths.PROJECT_ROOT / p

# handle the estimation and allows the fallback in case of not finding a model
def create_estimator(config: Optional[HybridConfig] = None, allow_fallback: bool = False) -> DemandEstimator:
    """Estimator selected by ``estimator.type``.

    With ``neural_network`` the base model is loaded from ``estimator.model_path``; if it does not
    exist yet (``scripts/train_nn.py`` not run) this raises, unless ``allow_fallback`` is set, in
    which case the heuristic is returned with a warning (the game stays playable).
    """
    cfg = config or load_hybrid_config()
    if cfg.estimator_type == "heuristic":
        return HeuristicDemandEstimator(cfg.heuristic_rate_gain)
    path = resolve_model_path(cfg)
    try:
        return NeuralDemandEstimator(NeuralNetwork.load(path))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if not allow_fallback:
            raise FileNotFoundError(f"cannot load the trained model {path} ({exc}); "
                                    "run scripts/generate_dataset.py and scripts/train_nn.py") from exc
        log.warning("No usable trained model at %s (%s); using the heuristic estimator.", path, exc)
        return HeuristicDemandEstimator(cfg.heuristic_rate_gain)
