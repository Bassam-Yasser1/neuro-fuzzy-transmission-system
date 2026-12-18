"""Build the six ordered neural-network input features from pedals and vehicle state.

Order (identical in data generation, training, model metadata and runtime inference):
    0 throttle_percent  1 throttle_rate_pct_per_s  2 vehicle_speed_kmh
    3 vehicle_accel_m_s2  4 brake_percent  5 road_gradient_deg
Each feature is clipped to the range in ``config/hybrid.json``.  Normalisation with training
statistics is the neural network's job, not the extractor's.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.simulation.vehicle import VehicleState
from src.utils.config import HybridConfig, load_hybrid_config

# prepares the data for the nn
class FeatureExtractor:
    def __init__(self,config: Optional[HybridConfig] = None) -> None:
        self.config = config or load_hybrid_config()
        bounds = np.asarray(self.config.feature_bounds, dtype=float)
        self._lo, self._hi = bounds[:, 0], bounds[:, 1]
        self.reset()

    @property
    def feature_names(self) -> tuple:
        return self.config.feature_names
    
#   resets the previous throttle data 
    def reset(self) -> None:
        self._prev_throttle: Optional[float] = None

#   this gets the data for the nn
    def extract(self,
                state: VehicleState,  # state is an object that golds the current state of the car 
                throttle_pct: float,
                brake_pct: float,
                dt: float) -> np.ndarray:
        """Return the (6,) feature vector for the current step.

        ``throttle_pct`` / ``brake_pct`` are the driver's pedal positions (what the pedal asks
        for, before ignition or brake suppression).  The throttle rate is the finite difference
        to the previous call (0 on the first call after a reset).
        """
#       check value of dt
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be a positive finite number, got {dt!r}")

#       get the value of throttle and throttle rate
        throttle = float(throttle_pct)
        if self._prev_throttle is None:
            rate = 0.0
        else:
            rate = (throttle - self._prev_throttle) / dt

#       update the prev_throttle for the next iteration
        self._prev_throttle = throttle

#       put the data into the array to be returned
        raw = np.array([throttle, rate, state.speed_kmh, state.accel_mps2,
                        float(brake_pct), state.road_gradient_deg], dtype=float)
        
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"non-finite feature values: {raw}")
        
#       returns the clipped features for the nn
        return np.clip(raw, self._lo, self._hi)
