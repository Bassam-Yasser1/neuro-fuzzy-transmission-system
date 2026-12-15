"""Neuro-Fuzzy shift controller: features -> demand estimator -> fuzzy -> safety -> gearbox.

One call to :meth:`HybridController.control` per physics step, *before* ``vehicle.step``:

    out = controller.control(vehicle, throttle_pct, brake_pct)
    vehicle.step(throttle_pct, brake_pct)

The demand estimate really is the first fuzzy input (``driver_demand``); the same pipeline
runs in Eco, Normal and Sport (only the fuzzy shift-score bias differs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.fuzzy.inference import FuzzyController, FuzzyResult, ShiftRequest
from src.hybrid.estimators import DemandEstimator, create_estimator
from src.hybrid.features import FeatureExtractor
from src.hybrid.safety import ShiftDecision, ShiftSafetyLayer
from src.simulation.engine import IgnitionState
from src.simulation.vehicle import Vehicle
from src.utils.config import HybridConfig, VehicleConfig, load_hybrid_config


@dataclass(frozen=True)
class HybridOutput:
    time_s: float
    features: np.ndarray
    demand: float                    # estimator output, 0..100
    score: float                     # fuzzy shift score, -100..100
    request: ShiftRequest            # fuzzy request before the safety layer
    decision: ShiftDecision          # after the safety layer (and transmission acceptance)
    mode: str
    fuzzy: Optional[FuzzyResult] = None


class HybridController:
    def __init__(self, vehicle_config: VehicleConfig, hybrid_config: Optional[HybridConfig] = None,
                 fuzzy: Optional[FuzzyController] = None, estimator: Optional[DemandEstimator] = None,
                 mode: str = "normal", keep_fuzzy_detail: bool = False) -> None:
        self.hybrid_config = hybrid_config or load_hybrid_config()
        self.fuzzy = fuzzy or FuzzyController(mode=mode)
        self.fuzzy.set_mode(mode)
        self.estimator = estimator or create_estimator(self.hybrid_config)
        self.extractor = FeatureExtractor(self.hybrid_config)
        self.safety = ShiftSafetyLayer(vehicle_config, self.hybrid_config)
        self.keep_fuzzy_detail = keep_fuzzy_detail
        self.mode = mode

    def set_mode(self, mode: str) -> None:
        self.fuzzy.set_mode(mode)
        self.mode = mode

    def reset(self) -> None:
        self.extractor.reset()
        self.safety.reset()

    def control(self, vehicle: Vehicle, throttle_pct: float, brake_pct: float) -> HybridOutput:
        state = vehicle.state
        features = self.extractor.extract(state, throttle_pct, brake_pct, vehicle.dt)
        demand = float(self.estimator.predict(features))

        if state.ignition is IgnitionState.RUNNING:
            detail = self.fuzzy.evaluate_detailed(
                driver_demand=demand, engine_rpm=state.engine_rpm, engine_load=state.engine_load_pct,
                road_gradient=state.road_gradient_deg, brake_pressure=brake_pct)
            score, request = detail.score, detail.action
        else:                                   # engine OFF/STARTING: nothing to decide
            detail, score, request = None, 0.0, ShiftRequest.MAINTAIN

        decision = self.safety.decide(request, state, score)
        applied = None
        if decision.shift:
            applied = vehicle.request_shift(decision.target_gear, decision.bypass_cooldown)
        decision = self.safety.register(decision, applied)
        return HybridOutput(state.time_s, features, demand, score, request, decision, self.mode,
                            detail if self.keep_fuzzy_detail else None)
