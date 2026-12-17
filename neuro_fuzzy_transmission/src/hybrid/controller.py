"""Neuro-Fuzzy shift controller: features -> demand estimator -> fuzzy -> safety -> gearbox.

One call to :meth:`HybridController.control` per physics step, *before* ``vehicle.step``:

    out = controller.control(vehicle, throttle_pct, brake_pct)
    vehicle.step(throttle_pct, brake_pct)

The demand estimate really is the first fuzzy input (``driver_demand``); the same pipeline
runs in Eco, Normal and Sport (only the fuzzy shift-score bias differs).

Driving style: when the estimator is the neural network it also outputs a driving style
(0 calm .. 1 aggressive).  The per-step style is smoothed with an exponential moving average
(``style.ema_time_constant_s``; updated only during active driving, so idling does not drift it) that
starts from the driver profile's learned style.  It adds a shift-score bias on top of the mode
bias:  ``style_bias = score_bias_gain * (1 - 2 * style)``  - a calm driver's car upshifts earlier,
an aggressive driver's car holds gears longer and downshifts sooner.  The combined mode + style bias
is clipped to the range spanned by the calibrated mode biases (Sport .. Eco, -15 .. +15): the style
moves the car *within* the envelope the modes were tuned and safety-tested for, never beyond it
(Sport plus an extra aggressive bias held gears up to the RPM limit and hunted between gears).

Auto mode (``mode="auto"``, what the game uses): the driver does not pick a mode; the neural
network does.  The fuzzy controller runs its neutral calibration and the *whole* mode bias comes
from the smoothed style, interpolated through the calibrated mode biases: style 0 -> Eco (+15),
0.5 -> Normal (0), 1 -> Sport (-15).  The mode shown to the driver (``active_mode``) is the band the
style is in (``style.auto_mode_thresholds``, with hysteresis so it does not flicker on a boundary).
Without a style (heuristic estimator) auto mode behaves like Normal.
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
from src.utils.config import AUTO_MODE, SESSION_MODES, HybridConfig, VehicleConfig, load_hybrid_config


def mode_for_style(style: float, thresholds=(0.35, 0.65), current: Optional[str] = None,
                   hysteresis: float = 0.0) -> str:
    """Eco / Normal / Sport band of a style value; with ``current`` the style has to cross a
    band boundary by ``hysteresis`` before the band changes."""
    lo, hi = thresholds
    if current == "eco":
        lo += hysteresis
    elif current == "normal":
        lo, hi = lo - hysteresis, hi + hysteresis
    elif current == "sport":
        hi -= hysteresis
    if style < lo:
        return "eco"
    return "normal" if style < hi else "sport"


def style_score(style: Optional[float]) -> Optional[int]:
    """Style as the 0..100 number shown to the driver."""
    return None if style is None else int(round(min(max(style, 0.0), 1.0) * 100))


@dataclass(frozen=True)
class HybridOutput:
    time_s: float
    features: np.ndarray
    demand: float                    # estimator output, 0..100
    score: float                     # fuzzy shift score, -100..100
    request: ShiftRequest            # fuzzy request before the safety layer
    decision: ShiftDecision          # after the safety layer (and transmission acceptance)
    mode: str                        # mode in effect (auto mode: the one the network picked)
    fuzzy: Optional[FuzzyResult] = None
    style: Optional[float] = None    # smoothed driving style 0..1 (None without an NN estimator)
    style_bias: float = 0.0          # shift-score bias from the style


class HybridController:
    def __init__(self, vehicle_config: VehicleConfig, hybrid_config: Optional[HybridConfig] = None,
                 fuzzy: Optional[FuzzyController] = None, estimator: Optional[DemandEstimator] = None,
                 mode: str = "normal", keep_fuzzy_detail: bool = False, use_style: bool = True) -> None:
        self.hybrid_config = hybrid_config or load_hybrid_config()
        if mode not in SESSION_MODES:
            raise ValueError(f"unknown driving mode {mode!r}; expected one of {SESSION_MODES}")
        self.fuzzy = fuzzy or FuzzyController(mode="normal")
        self.estimator = estimator or create_estimator(self.hybrid_config)
        self.extractor = FeatureExtractor(self.hybrid_config)
        self.safety = ShiftSafetyLayer(vehicle_config, self.hybrid_config)
        self.keep_fuzzy_detail = keep_fuzzy_detail
        self.style_params = self.hybrid_config.style
        self._has_style = use_style and hasattr(self.estimator, "predict_full")
        prior = getattr(self.estimator, "learned_style", None)
        self.style_prior = float(prior) if prior is not None else 0.5
        self.style: Optional[float] = self.style_prior if self._has_style else None
        self.set_mode(mode)

    @property
    def auto(self) -> bool:
        return self.mode == AUTO_MODE

    def set_mode(self, mode: str) -> None:
        if mode not in SESSION_MODES:
            raise ValueError(f"unknown driving mode {mode!r}; expected one of {SESSION_MODES}")
        self.mode = mode
        self.fuzzy.set_mode("normal" if mode == AUTO_MODE else mode)
        self.active_mode = self._pick_mode(None)

    def _pick_mode(self, current: Optional[str]) -> str:
        if not self.auto:
            return self.mode
        if self.style is None:
            return "normal"
        p = self.style_params
        return mode_for_style(self.style, p.auto_mode_thresholds, current, p.auto_mode_hysteresis)

    def reset(self) -> None:
        self.extractor.reset()
        self.safety.reset()
        if self._has_style:
            self.style = self.style_prior
        self.active_mode = self._pick_mode(None)

    @property
    def style_bias(self) -> float:
        """Style bias actually applied (after clipping mode + style to the calibrated mode range)."""
        if self.style is None:
            return 0.0
        biases = self.fuzzy.config.mode_shift_bias
        if self.auto:                           # Eco (style 0) .. Normal (0.5) .. Sport (1), on top of Normal
            s = min(max(self.style, 0.0), 1.0)
            a, b = (biases["eco"], biases["normal"]) if s < 0.5 else (biases["normal"], biases["sport"])
            t = s / 0.5 if s < 0.5 else (s - 0.5) / 0.5
            return a + (b - a) * t - biases["normal"]
        raw = self.style_params.score_bias_gain * (1.0 - 2.0 * self.style)
        lo, hi = min(biases.values()), max(biases.values())
        mode_bias = biases[self.mode]
        return min(max(mode_bias + raw, lo), hi) - mode_bias

    def _update_style(self, raw_style: float, state, throttle_pct: float, brake_pct: float, dt: float) -> None:
        active = throttle_pct > 2.0 or brake_pct > 2.0 or state.speed_kmh > 3.0
        if state.ignition is IgnitionState.RUNNING and active:
            alpha = min(1.0, dt / self.style_params.ema_time_constant_s)
            self.style += alpha * (raw_style - self.style)

    def control(self, vehicle: Vehicle, throttle_pct: float, brake_pct: float) -> HybridOutput:
        state = vehicle.state
        features = self.extractor.extract(state, throttle_pct, brake_pct, vehicle.dt)
        if self._has_style:
            demand, raw_style = self.estimator.predict_full(features)
            self._update_style(raw_style, state, throttle_pct, brake_pct, vehicle.dt)
            self.active_mode = self._pick_mode(self.active_mode)
        else:
            demand = float(self.estimator.predict(features))
        style_bias = self.style_bias

        if state.ignition is IgnitionState.RUNNING:
            detail = self.fuzzy.evaluate_detailed(
                driver_demand=demand, engine_rpm=state.engine_rpm, engine_load=state.engine_load_pct,
                road_gradient=state.road_gradient_deg, brake_pressure=brake_pct, extra_bias=style_bias)
            score, request = detail.score, detail.action
        else:                                   # engine OFF/STARTING: nothing to decide
            detail, score, request = None, 0.0, ShiftRequest.MAINTAIN

        decision = self.safety.decide(request, state, score)
        applied = None
        if decision.shift:
            applied = vehicle.request_shift(decision.target_gear, decision.bypass_cooldown)
        decision = self.safety.register(decision, applied)
        return HybridOutput(state.time_s, features, demand, score, request, decision, self.active_mode,
                            detail if self.keep_fuzzy_detail else None, self.style, style_bias)
