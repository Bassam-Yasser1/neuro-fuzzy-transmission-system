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

Mode character (``hybrid.json -> mode_character``): the score bias alone moves the shift points by only
a few km/h, so every mode also changes how the whole car responds: the pedal map, the RPM the fuzzy
rules see (``rpm_scale``: Eco reaches "rpm is high" earlier, Sport later) and the shift duration.
At full pedal or on a steep climb Eco drops its early shifting (see ``rule_rpm_scale``), so it still kicks
down.  Fixed modes use their own preset only; Adaptive interpolates between the three presets with the same
style position as the bias, so each driver's car really feels different.  While braking the rules see the
real RPM, which keeps the gradual 5-4-3-2-1 downshift the same in every mode.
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
from src.utils.config import AUTO_MODE, SESSION_MODES, HybridConfig, ModeCharacter, StyleParams, VehicleConfig, load_hybrid_config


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


def style_position(style: Optional[float], params: StyleParams) -> float:
    """Adaptive: where a style puts the car between Eco (-1), Normal (0) and Sport (+1)."""
    if style is None:
        return 0.0
    lo, hi = params.full_effect
    d = style - 0.5
    return max(-1.0, d / (0.5 - lo)) if d < 0 else min(1.0, d / (hi - 0.5))


def car_character(mode: str, style: Optional[float], config: HybridConfig) -> ModeCharacter:
    """Pedal map, shift RPM and shift speed of a session mode (fixed mode: its preset, never the style)."""
    presets = config.mode_character
    if mode != AUTO_MODE:
        return presets[mode]
    p = style_position(style, config.style)
    return presets["normal"].blend(presets["eco" if p < 0 else "sport"], abs(p))


def _ramp(x: float, lo: float, hi: float) -> float:
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def rule_rpm_scale(scale: float, demand_pct: float, gradient_deg: float, braking: bool) -> float:
    """RPM scale actually used by the rules now.

    Braking: 1 (real RPM), so the gradual downshift is the same in every mode.  An early-shifting
    scale (> 1, Eco) fades out when the driver asks for full power or climbs a steep hill: otherwise
    Eco would neither kick down at full pedal nor hold its gear uphill.
    """
    if braking:
        return 1.0
    if scale > 1.0:
        relief = max(_ramp(demand_pct, 60.0, 90.0), _ramp(gradient_deg, 2.0, 5.0))
        return 1.0 + (scale - 1.0) * (1.0 - relief)
    return scale


def shift_up_rpm(mode: str, style: Optional[float], config: HybridConfig, fuzzy: FuzzyController) -> float:
    """Engine RPM at which a session mode asks for an upshift (half pedal, level road; display only)."""
    biases = fuzzy.config.mode_shift_bias
    if mode == AUTO_MODE:
        p = style_position(style, config.style)
        bias = biases["normal"] + (biases["eco" if p < 0 else "sport"] - biases["normal"]) * abs(p)
    else:
        bias = biases[mode]
    for rpm in range(1000, 6001, 25):
        score = fuzzy.evaluate(50.0, rpm, 50.0, 0.0, 0.0, driving_mode="normal", extra_bias=bias - biases["normal"])
        if score > fuzzy.config.upshift_above:
            return rpm / car_character(mode, style, config).rpm_scale
    return 6000.0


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
    def __init__(self, vehicle_config: VehicleConfig,
                 hybrid_config: Optional[HybridConfig] = None,
                 fuzzy: Optional[FuzzyController] = None,
                 estimator: Optional[DemandEstimator] = None,
                 mode: str = "normal",
                 keep_fuzzy_detail: bool = False,
                 use_style: bool = True) -> None:
        self.hybrid_config = hybrid_config or load_hybrid_config()
        if mode not in SESSION_MODES:
            raise ValueError(f"unknown driving mode {mode!r}; expected one of {SESSION_MODES}")
        self.fuzzy = fuzzy or FuzzyController(mode="normal")
        self.estimator = estimator or create_estimator(self.hybrid_config)
        self.extractor = FeatureExtractor(self.hybrid_config)
        self.safety = ShiftSafetyLayer(vehicle_config, self.hybrid_config)
        self.keep_fuzzy_detail = keep_fuzzy_detail
        self._shift_points: dict = {}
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
    def _style_position(self) -> float:
        return style_position(self.style, self.style_params)

    @property
    def character(self) -> ModeCharacter:
        """Pedal map, shift RPM and shift speed in effect now."""
        return car_character(self.mode, self.style, self.hybrid_config)

    @property
    def shift_point_rpm(self) -> float:
        """Upshift RPM of the current calibration (half pedal, level road), for the dashboard."""
        key = None if self.style is None else round(self.style, 1)      # at most 11 values to compute
        if (self.mode, key) not in self._shift_points:
            self._shift_points[(self.mode, key)] = shift_up_rpm(self.mode, key, self.hybrid_config, self.fuzzy)
        return self._shift_points[(self.mode, key)]

    @property
    def style_bias(self) -> float:
        """Style bias actually applied (after clipping mode + style to the calibrated mode range)."""
        if self.style is None:
            return 0.0
        biases = self.fuzzy.config.mode_shift_bias
        if self.auto:                           # Eco (style 0) .. Normal (0.5) .. Sport (1), on top of Normal
            p = self._style_position
            return (biases["eco" if p < 0 else "sport"] - biases["normal"]) * abs(p)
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

#       extracting the features
        features = self.extractor.extract(state, throttle_pct, brake_pct, vehicle.dt)

#       NN Activation
        if self._has_style:
            demand, raw_style = self.estimator.predict_full(features)
            self._update_style(raw_style, state, throttle_pct, brake_pct, vehicle.dt)
            self.active_mode = self._pick_mode(self.active_mode)
        else:
            demand = float(self.estimator.predict(features))

#       Driving Character
        style_bias = self.style_bias
        character = self.character

        vehicle.set_character(character.throttle_exponent_factor, character.shift_duration_factor)
        braking = brake_pct > vehicle.cfg.brakes.torque_cut_brake_percent

#       setting the rpm rules according to the mode
        rule_rpm = state.engine_rpm * rule_rpm_scale(character.rpm_scale, demand, state.road_gradient_deg, braking)

        if state.ignition is IgnitionState.RUNNING: # the engine is running
#           running the fuzzy controller
            detail = self.fuzzy.evaluate_detailed( # 6 inputs of the fuzzy controller
                driver_demand=demand,
                engine_rpm=rule_rpm,
                engine_load=state.engine_load_pct,
                road_gradient=state.road_gradient_deg,
                brake_pressure=brake_pct,
                extra_bias=style_bias)
            score, request = detail.score, detail.action
        else: # engine is off                                   
            detail, score, request = None, 0.0, ShiftRequest.MAINTAIN

#       make the decision
        decision = self.safety.decide(request, state, score) # safety layer
        applied = None
        if decision.shift:
            applied = vehicle.request_shift(decision.target_gear, decision.bypass_cooldown)
        decision = self.safety.register(decision, applied)
        return HybridOutput(state.time_s, features, demand, score, request, decision, self.active_mode,
                            detail if self.keep_fuzzy_detail else None, self.style, style_bias)
