"""Typed, validated loading of every project configuration file.

Design rules
------------
* Simulation/controller configs (vehicle, fuzzy, hybrid) are strict: a missing
  file, missing key, unknown key or invalid value raises ``ConfigError`` so that
  typos are caught immediately instead of silently changing behaviour.
* The user-facing app settings file is forgiving: if it is missing or corrupt the
  application falls back to defaults instead of refusing to start.
* All loaded objects are frozen dataclasses (except ``UserSettings``, which the
  settings screen edits and then saves).
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional

from src.utils import paths
from src.utils.log import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# Fixed project constants (FIXED by the specification, not tunable)
# --------------------------------------------------------------------------- #
NUM_GEARS = 5
ROADS = ("city", "highway", "mountain")
DRIVING_MODES = ("eco", "normal", "sport")
AUTO_MODE = "auto"                        # the app: the neural network picks Eco / Normal / Sport itself
SESSION_MODES = DRIVING_MODES + (AUTO_MODE,)
SPEED_UNITS = ("kmh", "mph")
FEATURE_NAMES = (
    "throttle_percent",
    "throttle_rate_pct_per_s",
    "vehicle_speed_kmh",
    "vehicle_accel_m_s2",
    "brake_percent",
    "road_gradient_deg",
)
FUZZY_INPUT_NAMES = (
    "driver_demand",
    "engine_rpm",
    "engine_load",
    "road_gradient",
    "brake_pressure",
)
FUZZY_OUTPUT_TERMS = ("downshift", "maintain", "upshift")
ESTIMATOR_TYPES = ("heuristic", "neural_network")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or invalid."""


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _positive(value: Any, name: str) -> None:
    _check(_is_number(value) and value > 0, f"{name} must be a positive number, got {value!r}")


def _non_negative(value: Any, name: str) -> None:
    _check(_is_number(value) and value >= 0, f"{name} must be a non-negative number, got {value!r}")


def _read_json(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    _check(isinstance(data, dict), f"{path} must contain a JSON object at the top level")
    return data


def _build(cls, data: Any, section: str, tuple_fields: tuple = ()):
    """Instantiate dataclass ``cls`` from ``data``, rejecting missing/unknown keys."""
    _check(isinstance(data, Mapping), f"[{section}] must be a JSON object")
    names = {f.name for f in fields(cls)}
    missing = sorted(names - set(data))
    unknown = sorted(set(data) - names)
    _check(not missing, f"[{section}] missing keys: {missing}")
    _check(not unknown, f"[{section}] unknown keys: {unknown}")
    kwargs = {}
    for key, value in data.items():
        if key in tuple_fields:
            _check(isinstance(value, (list, tuple)), f"[{section}].{key} must be a list")
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


# --------------------------------------------------------------------------- #
# Vehicle configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VehicleParams:
    mass_kg: float
    wheel_radius_m: float
    drag_coefficient: float
    frontal_area_m2: float
    rolling_resistance_coeff: float
    drivetrain_efficiency: float

    def __post_init__(self) -> None:
        for name in ("mass_kg", "wheel_radius_m", "drag_coefficient",
                     "frontal_area_m2", "rolling_resistance_coeff"):
            _positive(getattr(self, name), name)
        _check(
            _is_number(self.drivetrain_efficiency) and 0 < self.drivetrain_efficiency <= 1,
            f"drivetrain_efficiency must be in (0, 1], got {self.drivetrain_efficiency!r}",
        )


@dataclass(frozen=True)
class EnvironmentParams:
    air_density_kg_m3: float
    gravity_m_s2: float

    def __post_init__(self) -> None:
        _positive(self.air_density_kg_m3, "air_density_kg_m3")
        _positive(self.gravity_m_s2, "gravity_m_s2")


@dataclass(frozen=True)
class TransmissionParams:
    final_drive_ratio: float
    gear_ratios: tuple
    min_time_between_shifts_s: float
    shift_duration_s: float
    min_post_shift_rpm: float
    coast_downshift_max_rpm: float
    standstill_speed_kmh: float
    converter_stall_rpm: float
    converter_lockup_speed_kmh: float
    shift_torque_factor: float

    def __post_init__(self) -> None:
        _positive(self.final_drive_ratio, "final_drive_ratio")
        _check(
            len(self.gear_ratios) == NUM_GEARS,
            f"gear_ratios must list exactly {NUM_GEARS} forward gears, got {len(self.gear_ratios)}",
        )
        for i, r in enumerate(self.gear_ratios, start=1):
            _positive(r, f"gear_ratios[gear {i}]")
        _check(
            all(a > b for a, b in zip(self.gear_ratios, self.gear_ratios[1:])),
            "gear_ratios must be strictly decreasing (1st gear has the largest ratio)",
        )
        _non_negative(self.min_time_between_shifts_s, "min_time_between_shifts_s")
        _non_negative(self.shift_duration_s, "shift_duration_s")
        _positive(self.min_post_shift_rpm, "min_post_shift_rpm")
        _positive(self.coast_downshift_max_rpm, "coast_downshift_max_rpm")
        _non_negative(self.standstill_speed_kmh, "standstill_speed_kmh")
        _positive(self.converter_stall_rpm, "converter_stall_rpm")
        _positive(self.converter_lockup_speed_kmh, "converter_lockup_speed_kmh")
        _check(
            _is_number(self.shift_torque_factor) and 0 <= self.shift_torque_factor <= 1,
            "shift_torque_factor must be within 0..1 (0 = full torque cut during a shift)",
        )


@dataclass(frozen=True)
class EngineParams:
    idle_rpm: float
    max_safe_rpm: float
    start_duration_s: float
    torque_curve_rpm: tuple
    torque_curve_nm: tuple

    def __post_init__(self) -> None:
        _positive(self.idle_rpm, "idle_rpm")
        _check(
            _is_number(self.max_safe_rpm) and self.max_safe_rpm > self.idle_rpm,
            "max_safe_rpm must be greater than idle_rpm",
        )
        _non_negative(self.start_duration_s, "start_duration_s")
        _check(len(self.torque_curve_rpm) == len(self.torque_curve_nm),
               "torque_curve_rpm and torque_curve_nm must have the same length")
        _check(len(self.torque_curve_rpm) >= 2, "torque curve needs at least 2 points")
        _check(all(_is_number(v) for v in self.torque_curve_rpm), "torque_curve_rpm must be numeric")
        _check(all(_is_number(v) and v >= 0 for v in self.torque_curve_nm),
               "torque_curve_nm must be non-negative numbers")
        _check(
            all(a < b for a, b in zip(self.torque_curve_rpm, self.torque_curve_rpm[1:])),
            "torque_curve_rpm must be strictly increasing",
        )
        _check(
            self.torque_curve_rpm[0] <= self.idle_rpm and self.torque_curve_rpm[-1] >= self.max_safe_rpm,
            "torque curve must cover the range idle_rpm .. max_safe_rpm",
        )
        _check(max(self.torque_curve_nm) > 0, "torque curve must have a positive peak")


@dataclass(frozen=True)
class BrakeParams:
    max_brake_force_n: float
    torque_cut_brake_percent: float

    def __post_init__(self) -> None:
        _positive(self.max_brake_force_n, "max_brake_force_n")
        _check(
            _is_number(self.torque_cut_brake_percent) and 0 <= self.torque_cut_brake_percent <= 100,
            "torque_cut_brake_percent must be within 0..100",
        )


@dataclass(frozen=True)
class ControlsParams:
    pedal_return_rate_percent_per_s: float
    # Accelerator response curve: engine throttle = pedal ** exponent (pedal as 0..1).
    # 1.0 = linear; < 1.0 = more sensitive (e.g. 0.6 -> 25 % pedal gives ~44 % throttle).
    throttle_response_exponent: float

    def __post_init__(self) -> None:
        _positive(self.pedal_return_rate_percent_per_s, "pedal_return_rate_percent_per_s")
        _check(
            _is_number(self.throttle_response_exponent) and 0.2 <= self.throttle_response_exponent <= 3.0,
            "throttle_response_exponent must be within 0.2..3.0 (1.0 = linear pedal)",
        )


@dataclass(frozen=True)
class FuelParams:
    idle_fuel_flow_lph: float
    friction_fuel_lph_per_krpm: float
    fuel_per_kwh_l: float
    tank_capacity_l: float
    initial_fuel_l: float

    def __post_init__(self) -> None:
        _non_negative(self.idle_fuel_flow_lph, "idle_fuel_flow_lph")
        _non_negative(self.friction_fuel_lph_per_krpm, "friction_fuel_lph_per_krpm")
        _positive(self.fuel_per_kwh_l, "fuel_per_kwh_l")
        _positive(self.tank_capacity_l, "tank_capacity_l")
        _check(
            _is_number(self.initial_fuel_l) and 0 < self.initial_fuel_l <= self.tank_capacity_l,
            "initial_fuel_l must be in (0, tank_capacity_l]",
        )


@dataclass(frozen=True)
class SimulationParams:
    physics_hz: int
    telemetry_rate_hz: int
    min_distance_for_consumption_km: float

    def __post_init__(self) -> None:
        for name in ("physics_hz", "telemetry_rate_hz"):
            value = getattr(self, name)
            _check(isinstance(value, int) and not isinstance(value, bool) and value > 0,
                   f"{name} must be a positive integer, got {value!r}")
        _check(self.physics_hz % self.telemetry_rate_hz == 0,
               "physics_hz must be an integer multiple of telemetry_rate_hz")
        _positive(self.min_distance_for_consumption_km, "min_distance_for_consumption_km")

    @property
    def timestep_s(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def telemetry_every_n_steps(self) -> int:
        return self.physics_hz // self.telemetry_rate_hz


@dataclass(frozen=True)
class VehicleConfig:
    vehicle: VehicleParams
    environment: EnvironmentParams
    transmission: TransmissionParams
    engine: EngineParams
    brakes: BrakeParams
    controls: ControlsParams
    fuel: FuelParams
    simulation: SimulationParams

    def __post_init__(self) -> None:
        # Cross-section consistency checks
        _check(
            self.engine.idle_rpm <= self.transmission.converter_stall_rpm <= self.engine.max_safe_rpm,
            "converter_stall_rpm must lie between idle_rpm and max_safe_rpm",
        )
        _check(
            self.transmission.min_post_shift_rpm < self.engine.max_safe_rpm,
            "min_post_shift_rpm must be below max_safe_rpm",
        )
        _check(
            self.engine.idle_rpm < self.transmission.coast_downshift_max_rpm <= self.engine.max_safe_rpm,
            "coast_downshift_max_rpm must lie between idle_rpm and max_safe_rpm",
        )


def parse_vehicle_config(raw: Mapping[str, Any]) -> VehicleConfig:
    """Build a ``VehicleConfig`` from an already-parsed JSON mapping."""
    sections = {f.name for f in fields(VehicleConfig)}
    _check(set(raw) == sections,
           f"vehicle config sections must be exactly {sorted(sections)}, got {sorted(raw)}")
    return VehicleConfig(
        vehicle=_build(VehicleParams, raw["vehicle"], "vehicle"),
        environment=_build(EnvironmentParams, raw["environment"], "environment"),
        transmission=_build(TransmissionParams, raw["transmission"], "transmission",
                            tuple_fields=("gear_ratios",)),
        engine=_build(EngineParams, raw["engine"], "engine",
                      tuple_fields=("torque_curve_rpm", "torque_curve_nm")),
        brakes=_build(BrakeParams, raw["brakes"], "brakes"),
        controls=_build(ControlsParams, raw["controls"], "controls"),
        fuel=_build(FuelParams, raw["fuel"], "fuel"),
        simulation=_build(SimulationParams, raw["simulation"], "simulation"),
    )


def load_vehicle_config(path: Optional[os.PathLike] = None) -> VehicleConfig:
    return parse_vehicle_config(_read_json(Path(path) if path else paths.VEHICLE_CONFIG_PATH))


# --------------------------------------------------------------------------- #
# Fuzzy controller configuration
# --------------------------------------------------------------------------- #
_MF_ARITY = {"triangle": 3, "trapezoid": 4}


@dataclass(frozen=True)
class MembershipSpec:
    type: str
    params: tuple

    def __post_init__(self) -> None:
        _check(self.type in _MF_ARITY,
               f"membership type must be one of {sorted(_MF_ARITY)}, got {self.type!r}")
        _check(len(self.params) == _MF_ARITY[self.type],
               f"{self.type} needs {_MF_ARITY[self.type]} parameters, got {len(self.params)}")
        _check(all(_is_number(p) for p in self.params), "membership parameters must be numeric")
        _check(all(a <= b for a, b in zip(self.params, self.params[1:])),
               f"membership parameters must be non-decreasing, got {self.params}")
        _check(self.params[0] < self.params[-1], "membership function has zero width")


@dataclass(frozen=True)
class FuzzyVariableSpec:
    name: str
    lower: float
    upper: float
    terms: dict

    def __post_init__(self) -> None:
        _check(_is_number(self.lower) and _is_number(self.upper) and self.lower < self.upper,
               f"{self.name}: range must be [lower, upper] with lower < upper")
        _check(len(self.terms) > 0, f"{self.name}: at least one term is required")
        for term, spec in self.terms.items():
            _check(spec.params[0] >= self.lower and spec.params[-1] <= self.upper,
                   f"{self.name}.{term}: parameters {spec.params} fall outside range "
                   f"[{self.lower}, {self.upper}]")


@dataclass(frozen=True)
class FuzzyConfig:
    inputs: dict
    output: FuzzyVariableSpec
    upshift_above: float
    downshift_below: float
    mode_shift_bias: dict
    defuzzification_samples: int

    def __post_init__(self) -> None:
        _check(tuple(self.inputs) == FUZZY_INPUT_NAMES,
               f"fuzzy inputs must be exactly {FUZZY_INPUT_NAMES} in this order")
        _check(set(self.output.terms) == set(FUZZY_OUTPUT_TERMS),
               f"fuzzy output terms must be exactly {FUZZY_OUTPUT_TERMS}")
        _check(_is_number(self.upshift_above) and _is_number(self.downshift_below)
               and self.downshift_below < self.upshift_above,
               "downshift_below must be less than upshift_above")
        _check(set(self.mode_shift_bias) == set(DRIVING_MODES),
               f"driving_modes must be exactly {DRIVING_MODES}")
        for mode, bias in self.mode_shift_bias.items():
            _check(_is_number(bias) and -50 <= bias <= 50,
                   f"shift_score_bias for {mode!r} must be within -50..50")
        _check(isinstance(self.defuzzification_samples, int) and self.defuzzification_samples >= 101,
               "defuzzification samples must be an integer >= 101")


def _parse_variable(name: str, data: Any) -> FuzzyVariableSpec:
    _check(isinstance(data, Mapping) and set(data) == {"range", "terms"},
           f"[{name}] must have exactly the keys 'range' and 'terms'")
    rng = data["range"]
    _check(isinstance(rng, (list, tuple)) and len(rng) == 2 and all(_is_number(v) for v in rng),
           f"[{name}].range must be [lower, upper]")
    _check(isinstance(data["terms"], Mapping), f"[{name}].terms must be an object")
    terms = {
        term: _build(MembershipSpec, spec, f"{name}.{term}", tuple_fields=("params",))
        for term, spec in data["terms"].items()
    }
    return FuzzyVariableSpec(name=name, lower=float(rng[0]), upper=float(rng[1]), terms=terms)


def parse_fuzzy_config(raw: Mapping[str, Any]) -> FuzzyConfig:
    expected = {"inputs", "output", "thresholds", "driving_modes", "defuzzification"}
    _check(set(raw) == expected, f"fuzzy config sections must be exactly {sorted(expected)}")
    _check(isinstance(raw["inputs"], Mapping), "[inputs] must be an object")
    inputs = {name: _parse_variable(name, spec) for name, spec in raw["inputs"].items()}
    output = _parse_variable("shift_score", raw["output"])
    thresholds = raw["thresholds"]
    _check(isinstance(thresholds, Mapping) and set(thresholds) == {"upshift_above", "downshift_below"},
           "[thresholds] must have exactly 'upshift_above' and 'downshift_below'")
    modes = raw["driving_modes"]
    _check(isinstance(modes, Mapping), "[driving_modes] must be an object")
    bias = {}
    for mode, spec in modes.items():
        _check(isinstance(spec, Mapping) and set(spec) == {"shift_score_bias"},
               f"[driving_modes.{mode}] must have exactly 'shift_score_bias'")
        bias[mode] = spec["shift_score_bias"]
    defuzz = raw["defuzzification"]
    _check(isinstance(defuzz, Mapping) and set(defuzz) == {"samples"},
           "[defuzzification] must have exactly 'samples'")
    return FuzzyConfig(
        inputs=inputs,
        output=output,
        upshift_above=thresholds["upshift_above"],
        downshift_below=thresholds["downshift_below"],
        mode_shift_bias=bias,
        defuzzification_samples=defuzz["samples"],
    )


def load_fuzzy_config(path: Optional[os.PathLike] = None) -> FuzzyConfig:
    return parse_fuzzy_config(_read_json(Path(path) if path else paths.FUZZY_CONFIG_PATH))


# --------------------------------------------------------------------------- #
# Hybrid controller configuration (demand estimator + NN feature definition)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    lower: float
    upper: float

    def __post_init__(self) -> None:
        _check(isinstance(self.unit, str), f"{self.name}: unit must be a string")
        _check(_is_number(self.lower) and _is_number(self.upper) and self.lower < self.upper,
               f"{self.name}: clip range must be [lower, upper] with lower < upper")


@dataclass(frozen=True)
class StyleParams:
    """How the NN's driving-style output (0 calm .. 1 aggressive) shapes the shift score."""

    score_bias_gain: float        # style 0 -> +gain (upshift earlier), style 1 -> -gain (hold gears)
    ema_time_constant_s: float    # smoothing of the per-step style output
    auto_mode_thresholds: tuple = (0.35, 0.65)   # auto mode: style < lo -> Eco, < hi -> Normal, else Sport
    auto_mode_hysteresis: float = 0.03           # style must cross a threshold by this much to switch
    full_effect: tuple = (0.0, 1.0)              # Adaptive: style <= lo is fully Eco, >= hi is fully Sport

    def __post_init__(self) -> None:
        _check(_is_number(self.score_bias_gain) and 0 <= self.score_bias_gain <= 50,
               "style.score_bias_gain must be within 0..50")
        _positive(self.ema_time_constant_s, "style.ema_time_constant_s")
        th = self.auto_mode_thresholds
        _check(isinstance(th, tuple) and len(th) == 2 and all(_is_number(t) for t in th)
               and 0 < th[0] < 0.5 < th[1] < 1, "style.auto_mode_thresholds must be [lo, hi] with 0 < lo < 0.5 < hi < 1")
        _check(_is_number(self.auto_mode_hysteresis) and 0 <= self.auto_mode_hysteresis < 0.1,
               "style.auto_mode_hysteresis must be within 0..0.1")
        fe = self.full_effect
        _check(isinstance(fe, tuple) and len(fe) == 2 and all(_is_number(t) for t in fe)
               and 0 <= fe[0] < 0.5 < fe[1] <= 1, "style.full_effect must be [lo, hi] with 0 <= lo < 0.5 < hi <= 1")


@dataclass(frozen=True)
class ModeCharacter:
    """How the whole car responds in a driving mode, relative to ``vehicle.json`` (Normal = all 1.0)."""

    throttle_exponent_factor: float   # pedal map: > 1 softer pedal, < 1 sharper pedal
    rpm_scale: float                  # RPM seen by the fuzzy rules / real RPM: > 1 shifts up earlier, < 1 later
    shift_duration_factor: float      # > 1 slower, smoother gear changes; < 1 quicker ones

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            _check(_is_number(v) and 0.25 <= v <= 3.0, f"mode_character.{f.name} must be within 0.25..3.0, got {v!r}")

    def blend(self, other: "ModeCharacter", t: float) -> "ModeCharacter":
        """Linear interpolation: t = 0 -> self, t = 1 -> other."""
        return ModeCharacter(*(getattr(self, f.name) + (getattr(other, f.name) - getattr(self, f.name)) * t
                               for f in fields(self)))


NEUTRAL_CHARACTER = ModeCharacter(1.0, 1.0, 1.0)


@dataclass(frozen=True)
class HybridConfig:
    estimator_type: str
    model_path: str
    features: tuple
    heuristic_rate_gain: float
    reversal_lockout_s: float
    history_size: int
    style: StyleParams = StyleParams(12.0, 8.0)
    mode_character: Mapping[str, ModeCharacter] = field(
        default_factory=lambda: {m: NEUTRAL_CHARACTER for m in DRIVING_MODES})

    def __post_init__(self) -> None:
        _check(_is_number(self.heuristic_rate_gain) and 0 <= self.heuristic_rate_gain <= 1,
               "estimator.heuristic_rate_gain must be within 0..1")
        _non_negative(self.reversal_lockout_s, "safety.reversal_lockout_s")
        _check(isinstance(self.history_size, int) and not isinstance(self.history_size, bool)
               and self.history_size >= 1, "safety.history_size must be an integer >= 1")
        _check(self.estimator_type in ESTIMATOR_TYPES,
               f"estimator.type must be one of {ESTIMATOR_TYPES}, got {self.estimator_type!r}")
        _check(isinstance(self.model_path, str) and self.model_path != "",
               "estimator.model_path must be a non-empty string")
        _check(tuple(f.name for f in self.features) == FEATURE_NAMES,
               f"features must be exactly {FEATURE_NAMES} in this order "
               "(order is fixed across data generation, training and runtime)")

    @property
    def feature_names(self) -> tuple:
        return tuple(f.name for f in self.features)

    @property
    def feature_bounds(self) -> tuple:
        return tuple((f.lower, f.upper) for f in self.features)


def parse_hybrid_config(raw: Mapping[str, Any]) -> HybridConfig:
    _check(set(raw) == {"estimator", "features", "safety", "style", "mode_character"},
           "hybrid config needs exactly 'estimator', 'features', 'safety', 'style' and 'mode_character'")
    est = raw["estimator"]
    _check(isinstance(est, Mapping) and set(est) == {"type", "model_path", "heuristic_rate_gain"},
           "[estimator] must have exactly 'type', 'model_path' and 'heuristic_rate_gain'")
    safety = raw["safety"]
    _check(isinstance(safety, Mapping) and set(safety) == {"reversal_lockout_s", "history_size"},
           "[safety] must have exactly 'reversal_lockout_s' and 'history_size'")
    _check(isinstance(raw["features"], (list, tuple)), "[features] must be a list")
    features = []
    for item in raw["features"]:
        _check(isinstance(item, Mapping) and set(item) == {"name", "unit", "clip"},
               "each feature needs exactly 'name', 'unit' and 'clip'")
        clip = item["clip"]
        _check(isinstance(clip, (list, tuple)) and len(clip) == 2, f"{item['name']}: clip must be [lower, upper]")
        features.append(FeatureSpec(item["name"], item["unit"], clip[0], clip[1]))
    style = _build(StyleParams, raw["style"], "style", tuple_fields=("auto_mode_thresholds", "full_effect"))
    chars = raw["mode_character"]
    _check(isinstance(chars, Mapping) and set(chars) == set(DRIVING_MODES),
           f"mode_character must be exactly {DRIVING_MODES}")
    characters = {m: _build(ModeCharacter, chars[m], f"mode_character.{m}") for m in DRIVING_MODES}
    return HybridConfig(est["type"], est["model_path"], tuple(features), est["heuristic_rate_gain"],
                        safety["reversal_lockout_s"], safety["history_size"], style, characters)


def load_hybrid_config(path: Optional[os.PathLike] = None) -> HybridConfig:
    return parse_hybrid_config(_read_json(Path(path) if path else paths.HYBRID_CONFIG_PATH))


# --------------------------------------------------------------------------- #
# Neural network configuration (architecture, dataset, training, per-profile learning)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NNArchitecture:
    layer_sizes: tuple
    hidden_activation: str
    output_activation: str

    def __post_init__(self) -> None:
        s = self.layer_sizes
        _check(len(s) >= 2 and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in s),
               "architecture.layer_sizes must be a list of positive integers")
        _check(s[0] == len(FEATURE_NAMES), f"architecture.layer_sizes must start with {len(FEATURE_NAMES)} inputs")
        _check(s[-1] == 2, "architecture.layer_sizes must end with 2 outputs (demand, style)")
        _check(self.hidden_activation in ("relu", "sigmoid"), "architecture.hidden_activation must be relu|sigmoid")
        _check(self.output_activation == "sigmoid", "architecture.output_activation must be sigmoid")


@dataclass(frozen=True)
class NNDataset:
    episodes_per_class: int
    episode_duration_s: float
    record_every_n_steps: int
    split: tuple
    seed: int

    def __post_init__(self) -> None:
        _check(isinstance(self.episodes_per_class, int) and self.episodes_per_class >= 3,
               "dataset.episodes_per_class must be an integer >= 3")
        _positive(self.episode_duration_s, "dataset.episode_duration_s")
        _check(isinstance(self.record_every_n_steps, int) and self.record_every_n_steps >= 1,
               "dataset.record_every_n_steps must be an integer >= 1")
        _check(len(self.split) == 3 and all(_is_number(x) and x > 0 for x in self.split)
               and abs(sum(self.split) - 1.0) < 1e-6, "dataset.split must be three positive fractions summing to 1")
        _check(isinstance(self.seed, int), "dataset.seed must be an integer")


@dataclass(frozen=True)
class NNTraining:
    epochs: int
    batch_size: int
    learning_rate: float
    momentum: float
    patience: int
    seed: int
    output_weights: tuple

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size"):
            v = getattr(self, name)
            _check(isinstance(v, int) and v >= 1, f"training.{name} must be an integer >= 1")
        _positive(self.learning_rate, "training.learning_rate")
        _check(_is_number(self.momentum) and 0 <= self.momentum < 1, "training.momentum must be in [0, 1)")
        _check(isinstance(self.patience, int) and self.patience >= 0, "training.patience must be an integer >= 0")
        _check(len(self.output_weights) == 2 and all(_is_number(w) and w >= 0 for w in self.output_weights)
               and sum(self.output_weights) > 0, "training.output_weights must be two non-negative numbers")


@dataclass(frozen=True)
class NNPersonalization:
    enabled: bool
    epochs: int
    batch_size: int
    learning_rate: float
    momentum: float
    anchor_lambda: float
    demand_horizon_s: float
    style_window_s: float
    sample_every_n_steps: int
    min_active_s: float
    replay_max_sessions: int
    replay_max_samples: int

    def __post_init__(self) -> None:
        _check(isinstance(self.enabled, bool), "personalization.enabled must be true/false")
        for name in ("epochs", "batch_size", "sample_every_n_steps", "replay_max_sessions", "replay_max_samples"):
            v = getattr(self, name)
            _check(isinstance(v, int) and not isinstance(v, bool) and v >= 1,
                   f"personalization.{name} must be an integer >= 1")
        _positive(self.learning_rate, "personalization.learning_rate")
        _check(_is_number(self.momentum) and 0 <= self.momentum < 1, "personalization.momentum must be in [0, 1)")
        _non_negative(self.anchor_lambda, "personalization.anchor_lambda")
        _positive(self.demand_horizon_s, "personalization.demand_horizon_s")
        _positive(self.style_window_s, "personalization.style_window_s")
        _non_negative(self.min_active_s, "personalization.min_active_s")


@dataclass(frozen=True)
class NNConfig:
    architecture: NNArchitecture
    dataset: NNDataset
    training: NNTraining
    personalization: NNPersonalization


def parse_nn_config(raw: Mapping[str, Any]) -> NNConfig:
    _check(set(raw) == {"architecture", "dataset", "training", "personalization"},
           "neural network config needs exactly 'architecture', 'dataset', 'training' and 'personalization'")
    return NNConfig(
        _build(NNArchitecture, raw["architecture"], "architecture", ("layer_sizes",)),
        _build(NNDataset, raw["dataset"], "dataset", ("split",)),
        _build(NNTraining, raw["training"], "training", ("output_weights",)),
        _build(NNPersonalization, raw["personalization"], "personalization"),
    )


def load_nn_config(path: Optional[os.PathLike] = None) -> NNConfig:
    return parse_nn_config(_read_json(Path(path) if path else paths.NN_CONFIG_PATH))


# --------------------------------------------------------------------------- #
# Application settings (forgiving: falls back to defaults)
# --------------------------------------------------------------------------- #
@dataclass
class UserSettings:
    """User-editable settings persisted by the settings screen."""

    audio_volume: float = 0.7
    audio_muted: bool = False
    fullscreen: bool = False
    speed_unit: str = "kmh"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _check(_is_number(self.audio_volume) and 0.0 <= self.audio_volume <= 1.0,
               f"audio_volume must be within 0..1, got {self.audio_volume!r}")
        _check(isinstance(self.audio_muted, bool), "audio_muted must be true/false")
        _check(isinstance(self.fullscreen, bool), "fullscreen must be true/false")
        _check(self.speed_unit in SPEED_UNITS, f"speed_unit must be one of {SPEED_UNITS}")


@dataclass(frozen=True)
class AppDefaults:
    """Static application defaults (window size, session limits, default selections)."""

    window_width: int = 1280
    window_height: int = 720
    target_fps: int = 60
    session_default_minutes: int = 5
    session_min_minutes: int = 1
    session_max_minutes: int = 30
    default_road: str = "city"
    default_mode: str = AUTO_MODE

    def __post_init__(self) -> None:
        for name in ("window_width", "window_height", "target_fps",
                     "session_default_minutes", "session_min_minutes", "session_max_minutes"):
            value = getattr(self, name)
            _check(isinstance(value, int) and not isinstance(value, bool) and value > 0,
                   f"{name} must be a positive integer, got {value!r}")
        _check(self.session_min_minutes <= self.session_default_minutes <= self.session_max_minutes,
               "session minutes must satisfy min <= default <= max")
        _check(self.default_road in ROADS, f"default_road must be one of {ROADS}")
        _check(self.default_mode in SESSION_MODES, f"default_mode must be one of {SESSION_MODES}")


@dataclass
class AppConfig:
    user: UserSettings = field(default_factory=UserSettings)
    app: AppDefaults = field(default_factory=AppDefaults)


def _section_or_default(raw: Mapping[str, Any], section: str, cls):
    """Merge a file section over the class defaults; fall back to defaults if invalid."""
    try:
        merged = {**asdict(cls()), **raw.get(section, {})}
        return _build(cls, merged, section)
    except (ConfigError, TypeError, AttributeError) as exc:
        log.warning("Ignoring invalid [%s] settings (%s); using defaults.", section, exc)
        return cls()


def load_app_config(path: Optional[os.PathLike] = None) -> AppConfig:
    path = Path(path) if path else paths.APP_SETTINGS_PATH
    try:
        raw = _read_json(path)
    except ConfigError as exc:
        log.warning("%s; using default settings.", exc)
        return AppConfig()
    return AppConfig(
        user=_section_or_default(raw, "user", UserSettings),
        app=_section_or_default(raw, "app", AppDefaults),
    )


def save_app_config(cfg: AppConfig, path: Optional[os.PathLike] = None) -> None:
    """Atomically write settings (temp file + rename) so a crash cannot corrupt them."""
    cfg.user.validate()
    path = Path(path) if path else paths.APP_SETTINGS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"user": asdict(cfg.user), "app": asdict(cfg.app)}
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
