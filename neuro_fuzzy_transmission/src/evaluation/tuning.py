"""Helpers to inspect and tune the Eco / Normal / Sport calibration (step A.5).

Only the per-mode ``shift_score_bias`` is varied here (membership functions stay as specified).
``probe_modes`` accelerates the car at a constant throttle with a given bias set and reports the
speed / RPM / time of every upshift per mode, so the effect of a bias can be read directly.
"""
from __future__ import annotations

import copy
import json
from typing import Dict, List, Optional

from src.evaluation.metrics import compute_metrics
from src.evaluation.session import run_session
from src.evaluation.telemetry import SessionRecorder
from src.fuzzy.inference import FuzzyController
from src.hybrid.controller import HybridController
from src.simulation import ConstantGradientRoad, Vehicle
from src.utils import paths
from src.utils.config import VehicleConfig, load_vehicle_config, parse_fuzzy_config

MODES = ("eco", "normal", "sport")


def fuzzy_with_bias(bias: Dict[str, float]) -> FuzzyController:
    """A FuzzyController identical to the configured one except for the mode biases."""
    with open(paths.FUZZY_CONFIG_PATH, encoding="utf-8") as fh:
        raw = json.load(fh)
    raw = copy.deepcopy(raw)
    for mode, value in bias.items():
        raw["driving_modes"][mode]["shift_score_bias"] = float(value)
    return FuzzyController(config=parse_fuzzy_config(raw))


def probe_modes(bias: Dict[str, float], throttle_pct: float, duration_s: float = 60.0,
                vehicle_cfg: Optional[VehicleConfig] = None, gradient_deg: float = 0.0) -> Dict[str, dict]:
    """Constant-throttle acceleration from rest for each mode; returns shifts + summary metrics."""
    cfg = vehicle_cfg or load_vehicle_config()
    out: Dict[str, dict] = {}
    for mode in MODES:
        vehicle = Vehicle(cfg, ConstantGradientRoad(gradient_deg))
        # Style-neutral: this probes the mode biases themselves, not a driver's learned style.
        controller = HybridController(cfg, fuzzy=fuzzy_with_bias(bias), mode=mode, use_style=False)
        result = run_session(vehicle, controller, lambda t, s: (throttle_pct, 0.0), duration_s,
                             SessionRecorder(cfg))
        m = compute_metrics(result, min_distance_km=cfg.simulation.min_distance_for_consumption_km)
        out[mode] = {
            "shifts": [(round(e.time_s, 1), e.from_gear, e.to_gear, round(e.speed_kmh, 1),
                        round(e.engine_rpm)) for e in result.shift_events],
            "avg_rpm": m["avg_rpm"], "l_per_100km": m["l_per_100km"], "avg_speed_kmh": m["avg_speed_kmh"],
            "distance_km": m["distance_km"],
        }
    return out


def upshift_speed(shifts: List[tuple], from_gear: int) -> Optional[float]:
    for _, g0, _, speed, _ in shifts:
        if g0 == from_gear:
            return speed
    return None
