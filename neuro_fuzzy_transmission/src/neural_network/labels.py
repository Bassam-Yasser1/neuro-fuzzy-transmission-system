"""Training labels computed from *observable* driving (used for per-profile fine-tuning).

A real player has no hidden "true demand", so after each session the profile's network is
fine-tuned on two labels derived from what the driver actually did:

* **Hindsight demand** - the driver's acceleration demand at time t is revealed by what the
  throttle does next: ``demand[t] = mean(throttle over [t, t + horizon])``, with throttle counted
  as 0 while the brake is pressed, and ``demand[t] = 0`` if the brake is pressed at t.  A driver
  who stabs the pedal teaches the network that a small, fast-rising throttle means *high* demand;
  a driver who rolls on gently teaches it the opposite.
* **Style index** - a centred rolling-window aggressiveness index built from four habits of the
  driver: how *fast* the foot presses the pedal, how *deep*, how hard the car accelerates / slows
  down, and how hard the brake is used (see :func:`style_components`).  The foot speed is weighted by
  pedal travel, so one quick stab counts as fast even though it lasts a single frame with a mouse.
  Acceleration has the smallest weight because it also depends on the car's own mode.
  The raw index is mapped onto the style scale 0 (calm) .. 1 (aggressive) with a calibration that
  is fitted on the synthetic Calm / Normal / Aggressive episodes (see :func:`fit_style_calibration`)
  and stored in the base model, so real drivers and synthetic drivers share one scale.

All functions take the (n, 6) feature array in the fixed ``FEATURE_NAMES`` order and the sample
interval ``dt``; they are deterministic.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

THROTTLE, RATE, SPEED, ACCEL, BRAKE, GRADIENT = range(6)
BRAKE_ON_PCT = 5.0
STYLE_COMPONENTS = ("foot_speed", "pedal_depth", "acceleration", "braking")
STYLE_WEIGHTS = (0.15, 0.50, 0.10, 0.25)    # same order


def _window_sum(x: np.ndarray, half: int) -> np.ndarray:
    """Sum of x over the centred window [i - half, i + half] (truncated at the ends)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    i = np.arange(n)
    lo = np.clip(i - half, 0, n)
    hi = np.clip(i + half + 1, 0, n)
    return c[hi] - c[lo]

# look at the behavior of the driver in the next second
def hindsight_demand(F: np.ndarray, dt: float, horizon_s: float = 1.0) -> np.ndarray:
    """Demand label (0..100) per sample from the throttle over the next ``horizon_s`` seconds."""
    F = np.asarray(F, float)
    n = len(F)
    if n == 0:
        return np.zeros(0)
    braking = F[:, BRAKE] > BRAKE_ON_PCT
    thr = np.where(braking, 0.0, F[:, THROTTLE])
    k = max(1, int(round(horizon_s / dt)))
    c = np.concatenate([[0.0], np.cumsum(thr)])
    i = np.arange(n)
    hi = np.minimum(i + k + 1, n)
    demand = (c[hi] - c[i]) / (hi - i)
    demand[braking] = 0.0
    return np.clip(demand, 0.0, 100.0)

# it is computed from some inputs from the driver behavior
def style_components(F: np.ndarray, dt: float, window_s: float = 10.0,
                     min_active_fraction: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """(n, 4) rolling driver habits, each 0..1 in ``STYLE_COMPONENTS`` order, and a validity mask.

    A sample is valid if at least ``min_active_fraction`` of its window is active driving.
    """
    F = np.asarray(F, float)
    n = len(F)
    if n == 0:
        return np.zeros((0, 4)), np.zeros(0, bool)
    thr, rate, spd = F[:, THROTTLE], F[:, RATE], F[:, SPEED]
    acc, brk = F[:, ACCEL], F[:, BRAKE]
    active = (thr > 2.0) | (brk > 2.0) | (spd > 3.0)
    on_thr = thr > 5.0
    on_brk = brk > BRAKE_ON_PCT
    half = max(1, int(round(window_s / dt / 2)))
    n_act = _window_sum(active.astype(float), half)
    n_thr = _window_sum(on_thr.astype(float), half)
    n_brk = _window_sum(on_brk.astype(float), half)
    n_all = _window_sum(np.ones(n), half)
    safe = lambda s, m: np.divide(s, m, out=np.zeros(n), where=m > 0)
    press = np.clip(rate, 0, 100) / 100.0 * active
    travel = _window_sum(press, half)
    # cumulative-sum round-off can leave a tiny non-zero travel in windows without any press
    rate_m = np.where(travel > 1e-6, safe(_window_sum(press ** 2, half), np.maximum(travel, 1e-6)), 0.0)
    thr_m = safe(_window_sum(thr / 100.0 * on_thr, half), n_thr)
    acc_m = safe(_window_sum(np.minimum(np.abs(acc) / 4.0, 1.0) * active, half), n_act)
    brk_m = safe(_window_sum(brk / 100.0 * on_brk, half), n_brk)
    valid = n_act / n_all >= min_active_fraction
    return np.clip(np.column_stack([rate_m, thr_m, acc_m, brk_m]), 0.0, 1.0), valid

# calibration to put it in (0-1)
def style_index_raw(F: np.ndarray, dt: float, window_s: float = 10.0,
                    min_active_fraction: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """Raw (uncalibrated) rolling aggressiveness index and a validity mask."""
    parts, valid = style_components(F, dt, window_s, min_active_fraction)
    return parts @ np.asarray(STYLE_WEIGHTS), valid


def drive_habits(F: np.ndarray, dt: float) -> Optional[Dict[str, float]]:
    """Mean of each habit (0..1) over a whole drive for the results screen; None without active driving."""
    parts, valid = style_components(F, dt)
    if not valid.any():
        return None
    return dict(zip(STYLE_COMPONENTS, (float(x) for x in parts[valid].mean(axis=0))))


def fit_style_calibration(raw_by_class: Dict[str, np.ndarray]) -> Dict[str, list]:
    """Map the medians of the raw index for calm / normal / aggressive onto 0 / 0.5 / 1."""
    med = [float(np.median(raw_by_class[k])) for k in ("calm", "normal", "aggressive")]
    if not (med[0] < med[1] < med[2]):
        if med[0] >= med[2]:
            raise ValueError(f"style index does not separate calm from aggressive: medians {med}")
        med[1] = 0.5 * (med[0] + med[2])
    return {"raw": med, "style": [0.0, 0.5, 1.0]}


def calibrate_style(raw: np.ndarray, calibration: Dict[str, Sequence[float]]) -> np.ndarray:
    """Piecewise-linear calibration with linear extrapolation, clipped to 0..1."""
    xs = np.asarray(calibration["raw"], float)
    ys = np.asarray(calibration["style"], float)
    raw = np.asarray(raw, float)
    out = np.interp(raw, xs, ys)
    lo, hi = raw < xs[0], raw > xs[-1]
    out[lo] = ys[0] + (raw[lo] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    out[hi] = ys[-1] + (raw[hi] - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return np.clip(out, 0.0, 1.0)


def driving_labels(F: np.ndarray, dt: float, calibration: Dict[str, Sequence[float]],
                   fallback_style: float = 0.5, horizon_s: float = 1.0,
                   window_s: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(demand 0..100, style 0..1, active mask) for a recorded drive.

    Samples whose style window is not active enough get ``fallback_style`` (the profile's current
    learned style), so long idle periods neither push the style up nor down.
    """
    demand = hindsight_demand(F, dt, horizon_s)
    raw, valid = style_index_raw(F, dt, window_s)
    style = np.where(valid, calibrate_style(raw, calibration), float(fallback_style))
    F = np.asarray(F, float)
    active = (F[:, THROTTLE] > 2.0) | (F[:, BRAKE] > 2.0) | (F[:, SPEED] > 3.0) if len(F) else np.zeros(0, bool)
    return demand, style, active
