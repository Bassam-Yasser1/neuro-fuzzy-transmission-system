"""Session / controller metrics computed from recorded telemetry (nothing is hardcoded).

Definitions (all thresholds are fields of :class:`EvalSettings` and can be changed):

* ``avg_speed_kmh`` - time-weighted mean of the speed samples.
* ``avg_rpm`` - time-weighted mean engine RPM over the samples where the engine is RUNNING.
* ``l_per_100km`` - ``fuel / distance_km * 100``; ``None`` (N/A) below the configured minimum
  distance (``min_distance_for_consumption_km`` in ``vehicle.json``).
* ``direction_reversals`` - a gear change in the *opposite* direction of the previous gear change
  within ``hunting_window_s``.  One reversal alone can be legitimate (a kick-down followed by an
  upshift once the revs rise).  Standstill resets are excluded.
* ``shift_hunting_events`` - two reversals in a row inside the window (up-down-up or down-up-down,
  each gap shorter than ``hunting_window_s``): genuine flapping.
* ``rapid_repeated_shifts`` - a shift that starts less than ``rapid_shift_window_s`` after the
  previous one.
* ``time_near_rpm_limit_s`` - time at or above ``near_limit_fraction`` x max safe RPM.
* ``rpm_limit_violation_*`` - physics steps with RPM above the maximum safe RPM (the rev limiter
  prevents this under power; it can still happen when coasting downhill since there is no engine
  braking in the model).
* ``time_in_range_pct`` - share of the *moving* time (speed above the standstill speed) in which the
  engine RPM is inside ``[reasonable_rpm_low, reasonable_rpm_high]``.
* ``upshifts_under_heavy_uphill_load`` - accepted upshifts made while the road gradient is at least
  ``heavy_uphill_gradient_deg`` and the engine load is at least ``heavy_load_pct``.
* ``upshifts_while_braking`` - accepted upshifts with the brake pressure above ``braking_pct``.
* ``response_time_s`` - computed by the scenario runner (time from a scripted demand change to the
  first accepted shift in the expected direction); see :func:`response_time`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.evaluation.telemetry import SessionResult, ShiftEvent
from src.hybrid.safety import STANDSTILL_RESET

# check the metrics used

@dataclass(frozen=True)
class EvalSettings:
    hunting_window_s: float = 5.0
    rapid_shift_window_s: float = 2.0
    near_limit_fraction: float = 0.95
    reasonable_rpm_low: float = 1200.0
    reasonable_rpm_high: float = 5000.0
    heavy_uphill_gradient_deg: float = 3.0
    heavy_load_pct: float = 70.0
    braking_pct: float = 5.0
    moving_speed_kmh: float = 5.0


def _time_weighted_mean(t: np.ndarray, x: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean of x weighted by the time each sample represents (backward interval)."""
    if len(t) == 0:
        return 0.0
    dt = np.diff(t, prepend=0.0)
    if mask is not None:
        dt = dt * mask
    total = dt.sum()
    return float((x * dt).sum() / total) if total > 0 else 0.0


def _reversal_flags(events: List[ShiftEvent], window_s: float) -> List[bool]:
    """For each non-reset shift: does it reverse the previous shift within the window?"""
    flags, last = [], None
    for e in events:
        if e.reason == STANDSTILL_RESET:
            continue
        flags.append(last is not None and e.direction != last.direction and e.time_s - last.time_s < window_s)
        last = e
    return flags


def count_reversals(events: List[ShiftEvent], window_s: float) -> int:
    return sum(_reversal_flags(events, window_s))


def count_hunting(events: List[ShiftEvent], window_s: float) -> int:
    """Number of times two direction reversals follow each other (A, B, A inside the window)."""
    flags = _reversal_flags(events, window_s)
    return sum(1 for a, b in zip(flags, flags[1:]) if a and b)


def count_rapid(events: List[ShiftEvent], window_s: float) -> int:
    return sum(1 for a, b in zip(events, events[1:]) if b.time_s - a.time_s < window_s)


def response_time(events: List[ShiftEvent], change_time_s: float, direction: int,
                  max_wait_s: float) -> Optional[float]:
    """Time from ``change_time_s`` to the first accepted shift in ``direction`` (None if none)."""
    for e in events:
        if e.time_s >= change_time_s and e.direction == direction and e.reason != STANDSTILL_RESET:
            dt = e.time_s - change_time_s
            return dt if dt <= max_wait_s else None
    return None


def compute_metrics(result: SessionResult, settings: EvalSettings = EvalSettings(),
                    min_distance_km: float = 0.05) -> Dict[str, Any]:
    t = result.column("time_s")
    speed = result.column("speed_kmh")
    rpm = result.column("engine_rpm")
    ign = result.column("ignition")
    final = result.final_state
    running = (ign == 2).astype(float)
    moving = (speed > settings.moving_speed_kmh).astype(float)
    in_range = ((rpm >= settings.reasonable_rpm_low) & (rpm <= settings.reasonable_rpm_high)).astype(float)

    distance_km = final.distance_m / 1000.0
    fuel_l = final.fuel_used_l
    l_per_100 = fuel_l / distance_km * 100.0 if distance_km >= min_distance_km else None

    events = result.shift_events
    normal = [e for e in events if e.reason != STANDSTILL_RESET]
    ups = sum(1 for e in normal if e.direction > 0)
    downs = sum(1 for e in normal if e.direction < 0)
    resets = len(events) - len(normal)

    moving_time = float((np.diff(t, prepend=0.0) * moving).sum())
    in_range_time = float((np.diff(t, prepend=0.0) * moving * in_range).sum())
    stats = result.safety_stats
    c = result.counters

    return {
        "elapsed_s": float(t[-1]) if len(t) else 0.0,
        "distance_km": distance_km,
        "fuel_used_l": fuel_l,
        "l_per_100km": l_per_100,
        "avg_speed_kmh": _time_weighted_mean(t, speed),
        "max_speed_kmh": float(speed.max()) if len(speed) else 0.0,
        "avg_rpm": _time_weighted_mean(t, rpm, running),
        "max_rpm": float(c["max_rpm"]),
        "total_shifts": len(events),
        "upshifts": ups,
        "downshifts": downs,
        "standstill_resets": resets,
        "direction_reversals": count_reversals(events, settings.hunting_window_s),
        "shift_hunting_events": count_hunting(events, settings.hunting_window_s),
        "rapid_repeated_shifts": count_rapid(events, settings.rapid_shift_window_s),
        "requested_upshifts": int(stats.get("requested_upshifts", 0)),
        "requested_downshifts": int(stats.get("requested_downshifts", 0)),
        "rejected_shift_requests": int(stats.get("rejected_total", 0)),
        "rejected_by_reason": dict(stats.get("rejected_by_reason", {})),
        "time_near_rpm_limit_s": float(c["near_limit_time_s"]),
        "rpm_limit_violation_episodes": int(c["rpm_violation_episodes"]),
        "rpm_limit_violation_time_s": float(c["rpm_violation_time_s"]),
        "time_in_range_pct": 100.0 * in_range_time / moving_time if moving_time > 0 else None,
        "upshifts_under_heavy_uphill_load": sum(
            1 for e in normal if e.direction > 0 and e.gradient_deg >= settings.heavy_uphill_gradient_deg
            and e.engine_load_pct >= settings.heavy_load_pct),
        "upshifts_while_braking": sum(1 for e in normal if e.direction > 0 and e.brake_pct > settings.braking_pct),
        "final_gear": int(final.gear),
        "mean_demand_pct": _time_weighted_mean(t, result.column("demand_pct")),
    }


__all__ = ["EvalSettings", "compute_metrics", "count_hunting", "count_reversals", "count_rapid", "response_time"]
