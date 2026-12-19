"""Telemetry recording shared by the headless evaluation and (later) the Pygame session.

``SessionRecorder.record`` is called once per physics step with the new vehicle state and the
controller output.  It

* stores one telemetry sample every ``telemetry_every_n_steps`` physics steps (20 Hz by default;
  physics runs at 60 Hz),
* keeps exact per-physics-step accumulators for safety-relevant quantities (time near the RPM
  limit, RPM-limit violations) so they do not depend on the logging rate,
* logs every *accepted* shift (the moment the transmission starts the shift) as a
  :class:`ShiftEvent` with the operating point that triggered it.

All timestamps are simulation time, never wall-clock time.  The recorder is headless; the UI only
needs to call ``record`` for every non-paused physics step and ``finalize`` when the session ends.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.fuzzy.inference import ShiftRequest
from src.hybrid.controller import HybridOutput
from src.hybrid.safety import STANDSTILL_RESET
from src.simulation.vehicle import VehicleState
from src.utils.config import VehicleConfig

# Column order of the exported telemetry CSV / arrays.
TELEMETRY_COLUMNS = (
    "time_s", "speed_kmh", "engine_rpm", "gear", "throttle_pct", "throttle_effective_pct",
    "brake_pct", "demand_pct", "shift_score", "shift_request", "engine_load_pct",
    "gradient_deg", "accel_mps2", "fuel_flow_lph", "fuel_cumulative_l", "distance_m",
    "ignition", "shifting",
)

# recording the surroundings of the session and the outputs of the car

@dataclass(frozen=True)
class ShiftEvent:
    """An accepted gear change (logged when the transmission starts the shift)."""

    time_s: float
    from_gear: int
    to_gear: int
    direction: int                  # +1 upshift, -1 downshift
    reason: str                     # "accepted" or "standstill_reset"
    score: float
    demand_pct: float
    engine_rpm: float
    speed_kmh: float
    engine_load_pct: float
    gradient_deg: float
    brake_pct: float
    throttle_pct: float

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class SessionResult:
    """Everything a finished session produced (arrays are aligned, one row per sample)."""

    meta: Dict[str, Any]
    columns: tuple
    samples: np.ndarray                         # shape (n, len(columns))
    shift_events: List[ShiftEvent]
    rejected_events: List[Dict[str, Any]]       # edge-triggered rejections from the safety layer
    safety_stats: Dict[str, Any]
    counters: Dict[str, float]                  # exact per-physics-step accumulators
    final_state: VehicleState

    def column(self, name: str) -> np.ndarray:
        return self.samples[:, self.columns.index(name)]


@dataclass
class _Counters:
    time_s: float = 0.0
    running_time_s: float = 0.0
    near_limit_time_s: float = 0.0
    violation_time_s: float = 0.0
    violation_steps: int = 0
    violation_episodes: int = 0
    max_rpm: float = 0.0
    _in_violation: bool = field(default=False, repr=False)


class SessionRecorder:
    def __init__(self, vehicle_config: VehicleConfig, near_limit_fraction: float = 0.95,
                 meta: Optional[Dict[str, Any]] = None) -> None:
        self._cfg = vehicle_config
        self._every = vehicle_config.simulation.telemetry_every_n_steps
        self._dt = vehicle_config.simulation.timestep_s
        self._max_rpm = vehicle_config.engine.max_safe_rpm
        self._near_rpm = near_limit_fraction * self._max_rpm
        self.meta: Dict[str, Any] = dict(meta or {})
        self.reset()

    def reset(self) -> None:
        self._rows: List[List[float]] = []
        self._events: List[ShiftEvent] = []
        self._counters = _Counters()
        self._steps = 0
        self._last_row_step = -1
        self._last_state: Optional[VehicleState] = None
        self._last_out: Optional[HybridOutput] = None

    @property
    def steps(self) -> int:
        """Number of physics steps recorded since the last reset."""
        return self._steps

    # ------------------------------------------------------------------ recording
    def record(self, state: VehicleState, out: Optional[HybridOutput]) -> None:
        self._steps += 1
        c = self._counters
        dt = self._dt
        c.time_s = state.time_s
        running = state.ignition.name == "RUNNING"
        if running:
            c.running_time_s += dt
            if state.engine_rpm >= self._near_rpm:
                c.near_limit_time_s += dt
        c.max_rpm = max(c.max_rpm, state.engine_rpm)

        violating = state.engine_rpm > self._max_rpm + 1e-6
        if violating:
            c.violation_steps += 1
            c.violation_time_s += dt
            if not c._in_violation:
                c.violation_episodes += 1
        c._in_violation = violating

        if out is not None and out.decision.shift:
            d = out.decision
            self._events.append(ShiftEvent(
                time_s=out.time_s, from_gear=d.current_gear, to_gear=int(d.target_gear),
                direction=int(np.sign(d.target_gear - d.current_gear)), reason=d.reason,
                score=out.score, demand_pct=out.demand, engine_rpm=_prev_rpm(self._last_state, state),
                speed_kmh=_prev_speed(self._last_state, state),
                engine_load_pct=_prev(self._last_state, state, "engine_load_pct"),
                gradient_deg=_prev(self._last_state, state, "road_gradient_deg"),
                brake_pct=state.brake_pct, throttle_pct=state.throttle_request_pct))

        self._last_state, self._last_out = state, out
        if self._steps % self._every == 0:
            self._append_row(state, out)
            self._last_row_step = self._steps

    def _append_row(self, state: VehicleState, out: Optional[HybridOutput]) -> None:
        self._rows.append([
            state.time_s, state.speed_kmh, state.engine_rpm, state.gear, state.throttle_request_pct,
            state.throttle_effective_pct, state.brake_pct,
            out.demand if out else 0.0, out.score if out else 0.0,
            int(out.request) if out else 0, state.engine_load_pct, state.road_gradient_deg,
            state.accel_mps2, state.fuel_flow_lph, state.fuel_used_l, state.distance_m,
            _ign_code(state), int(state.shifting),
        ])

    # ------------------------------------------------------------------ finishing
    def finalize(self, safety_stats: Optional[Dict[str, Any]] = None,
                 rejected_events: Optional[List[Dict[str, Any]]] = None) -> SessionResult:
        if self._last_state is None:
            raise RuntimeError("no samples recorded")
        # Make sure the very last state is in the series (the true end time of the session).
        if self._last_row_step != self._steps:
            self._append_row(self._last_state, self._last_out)
        c = self._counters
        counters = {
            "elapsed_s": c.time_s, "running_time_s": c.running_time_s,
            "near_limit_time_s": c.near_limit_time_s, "rpm_violation_time_s": c.violation_time_s,
            "rpm_violation_steps": c.violation_steps, "rpm_violation_episodes": c.violation_episodes,
            "max_rpm": c.max_rpm, "physics_steps": self._steps,
        }
        return SessionResult(
            meta=dict(self.meta), columns=TELEMETRY_COLUMNS,
            samples=np.asarray(self._rows, dtype=float), shift_events=list(self._events),
            rejected_events=list(rejected_events or []), safety_stats=dict(safety_stats or {}),
            counters=counters, final_state=self._last_state)


def _ign_code(state: VehicleState) -> int:
    return {"OFF": 0, "STARTING": 1, "RUNNING": 2}.get(state.ignition.name, -1)


# The controller decides on the state *before* the physics step, so the operating point of a
# shift is the previous state.  On the very first step there is no previous state.
def _prev(prev: Optional[VehicleState], now: VehicleState, attr: str) -> float:
    return float(getattr(prev if prev is not None else now, attr))


def _prev_rpm(prev, now) -> float:
    return _prev(prev, now, "engine_rpm")


def _prev_speed(prev, now) -> float:
    return float((prev if prev is not None else now).speed_kmh)


def rejected_events_from_safety(safety) -> List[Dict[str, Any]]:
    """Edge-triggered rejected requests recorded by the safety layer."""
    events = []
    for d in safety.history:
        if d.rejected:
            events.append({
                "time_s": d.time_s, "request": ShiftRequest(d.request).name.lower(),
                "current_gear": d.current_gear, "target_gear": d.target_gear, "reason": d.reason,
                "score": d.score, "projected_rpm": d.projected_rpm,
            })
    return events


__all__ = ["SessionRecorder", "SessionResult", "ShiftEvent", "TELEMETRY_COLUMNS",
           "rejected_events_from_safety", "STANDSTILL_RESET"]
