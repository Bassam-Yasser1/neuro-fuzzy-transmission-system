"""Headless simulation loop: driver -> hybrid controller -> vehicle, recorded by a SessionRecorder.

The loop follows the runtime update order of the specification (without UI/audio):
driver command -> features -> demand estimate -> fuzzy score -> shift request -> safety layer ->
vehicle physics -> telemetry.  The Pygame session (step A.6) uses the same pieces, only with the
mouse pedals as the driver and a wall-clock-driven accumulator for the fixed 1/60 s steps.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from src.evaluation.telemetry import SessionRecorder, SessionResult, rejected_events_from_safety
from src.hybrid.controller import HybridController
from src.simulation.vehicle import Vehicle, VehicleState

# A driver maps (simulation time, last vehicle state) -> (throttle %, brake %).
Driver = Callable[[float, VehicleState], Tuple[float, float]]

# simulate a session without gui

def run_session(vehicle: Vehicle, controller: HybridController, driver: Driver, duration_s: float,
                recorder: SessionRecorder, *, initial_speed_kmh: float = 0.0, initial_gear: int = 1,
                engine_running: bool = True, meta: Optional[Dict[str, Any]] = None) -> SessionResult:
    """Run one fixed-step session of ``duration_s`` simulated seconds and return its result."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    vehicle.reset(initial_speed_kmh=initial_speed_kmh, gear=initial_gear, engine_running=engine_running)
    controller.reset()
    recorder.reset()
    if meta:
        recorder.meta.update(meta)

    steps = int(round(duration_s / vehicle.dt))
    for _ in range(steps):
        state = vehicle.state
        throttle, brake = driver(state.time_s, state)
        out = controller.control(vehicle, throttle, brake)
        new_state = vehicle.step(throttle, brake)
        recorder.record(new_state, out)

    return recorder.finalize(safety_stats=controller.safety.stats(),
                             rejected_events=rejected_events_from_safety(controller.safety))
