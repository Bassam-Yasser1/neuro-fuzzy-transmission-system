"""Driving-session manager: setup, ignition, pedals, timer, pause, reset, telemetry and results.

This is the headless core of the Pygame driving screen.  It owns the vehicle, the Neuro-Fuzzy
controller, the two pedals and a :class:`SessionRecorder`, and advances the simulation with the
fixed 1/60 s physics step using a wall-clock accumulator (``advance``).  The same recorder,
controller and metrics code is used by the offline evaluation (``src/evaluation``), so the game
and the evaluation measure exactly the same things.

Session rules (specification sections 3.3-3.5):

* a new session starts stationary, in 1st gear, ignition OFF; the user starts the engine
  (I key / dashboard button) and nothing drives while the engine is off;
* pause freezes physics, pedals, timer, controller and statistics;
* the session ends when the selected duration is reached or ``end()`` is called (red End
  button); results are computed from the *actual* elapsed time and recorded samples;
* ``reset()`` restarts the same setup and clears all statistics.

The six NN input features of every physics step are also kept (``drive_features``) so that, after
the session, the driver profile's neural network can be fine-tuned on how this driver drove.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.app.pedals import Pedal
from src.evaluation.metrics import EvalSettings, compute_metrics
from src.evaluation.telemetry import SessionRecorder, SessionResult, rejected_events_from_safety
from src.hybrid.controller import HybridController, HybridOutput
from src.hybrid.estimators import DemandEstimator
from src.simulation.engine import IgnitionState
from src.simulation.road import Road
from src.simulation.vehicle import Vehicle, VehicleState
from src.utils.config import AUTO_MODE, ROADS, SESSION_MODES, HybridConfig, VehicleConfig, load_hybrid_config

MAX_STEPS_PER_FRAME = 6     # cap so a long stall never produces a burst of catch-up physics

# The engine can only be switched off once the car is (practically) at a standstill.
ENGINE_OFF_MAX_SPEED_KMH = 1.0


@dataclass
class SessionSetup:
    """What the user chooses on the Pre-Drive Setup screen.

    ``mode`` is ``"auto"`` in the game (the neural network picks Eco / Normal / Sport from the
    driver's style); fixed modes remain available for the offline evaluation and tests."""

    road: str = "city"
    mode: str = AUTO_MODE
    duration_min: int = 5
    seed: int = 0

    def validate(self, min_minutes: int, max_minutes: int) -> Optional[str]:
        """Return an error message, or None if the setup is valid."""
        if self.road not in ROADS:
            return f"Unknown road {self.road!r}"
        if self.mode not in SESSION_MODES:
            return f"Unknown driving mode {self.mode!r}"
        if not isinstance(self.duration_min, int) or isinstance(self.duration_min, bool):
            return "Duration must be a whole number of minutes"
        if not min_minutes <= self.duration_min <= max_minutes:
            return f"Duration must be between {min_minutes} and {max_minutes} minutes"
        return None

    @property
    def duration_s(self) -> float:
        return float(self.duration_min) * 60.0


class DrivingSession:
    def __init__(self, setup: SessionSetup, vehicle_cfg: VehicleConfig,
                 hybrid_cfg: Optional[HybridConfig] = None, estimator: Optional[DemandEstimator] = None,
                 eval_settings: EvalSettings = EvalSettings()) -> None:
        err = setup.validate(1, 10_000)
        if err:
            raise ValueError(err)
        self.setup = setup
        self.cfg = vehicle_cfg
        self.hybrid_cfg = hybrid_cfg or load_hybrid_config()
        self.road = Road(setup.road, setup.seed)
        self.vehicle = Vehicle(vehicle_cfg, self.road)
        # The driving style shapes the shifts only in Adaptive; Eco / Normal / Sport are pure presets
        # (pedals + mode).  The style is still learned from every drive afterwards.
        self.controller = HybridController(vehicle_cfg, self.hybrid_cfg, estimator=estimator, mode=setup.mode,
                                           use_style=setup.mode == AUTO_MODE)
        self.recorder = SessionRecorder(vehicle_cfg, near_limit_fraction=eval_settings.near_limit_fraction)
        self._eval_settings = eval_settings
        rate = vehicle_cfg.controls.pedal_return_rate_percent_per_s
        self.accelerator = Pedal(rate)
        self.brake = Pedal(rate)
        self.dt = vehicle_cfg.simulation.timestep_s
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Restart the current setup: stationary, 1st gear, ignition OFF, statistics cleared."""
        self.vehicle.reset()
        self.controller.reset()
        self.recorder.reset()
        self.recorder.meta.update(self.meta())
        self.accelerator.reset()
        self.brake.reset()
        self.paused = False
        self.ended = False
        self.end_reason: Optional[str] = None
        self.result: Optional[SessionResult] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.last_output: Optional[HybridOutput] = None
        self._accumulator = 0.0
        self._features: List[np.ndarray] = []

    def meta(self) -> Dict[str, Any]:
        return {"road": self.setup.road, "mode": self.setup.mode, "requested_duration_s": self.setup.duration_s,
                "seed": self.setup.seed, "estimator": type(self.controller.estimator).__name__}

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> VehicleState:
        return self.vehicle.state

    @property
    def elapsed_s(self) -> float:
        return self.vehicle.state.time_s

    @property
    def remaining_s(self) -> float:
        return max(0.0, self.setup.duration_s - self.elapsed_s)

    @property
    def running(self) -> bool:
        return not self.paused and not self.ended

    # ------------------------------------------------------------------ commands
    def toggle_pause(self) -> bool:
        if self.ended:
            return False
        self.paused = not self.paused
        return True

    def pause(self) -> None:
        if not self.ended:
            self.paused = True

    def resume(self) -> None:
        self.paused = False

    def ignition_on(self) -> bool:
        return self.vehicle.start_engine() if self.running else False

    def ignition_off(self) -> bool:
        """Switch the engine off - refused while the car is still moving (safety lock)."""
        if not self.running or self.engine_off_locked:
            return False
        return self.vehicle.stop_engine()

    @property
    def engine_off_locked(self) -> bool:
        """True while the car moves: the ignition-off request is ignored until it has stopped."""
        return abs(self.state.speed_kmh) > ENGINE_OFF_MAX_SPEED_KMH

    def toggle_ignition(self) -> bool:
        if self.state.ignition is IgnitionState.OFF:
            return self.ignition_on()
        return self.ignition_off()

    # ------------------------------------------------------------------ simulation
    def step(self) -> VehicleState:
        """One fixed physics step (pedals -> controller -> vehicle -> telemetry)."""
        if self.ended:
            return self.state
        self.accelerator.update(self.dt)
        self.brake.update(self.dt)
        throttle, brake = self.accelerator.value, self.brake.value
        out = self.controller.control(self.vehicle, throttle, brake)
        state = self.vehicle.step(throttle, brake)
        self.recorder.record(state, out)
        self.last_output = out
        self._features.append(out.features)
        if state.time_s >= self.setup.duration_s - 1e-9:
            self.end("timer")
        return state

    def advance(self, real_dt: float) -> int:
        """Advance by wall-clock ``real_dt`` seconds in fixed steps; returns the steps taken."""
        if real_dt < 0:
            raise ValueError("real_dt must be non-negative")
        if not self.running:
            self._accumulator = 0.0
            return 0
        self._accumulator += real_dt
        steps = 0
        while self._accumulator >= self.dt - 1e-12 and steps < MAX_STEPS_PER_FRAME and not self.ended:
            self.step()
            self._accumulator -= self.dt
            steps += 1
        if steps >= MAX_STEPS_PER_FRAME:
            self._accumulator = 0.0          # drop the backlog instead of fast-forwarding
        return steps

    # ------------------------------------------------------------------ finishing
    def end(self, reason: str = "user") -> Dict[str, Any]:
        """End the session now and compute the results from what was actually recorded."""
        if self.ended:
            return self.metrics or {}
        self.ended = True
        self.paused = False
        self.end_reason = reason
        if self.recorder.steps == 0:            # ended before a single physics step: record the idle state
            self.recorder.record(self.vehicle.state, None)
        self.result = self.recorder.finalize(safety_stats=self.controller.safety.stats(),
                                             rejected_events=rejected_events_from_safety(self.controller.safety))
        self.metrics = compute_metrics(self.result, self._eval_settings,
                                       self.cfg.simulation.min_distance_for_consumption_km)
        self.metrics["requested_duration_s"] = self.setup.duration_s
        self.metrics["end_reason"] = reason
        return self.metrics

    def drive_features(self) -> np.ndarray:
        """(steps, 6) NN input features of every physics step so far (for per-profile learning)."""
        return np.asarray(self._features, dtype=float).reshape(-1, 6)

    @property
    def style(self) -> Optional[float]:
        """Current smoothed driving style 0..1 from the NN (None with the heuristic estimator)."""
        return self.controller.style

    @property
    def active_mode(self) -> str:
        """Mode in effect now: Eco / Normal / Sport (in auto mode: the one the network picked)."""
        return self.controller.active_mode

    # ------------------------------------------------------------------ dashboard helpers
    def instantaneous_consumption(self) -> Dict[str, Optional[float]]:
        """Fuel flow now: L/h always; L/100 km only when moving (None otherwise)."""
        s = self.state
        lph = s.fuel_flow_lph
        l100 = lph / s.speed_kmh * 100.0 if s.speed_kmh > 1.0 else None
        return {"l_per_h": lph, "l_per_100km": l100}
