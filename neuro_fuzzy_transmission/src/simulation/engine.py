"""Generic four-cylinder petrol engine model.

* Ignition state machine: OFF -> STARTING -> RUNNING.
* Torque from a configurable lookup table with linear interpolation.
* Throttle scales the available torque linearly; there is NO negative (engine-braking)
  torque: with the throttle released the engine delivers 0 N·m.
* Rev limiter: no torque at or above the maximum safe RPM.
* Engine load (documented formula): ``load % = 100 * engine_torque / peak_torque``.
  It therefore depends on both throttle and RPM (e.g. full throttle at low RPM is a
  lower load than full throttle at peak-torque RPM).
* Fuel flow (simplified, not calibrated to any real engine):
  ``L/h = idle_flow + friction * max(0, rpm - idle)/1000 + fuel_per_kwh * power_kW``.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from enum import Enum

from src.utils.config import EngineParams, FuelParams


class IgnitionState(str, Enum):
    OFF = "OFF"
    STARTING = "STARTING"
    RUNNING = "RUNNING"


class Engine:
    def __init__(self, params: EngineParams, fuel: FuelParams) -> None:
        self._p = params
        self._fuel = fuel
        self._rpm_points = tuple(float(x) for x in params.torque_curve_rpm)
        self._nm_points = tuple(float(x) for x in params.torque_curve_nm)
        self._peak = max(self._nm_points)
        self.state = IgnitionState.OFF
        self._start_timer = 0.0

    # ------------------------------------------------------------------ ignition
    def reset(self, running: bool = False) -> None:
        self.state = IgnitionState.RUNNING if running else IgnitionState.OFF
        self._start_timer = 0.0

    def request_start(self) -> bool:
        """Begin the start sequence. Returns True if the request changed the state."""
        if self.state is not IgnitionState.OFF:
            return False
        self._start_timer = 0.0
        self.state = IgnitionState.RUNNING if self._p.start_duration_s <= 0 else IgnitionState.STARTING
        return True

    def request_stop(self) -> bool:
        """Switch the engine off immediately. Returns True if the request changed the state."""
        if self.state is IgnitionState.OFF:
            return False
        self.state = IgnitionState.OFF
        self._start_timer = 0.0
        return True

    def update(self, dt: float) -> None:
        if self.state is IgnitionState.STARTING:
            self._start_timer += dt
            if self._start_timer >= self._p.start_duration_s:
                self.state = IgnitionState.RUNNING

    @property
    def is_running(self) -> bool:
        return self.state is IgnitionState.RUNNING

    def cranking_rpm(self) -> float:
        """RPM during the start sequence: ramps from 0 up to idle."""
        if self.state is not IgnitionState.STARTING:
            return 0.0
        return self._p.idle_rpm * min(1.0, self._start_timer / self._p.start_duration_s)

    # ------------------------------------------------------------------ torque and load
    @property
    def peak_torque_nm(self) -> float:
        return self._peak

    def max_torque_nm(self, rpm: float) -> float:
        """Full-throttle torque at ``rpm`` (linear interpolation, clamped at the table ends)."""
        xs, ys = self._rpm_points, self._nm_points
        if rpm <= xs[0]:
            return ys[0]
        if rpm >= xs[-1]:
            return ys[-1]
        i = bisect_right(xs, rpm) - 1
        t = (rpm - xs[i]) / (xs[i + 1] - xs[i])
        return ys[i] + t * (ys[i + 1] - ys[i])

    def torque_nm(self, throttle_fraction: float, rpm: float) -> float:
        """Engine torque produced for a throttle fraction (0..1). Zero unless RUNNING."""
        if not self.is_running or rpm >= self._p.max_safe_rpm:
            return 0.0
        throttle = min(1.0, max(0.0, throttle_fraction))
        return throttle * self.max_torque_nm(rpm)

    def load_pct(self, torque_nm: float) -> float:
        """Normalised engine load 0..100 % (torque relative to the engine's peak torque)."""
        return min(100.0, max(0.0, 100.0 * torque_nm / self._peak))

    # ------------------------------------------------------------------ fuel
    def fuel_flow_lph(self, rpm: float, torque_nm: float) -> float:
        """Instantaneous fuel flow in litres per hour (0 unless RUNNING)."""
        if not self.is_running:
            return 0.0
        power_kw = max(0.0, torque_nm) * rpm * 2.0 * math.pi / 60.0 / 1000.0
        friction = self._fuel.friction_fuel_lph_per_krpm * max(0.0, rpm - self._p.idle_rpm) / 1000.0
        return self._fuel.idle_fuel_flow_lph + friction + self._fuel.fuel_per_kwh_l * power_kw
