"""The six scripted automated-evaluation scenarios (no mouse input needed).

Each :class:`Scenario` describes a constant-gradient road, the initial vehicle state and a
*driver script* ``(t, state) -> (throttle %, brake %)``.  Drivers are deterministic functions of
simulation time and vehicle state; the only randomness is an optional, seeded, low-pass filtered
throttle jitter (``throttle_noise_pct``) that makes repeated runs with different seeds differ a
little, like a human foot, while a fixed seed reproduces a run exactly.

Scenarios that test a controller *response* carry an :class:`Expectation`: at ``change_time_s`` the
script changes the demand and the runner measures the time to the first accepted shift in
``direction`` (see ``metrics.response_time``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.simulation.vehicle import VehicleState

Command = Tuple[float, float]

# defines the scenarios the car can go through
# gentle acceleration, aggresive acceleration, steady cruise, uphill climb, downhill, decelration braking

def _clip(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, x))


def _ramp(t: float, t0: float, t1: float, v0: float, v1: float) -> float:
    if t <= t0:
        return v0
    if t >= t1:
        return v1
    return v0 + (v1 - v0) * (t - t0) / (t1 - t0)


class SpeedHold:
    """PI throttle controller holding a target speed (anti-windup by clamping the integral)."""

    def __init__(self, target_kmh: float, kp: float = 3.0, ki: float = 0.8, max_throttle: float = 100.0,
                 feed_forward_pct: float = 0.0) -> None:
        self.target, self.kp, self.ki, self.max_throttle = target_kmh, kp, ki, max_throttle
        self._i = feed_forward_pct          # initial integral = rough cruise throttle (avoids a sag)

    def __call__(self, state: VehicleState, dt: float = 1 / 60) -> float:
        err = self.target - state.speed_kmh
        self._i = _clip(self._i + self.ki * err * dt, 0.0, self.max_throttle)
        return _clip(self.kp * err + self._i, 0.0, self.max_throttle)


class _Jitter:
    """Seeded AR(1) noise added to a positive throttle."""

    def __init__(self, seed: int, amplitude_pct: float) -> None:
        self._rng = np.random.default_rng(seed)
        self._a = amplitude_pct
        self._x = 0.0

    def __call__(self, throttle: float) -> float:
        self._x = 0.97 * self._x + 0.03 * float(self._rng.standard_normal()) * 6.0
        return _clip(throttle + self._a * self._x, 0.0, 100.0) if throttle > 0.5 else throttle


@dataclass(frozen=True)
class Expectation:
    change_time_s: float
    direction: int          # +1 upshift expected, -1 downshift expected
    max_wait_s: float
    description: str


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    description: str
    tests: str
    duration_s: float
    gradient_deg: float
    initial_speed_kmh: float
    initial_gear: int
    make_driver: Callable[[int, float], Callable[[float, VehicleState], Command]]
    parameters: Dict[str, Any] = field(default_factory=dict)
    expectation: Optional[Expectation] = None


# --------------------------------------------------------------------------- drivers
def _gentle(seed: int, noise: float):
    jit = _Jitter(seed, noise)

    def driver(t: float, s: VehicleState) -> Command:
        # low -> medium demand over 20 s, then settle to a lower steady value
        if t < 2.0:
            thr = 0.0
        elif t < 22.0:
            thr = _ramp(t, 2.0, 22.0, 8.0, 40.0)
        else:
            thr = _ramp(t, 22.0, 28.0, 40.0, 25.0)
        return jit(thr), 0.0
    return driver


def _aggressive(seed: int, noise: float):
    hold, jit = SpeedHold(60.0, feed_forward_pct=15.0), _Jitter(seed, noise)

    def driver(t: float, s: VehicleState) -> Command:
        if t < 8.0:
            return hold(s), 0.0                  # settled cruise at 60 km/h
        return jit(100.0), 0.0                   # sudden full throttle, held
    return driver


def _cruise(seed: int, noise: float):
    hold = SpeedHold(60.0, feed_forward_pct=15.0)
    jit = _Jitter(seed, noise)

    def driver(t: float, s: VehicleState) -> Command:
        return jit(hold(s)), 0.0
    return driver


def _uphill(seed: int, noise: float):
    jit = _Jitter(seed, noise)

    def driver(t: float, s: VehicleState) -> Command:
        thr = _ramp(t, 1.0, 4.0, 0.0, 70.0)      # moderate/high load, then hold
        return jit(thr), 0.0
    return driver


def _downhill(seed: int, noise: float):
    jit = _Jitter(seed, noise)

    def driver(t: float, s: VehicleState) -> Command:
        v = s.speed_kmh
        thr = 12.0 if v < 45.0 else 0.0          # light throttle, none when fast enough
        brake = _clip(2.0 * (v - 55.0), 0.0, 60.0)   # service brake keeps speed near 55 km/h
        return jit(thr), brake
    return driver


def _braking(seed: int, noise: float):
    hold = SpeedHold(100.0, feed_forward_pct=35.0)

    def driver(t: float, s: VehicleState) -> Command:
        if t < 5.0:
            return hold(s), 0.0
        if t < 10.0:
            return 0.0, 20.0
        if t < 13.0:
            return 0.0, 0.0
        if t < 19.0:
            return 0.0, 50.0
        return 0.0, 80.0
    return driver


def build_scenarios() -> List[Scenario]:
    return [
        Scenario("gentle_acceleration", "Gentle acceleration",
                 "Throttle rises gradually from low to medium over 20 s, then settles.",
                 "Normal upshift behaviour and smooth acceleration.",
                 60.0, 0.0, 0.0, 1, _gentle,
                 {"throttle_ramp_pct": [8, 40], "ramp_s": [2, 22], "settle_pct": 25},
                 Expectation(2.0, +1, 20.0, "first upshift after the throttle starts rising")),
        Scenario("aggressive_acceleration", "Aggressive acceleration",
                 "Cruise at 60 km/h, then at t = 8 s the throttle jumps to 100 % and stays.",
                 "Downshift responsiveness and high-load handling.",
                 40.0, 0.0, 60.0, 5, _aggressive,
                 {"cruise_kmh": 60, "step_time_s": 8, "step_throttle_pct": 100, "initial_gear": 5},
                 Expectation(8.0, -1, 5.0, "kick-down after the throttle step")),
        Scenario("steady_cruise", "Steady cruise",
                 "Hold 60 km/h with a PI throttle for 90 s.",
                 "Stable gear selection; no shift hunting.",
                 90.0, 0.0, 60.0, 4, _cruise, {"target_kmh": 60, "initial_gear": 4}),
        Scenario("uphill_climb", "Uphill climb",
                 "6 degree constant climb from rest with 70 % throttle.",
                 "No premature upshifts under heavy load.",
                 60.0, 6.0, 0.0, 1, _uphill, {"gradient_deg": 6, "throttle_pct": 70}),
        Scenario("downhill", "Downhill",
                 "6 degree descent from 40 km/h, light throttle, service brake keeps speed ~55 km/h.",
                 "Stable behaviour without engine braking.",
                 60.0, -6.0, 40.0, 4, _downhill,
                 {"gradient_deg": -6, "throttle_pct": 12, "speed_cap_kmh": 55, "initial_gear": 4}),
        Scenario("deceleration_braking", "Deceleration / braking",
                 "Cruise at 100 km/h, release the throttle, then brake 20 %, coast, 50 %, 80 % to a stop.",
                 "Upshifts are suppressed while braking; the car decelerates without engine braking.",
                 45.0, 0.0, 100.0, 5, _braking,
                 {"cruise_kmh": 100, "brake_schedule": "5-10s:20%, 13-19s:50%, 19s+:80%", "initial_gear": 5}),
    ]


SCENARIOS: Dict[str, Scenario] = {s.name: s for s in build_scenarios()}
