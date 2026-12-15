"""Spring-return pedal model shared by the mouse sliders (UI) and headless tests.

A pedal holds a value in 0..100 %.  While it is *held* (mouse button down on its slider) the
value follows the pointer; after release it returns to 0 at the configured rate
(``controls.pedal_return_rate_percent_per_s`` in ``config/vehicle.json``).  The accelerator and
the brake are two independent instances; the pedal-conflict policy (brake above 5 % cuts engine
torque) lives in the vehicle model, not here.
"""
from __future__ import annotations

import math


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return min(high, max(low, value))


class Pedal:
    def __init__(self, return_rate_pct_per_s: float) -> None:
        if not (math.isfinite(return_rate_pct_per_s) and return_rate_pct_per_s > 0):
            raise ValueError("return_rate_pct_per_s must be a positive finite number")
        self.return_rate = float(return_rate_pct_per_s)
        self.value = 0.0
        self.held = False

    def press(self, value_pct: float) -> None:
        """Pointer is on the slider: follow it (and stop the spring return)."""
        if not math.isfinite(value_pct):
            raise ValueError("pedal value must be finite")
        self.value = _clamp(float(value_pct))
        self.held = True

    def release(self) -> None:
        self.held = False

    def reset(self) -> None:
        self.value = 0.0
        self.held = False

    def update(self, dt: float) -> None:
        """Advance the spring return by ``dt`` seconds (no-op while held)."""
        if dt < 0:
            raise ValueError("dt must be non-negative")
        if not self.held and self.value > 0.0:
            self.value = max(0.0, self.value - self.return_rate * dt)

    @property
    def fraction(self) -> float:
        return self.value / 100.0
