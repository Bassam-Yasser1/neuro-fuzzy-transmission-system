"""Five-speed automatic transmission model.

This class models the *mechanics* of changing gear: ratios, the shift in progress, the
minimum time between shifts and the torque interruption while shifting. Deciding WHEN to
shift (fuzzy score, safety checks, RPM limits) belongs to the hybrid/safety layer.

Conventions
-----------
* ``gear`` is the gear currently engaged. While a shift is in progress it still shows the
  old gear; ``pending_gear`` holds the target and ``gear`` changes when the shift completes.
* The minimum time between shifts is measured from the START of the previous shift.
* During a shift the overall ratio blends linearly from the old to the new gear, and the
  engine torque reaching the wheels is scaled by ``shift_torque_factor`` (0 = full cut).
* ``request_shift`` accepts any gear 1..NUM_GEARS (5) (so the safety layer can implement a direct
  standstill reset to 1st). Normal shifts are limited to +/-1 gear by the safety layer.
"""
from __future__ import annotations

import math
from typing import Optional

from src.utils.config import NUM_GEARS, TransmissionParams


def wheel_rpm(speed_mps: float, wheel_radius_m: float) -> float:
    """Wheel rotational speed in RPM for a vehicle speed."""
    return speed_mps / (2.0 * math.pi * wheel_radius_m) * 60.0


class Transmission:
    def __init__(self, params: TransmissionParams) -> None:
        self._p = params
        self.shift_duration_s = params.shift_duration_s   # duration of the NEXT shift (mode dependent)
        self.reset()

    def reset(self, gear: int = 1) -> None:
        self._check_gear(gear)
        self.gear = gear
        self.pending_gear: Optional[int] = None
        self.shift_duration_s = self._p.shift_duration_s
        self._active_duration = self.shift_duration_s     # latched when a shift starts
        self._shift_elapsed = 0.0
        self.time_since_last_shift_s = math.inf   # no shift has happened yet
        self.shift_count = 0
        self.upshift_count = 0
        self.downshift_count = 0

    # ------------------------------------------------------------------ ratios
    @staticmethod
    def _check_gear(gear: int) -> None:
        if isinstance(gear, bool) or not isinstance(gear, int) or not 1 <= gear <= NUM_GEARS:
            raise ValueError(f"gear must be an integer in 1..{NUM_GEARS}, got {gear!r}")

    def gear_ratio(self, gear: int) -> float:
        self._check_gear(gear)
        return self._p.gear_ratios[gear - 1]

    def total_ratio(self, gear: int) -> float:
        """Gear ratio multiplied by the final drive ratio."""
        return self.gear_ratio(gear) * self._p.final_drive_ratio

    def effective_total_ratio(self) -> float:
        """Overall ratio now, blended between old and new gear while shifting."""
        if self.pending_gear is None:
            return self.total_ratio(self.gear)
        old, new = self.total_ratio(self.gear), self.total_ratio(self.pending_gear)
        return old + (new - old) * self.shift_progress

    # ------------------------------------------------------------------ shift state
    @property
    def shifting(self) -> bool:
        return self.pending_gear is not None

    @property
    def shift_progress(self) -> float:
        """0..1 progress of the shift in progress (0 when not shifting)."""
        if self.pending_gear is None or self._active_duration <= 0:
            return 0.0
        return min(1.0, self._shift_elapsed / self._active_duration)

    @property
    def torque_factor(self) -> float:
        """Fraction of engine torque transmitted to the wheels right now."""
        return self._p.shift_torque_factor if self.shifting else 1.0

    def can_shift(self, bypass_cooldown: bool = False) -> bool:
        if self.shifting:
            return False
        return bypass_cooldown or self.time_since_last_shift_s >= self._p.min_time_between_shifts_s

    def request_shift(self, target_gear: int, bypass_cooldown: bool = False) -> bool:
        """Start a shift to ``target_gear``.

        Returns False (without changing anything) if a shift is already in progress, the
        minimum time since the previous shift has not elapsed, or the target is the gear
        already engaged. Raises ``ValueError`` for an invalid gear number.
        """
        self._check_gear(target_gear)
        if target_gear == self.gear or not self.can_shift(bypass_cooldown):
            return False
        if target_gear > self.gear:
            self.upshift_count += 1
        else:
            self.downshift_count += 1
        self.shift_count += 1
        self.time_since_last_shift_s = 0.0
        if self.shift_duration_s <= 0:
            self.gear = target_gear
        else:
            self._active_duration = self.shift_duration_s
            self.pending_gear = target_gear
            self._shift_elapsed = 0.0
        return True

    def update(self, dt: float) -> None:
        """Advance the shift timers by ``dt`` seconds."""
        self.time_since_last_shift_s += dt
        if self.pending_gear is not None:
            self._shift_elapsed += dt
            if self._shift_elapsed >= self._active_duration:
                self.gear = self.pending_gear
                self.pending_gear = None
                self._shift_elapsed = 0.0
