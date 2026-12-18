"""Transmission safety layer: turns a fuzzy shift request into an allowed gear change.

``decide`` is pure with respect to shift timing; the caller reports the outcome with
``register`` (see :class:`HybridController`).  Checks, in order:

 1. Engine not running            -> hold (no shifting while OFF/STARTING)   [ignored]
 2. Standstill rule               -> below the standstill speed select 1st gear directly
                                     (safety rule, not a fuzzy decision; bypasses cooldown)
 3. Shift already in progress     -> repeated commands are ignored             [ignored]
 4. Gear bounds (1..5)            -> request at the first/last gear is ignored  [ignored]
 5. Projected RPM in target gear  -> downshift above max safe RPM rejected ("over_rev");
                                     upshift below the minimum post-shift RPM rejected
                                     ("low_post_shift_rpm")
 6. Throttle-off downshift pacing  -> a downshift requested with the throttle released (braking
                                     or coasting) is deferred while the projected RPM is above
                                     ``coast_downshift_max_rpm`` ("downshift_deferred", ignored,
                                     not rejected).  This paces the gradual 5-4-3-2-1 downshift
                                     while braking; kick-downs under throttle are not affected.
 7. Minimum time between shifts   -> reject ("cooldown")
 8. Reversal lockout (anti-hunting) -> an opposite-direction shift shortly after the last
                                     one is rejected ("reversal_lockout")

Shifts are always one gear at a time, except the standstill reset.

*Ignored* requests (engine not running, shift in progress, already at the first/last gear, a
deferred throttle-off downshift) are no-ops, not unsafe shifts: they are only counted in
``ignored_counts``.  *Rejected* requests
(over_rev, low_post_shift_rpm, cooldown, reversal_lockout, transmission_refused) are the
diagnostics the evaluation reports.  A request that stays rejected for the same reason on
consecutive steps is counted once (``rejected_counts``, ``history``); the per-step total is kept
in ``rejected_steps``.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Deque, Dict, Optional

from src.fuzzy.inference import ShiftRequest
from src.simulation.engine import IgnitionState
from src.simulation.transmission import wheel_rpm
from src.simulation.vehicle import VehicleState
from src.utils.config import NUM_GEARS, HybridConfig, VehicleConfig

# reasons
MAINTAIN = "maintain"
ENGINE_NOT_RUNNING = "engine_not_running"
SHIFT_IN_PROGRESS = "shift_in_progress"
GEAR_LIMIT = "gear_limit"
OVER_REV = "over_rev"
LOW_POST_SHIFT_RPM = "low_post_shift_rpm"
DOWNSHIFT_DEFERRED = "downshift_deferred"
COOLDOWN = "cooldown"
REVERSAL_LOCKOUT = "reversal_lockout"
ACCEPTED = "accepted"
STANDSTILL_RESET = "standstill_reset"
TRANSMISSION_REFUSED = "transmission_refused"

# another validation on the decision
@dataclass(frozen=True)
class ShiftDecision:
    time_s: float
    request: ShiftRequest
    score: Optional[float]
    current_gear: int
    target_gear: Optional[int]      # gear to shift to; None when no shift is to be started
    rejected: bool                  # a shift was requested but not allowed
    reason: str
    projected_rpm: Optional[float] = None
    bypass_cooldown: bool = False

    @property
    def shift(self) -> bool:
        """True if a gear change should be started."""
        return self.target_gear is not None and not self.rejected


class ShiftSafetyLayer:
    def __init__(self, vehicle_config: VehicleConfig, hybrid_config: HybridConfig) -> None:
        self._t = vehicle_config.transmission
        self._wheel_radius = vehicle_config.vehicle.wheel_radius_m
        self._max_rpm = vehicle_config.engine.max_safe_rpm
        self._lockout_s = hybrid_config.reversal_lockout_s
        self._history_size = hybrid_config.history_size
        self.reset()

    def reset(self) -> None:
        self._last_shift_time: Optional[float] = None
        self._last_direction = 0
        self.history: Deque[ShiftDecision] = deque(maxlen=self._history_size)
        self.accepted_up = 0
        self.accepted_down = 0
        self.standstill_resets = 0
        self.requested_up = 0
        self.requested_down = 0
        self.rejected_counts: Counter = Counter()   # episodes (edge-triggered)
        self.rejected_steps: Counter = Counter()    # physics steps
        self.ignored_counts: Counter = Counter()    # steps
        self._last_rejection: Optional[str] = None

    # ------------------------------------------------------------------ helpers
    def projected_rpm(self, state: VehicleState, gear: int) -> float:
        """Wheel-coupled engine RPM the car would have in ``gear`` at the current speed."""
        ratio = self._t.gear_ratios[gear - 1] * self._t.final_drive_ratio
        return wheel_rpm(state.speed_mps, self._wheel_radius) * ratio

    def _decision(self, state, request, score, target, rejected, reason, projected=None, bypass=False):
        return ShiftDecision(state.time_s, request, score, state.gear, target, rejected, reason,
                             projected, bypass)

    # ------------------------------------------------------------------ decision
    def decide(self, request: ShiftRequest, state: VehicleState,
               score: Optional[float] = None) -> ShiftDecision:
        request = ShiftRequest(request)
        hold = lambda reason: self._decision(state, request, score, None, False, reason)

        if state.ignition is not IgnitionState.RUNNING:
            return hold(ENGINE_NOT_RUNNING)
        if state.shifting:
            return hold(SHIFT_IN_PROGRESS)

        # Standstill rule: safety rule, independent of the fuzzy request.
        if state.speed_kmh < self._t.standstill_speed_kmh and state.gear != 1:
            return self._decision(state, request, score, 1, False, STANDSTILL_RESET,
                                  self.projected_rpm(state, 1), bypass=True)

        if request == ShiftRequest.MAINTAIN:
            return hold(MAINTAIN)

        target = state.gear + int(request)
        if not 1 <= target <= NUM_GEARS:
            return hold(GEAR_LIMIT)
        projected = self.projected_rpm(state, target)
        deny = lambda reason: self._decision(state, request, score, target, True, reason, projected)

        if request == ShiftRequest.DOWNSHIFT and projected > self._max_rpm:
            return deny(OVER_REV)
        if request == ShiftRequest.UPSHIFT and projected < self._t.min_post_shift_rpm:
            return deny(LOW_POST_SHIFT_RPM)
        if (request == ShiftRequest.DOWNSHIFT and state.throttle_effective_pct <= 0.0
                and projected > self._t.coast_downshift_max_rpm):
            # Braking / coasting: wait until the lower gear would run at a comfortable RPM.
            return self._decision(state, request, score, None, False, DOWNSHIFT_DEFERRED, projected)
        if (self._last_shift_time is not None
                and state.time_s - self._last_shift_time < self._t.min_time_between_shifts_s - 1e-9):
            return deny(COOLDOWN)
        if (self._last_direction not in (0, int(request)) and self._last_shift_time is not None
                and state.time_s - self._last_shift_time < self._lockout_s - 1e-9):
            return deny(REVERSAL_LOCKOUT)
        return self._decision(state, request, score, target, False, ACCEPTED, projected)

    # ------------------------------------------------------------------ bookkeeping
    def register(self, decision: ShiftDecision, applied: Optional[bool] = None) -> ShiftDecision:
        """Record a decision.  ``applied`` says whether the transmission started the shift
        (ignored unless the decision was a shift).  Returns the final decision."""
        if decision.request == ShiftRequest.UPSHIFT:
            self.requested_up += 1
        elif decision.request == ShiftRequest.DOWNSHIFT:
            self.requested_down += 1
        if decision.shift and applied is False:
            decision = replace(decision, rejected=True, reason=TRANSMISSION_REFUSED)
        if decision.shift:
            self._last_shift_time = decision.time_s
            if decision.reason == STANDSTILL_RESET:
                self._last_direction = 0
                self.standstill_resets += 1
            else:
                self._last_direction = int(decision.request)
                if decision.request == ShiftRequest.UPSHIFT:
                    self.accepted_up += 1
                else:
                    self.accepted_down += 1
        if decision.rejected:
            self.rejected_steps[decision.reason] += 1
            if decision.reason != self._last_rejection:
                self.rejected_counts[decision.reason] += 1
                self.history.append(decision)
            self._last_rejection = decision.reason
        else:
            self._last_rejection = None
            if decision.shift:
                self.history.append(decision)
            elif decision.request != ShiftRequest.MAINTAIN:
                self.ignored_counts[decision.reason] += 1
        return decision

    def stats(self) -> Dict[str, object]:
        return {
            "accepted_upshifts": self.accepted_up, "accepted_downshifts": self.accepted_down,
            "standstill_resets": self.standstill_resets,
            "requested_upshifts": self.requested_up, "requested_downshifts": self.requested_down,
            "rejected_total": sum(self.rejected_counts.values()),
            "rejected_by_reason": dict(self.rejected_counts),
            "rejected_steps": sum(self.rejected_steps.values()),
            "ignored_by_reason": dict(self.ignored_counts),
        }
