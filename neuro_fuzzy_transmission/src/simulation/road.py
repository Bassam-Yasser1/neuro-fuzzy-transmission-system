"""Road gradient profiles for the City, Highway and Mountain environments.

A road is an endless, deterministic sequence of segments. Each segment has a constant
gradient (degrees, positive = uphill); gradients blend smoothly across segment
boundaries so the signal fed to the physics and controllers is continuous.

Segments are generated lazily from a seeded random generator, so the same
(road name, seed) always yields the same profile, regardless of query order.
"""
from __future__ import annotations

import math
import random
from bisect import bisect_right
from dataclasses import dataclass

from src.utils.config import ROADS

MAX_GRADIENT_DEG = 10.0       # supported range is -10 .. +10 degrees
TRANSITION_M = 100.0          # smooth blend length centred on each segment boundary
FIRST_SEGMENT_MIN_M = 300.0   # every road starts on level ground


@dataclass(frozen=True)
class RoadProfileSpec:
    """Statistical description of a road's gradient profile."""

    length_range_m: tuple          # (min, max) segment length; min must be >= TRANSITION_M
    # (kind, probability weight, (min_abs_deg, max_abs_deg)); kind: 'level' | 'up' | 'down' | 'any'
    gradient_kinds: tuple
    avoid_repeating_kind: bool = False


ROAD_SPECS = {
    # Short segments that keep switching between mild uphill, level and downhill.
    "city": RoadProfileSpec(
        length_range_m=(120.0, 300.0),
        gradient_kinds=(("up", 0.35, (1.0, 4.0)), ("down", 0.35, (1.0, 4.0)), ("level", 0.30, (0.0, 0.3))),
        avoid_repeating_kind=True,
    ),
    # Longer, gentler sections, but still alternating uphill / level / downhill.
    "highway": RoadProfileSpec(
        length_range_m=(300.0, 800.0),
        gradient_kinds=(("up", 0.35, (1.0, 3.0)), ("down", 0.35, (1.0, 3.0)), ("level", 0.30, (0.0, 0.3))),
        avoid_repeating_kind=True,
    ),
    # Frequent alternation of steep uphill / level / downhill sections.
    "mountain": RoadProfileSpec(
        length_range_m=(150.0, 450.0),
        gradient_kinds=(("up", 0.40, (3.0, 9.0)), ("down", 0.35, (3.0, 9.0)), ("level", 0.25, (0.0, 0.5))),
        avoid_repeating_kind=True,
    ),
}


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


class Road:
    """Deterministic gradient profile selected by road name and seed."""

    def __init__(self, name: str, seed: int = 0) -> None:
        if name not in ROADS:
            raise ValueError(f"Unknown road {name!r}; expected one of {ROADS}")
        self.name = name
        self.seed = int(seed)
        self._spec = ROAD_SPECS[name]
        self._rng = random.Random(f"{name}:{self.seed}")   # str seeding is stable across runs
        self._starts = [0.0]            # start distance of each segment
        self._gradients = []            # constant gradient of each segment
        self._kinds = []
        self._append_segment(first=True)

    # ------------------------------------------------------------------ generation
    def _append_segment(self, first: bool = False) -> None:
        spec = self._spec
        lo, hi = spec.length_range_m
        length = self._rng.uniform(lo, hi)
        if first:
            kind, gradient = "level", 0.0
            length = max(length, FIRST_SEGMENT_MIN_M)
        else:
            kind, gradient = self._pick_gradient()
        self._gradients.append(gradient)
        self._kinds.append(kind)
        self._starts.append(self._starts[-1] + length)   # boundary at the end of this segment

    def _pick_gradient(self):
        spec = self._spec
        options = list(spec.gradient_kinds)
        if spec.avoid_repeating_kind and self._kinds:
            options = [o for o in options if o[0] != self._kinds[-1]] or options
        weights = [o[1] for o in options]
        kind, _, (g_lo, g_hi) = self._rng.choices(options, weights=weights, k=1)[0]
        magnitude = self._rng.uniform(g_lo, g_hi)
        if kind == "level":
            gradient = self._rng.uniform(-g_hi, g_hi) if g_hi > 0 else 0.0
        elif kind == "up":
            gradient = magnitude
        elif kind == "down":
            gradient = -magnitude
        else:  # 'any'
            gradient = magnitude if self._rng.random() < 0.5 else -magnitude
            kind = "up" if gradient > 0 else "down"
        return kind, max(-MAX_GRADIENT_DEG, min(MAX_GRADIENT_DEG, gradient))

    def _extend_to(self, distance_m: float) -> None:
        # _starts always holds one more boundary than there are finished segments; keep
        # generating until the segment containing distance_m AND its successor exist.
        while len(self._gradients) < 2 or self._starts[len(self._gradients) - 1] <= distance_m + 2 * TRANSITION_M:
            self._append_segment()

    # ------------------------------------------------------------------ queries
    def segment_at(self, distance_m: float):
        """Return (index, start_m, end_m, gradient_deg) of the segment containing the distance."""
        d = max(0.0, float(distance_m))
        self._extend_to(d)
        i = bisect_right(self._starts, d) - 1
        i = min(i, len(self._gradients) - 1)
        return i, self._starts[i], self._starts[i + 1], self._gradients[i]

    def gradient_deg_at(self, distance_m: float) -> float:
        """Road gradient in degrees at the given distance (positive = uphill)."""
        d = max(0.0, float(distance_m))
        self._extend_to(d)
        i, start, end, g = self.segment_at(d)
        half = TRANSITION_M / 2.0
        if i > 0 and d - start < half:
            t = _smoothstep((d - (start - half)) / TRANSITION_M)
            return self._gradients[i - 1] + (g - self._gradients[i - 1]) * t
        if end - d < half:
            t = _smoothstep((d - (end - half)) / TRANSITION_M)
            return g + (self._gradients[i + 1] - g) * t
        return g


class ConstantGradientRoad:
    """A road with one fixed gradient everywhere (used by tests and evaluation scenarios)."""

    name = "constant"

    def __init__(self, gradient_deg: float = 0.0) -> None:
        if not -MAX_GRADIENT_DEG <= gradient_deg <= MAX_GRADIENT_DEG:
            raise ValueError(f"gradient_deg must be within +/-{MAX_GRADIENT_DEG}")
        self.gradient_deg = float(gradient_deg)

    def gradient_deg_at(self, distance_m: float) -> float:  # noqa: ARG002 - distance unused
        return self.gradient_deg
