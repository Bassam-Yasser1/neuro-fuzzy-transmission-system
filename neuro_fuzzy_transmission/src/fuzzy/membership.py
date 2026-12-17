"""Membership functions (triangular / trapezoidal), vectorised with NumPy.

A trapezoid (a, b, c, d) rises on [a, b], is 1 on [b, c] and falls on [c, d].
A triangle (a, b, c) is the special case with a single peak at b.
Shoulders are supported: if a == b the left edge is vertical (degree 1 at x == a);
if c == d the right edge is vertical (degree 1 at x == d).
"""
from __future__ import annotations

from typing import Union

import numpy as np

from src.utils.config import MembershipSpec

ArrayLike = Union[float, np.ndarray]


def trapezoid(x: ArrayLike, a: float, b: float, c: float, d: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    # Rising edge: 1 at/after b. With a == b the edge is vertical, so x >= b gives 1.
    if b > a:
        rising = np.clip((x - a) / (b - a), 0.0, 1.0)
    else:
        rising = (x >= b).astype(float)
    # Falling edge: 1 at/before c. With c == d the edge is vertical, so x <= c gives 1.
    if d > c:
        falling = np.clip((d - x) / (d - c), 0.0, 1.0)
    else:
        falling = (x <= c).astype(float)
    return np.minimum(rising, falling)


def triangle(x: ArrayLike, a: float, b: float, c: float) -> np.ndarray:
    return trapezoid(x, a, b, b, c)


class MembershipFunction:
    """Callable built from a validated :class:`MembershipSpec`."""

    def __init__(self, spec: MembershipSpec) -> None:
        self.spec = spec
        self._p = tuple(float(p) for p in spec.params)

    def __call__(self, x: ArrayLike) -> np.ndarray:
        if self.spec.type == "triangle":
            return triangle(x, *self._p)
        return trapezoid(x, *self._p)

    def degree(self, x: float) -> float:
        """Scalar membership degree in [0, 1] (pure-Python fast path, same result as ``__call__``)."""
        a, b, c, d = self._p if len(self._p) == 4 else (self._p[0], self._p[1], self._p[1], self._p[2])
        x = float(x)
        if b > a:
            rising = min(max((x - a) / (b - a), 0.0), 1.0)
        else:
            rising = 1.0 if x >= b else 0.0
        if d > c:
            falling = min(max((d - x) / (d - c), 0.0), 1.0)
        else:
            falling = 1.0 if x <= c else 0.0
        return min(rising, falling)
