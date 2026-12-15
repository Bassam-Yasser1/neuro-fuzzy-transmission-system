"""Speed-unit handling: everything is simulated in km/h; conversion happens only for display."""
from __future__ import annotations

from src.utils.config import SPEED_UNITS

KMH_PER_MPH = 1.609344

UNIT_LABELS = {"kmh": "km/h", "mph": "mph"}


def kmh_to_unit(speed_kmh: float, unit: str) -> float:
    if unit not in SPEED_UNITS:
        raise ValueError(f"unknown speed unit {unit!r}; expected one of {SPEED_UNITS}")
    return speed_kmh / KMH_PER_MPH if unit == "mph" else speed_kmh


def unit_label(unit: str) -> str:
    if unit not in SPEED_UNITS:
        raise ValueError(f"unknown speed unit {unit!r}; expected one of {SPEED_UNITS}")
    return UNIT_LABELS[unit]


def format_speed(speed_kmh: float, unit: str, decimals: int = 0) -> str:
    return f"{kmh_to_unit(speed_kmh, unit):.{decimals}f} {unit_label(unit)}"


def format_distance(distance_m: float, unit: str) -> str:
    """Distance in km (or miles when the speed unit is mph)."""
    if unit == "mph":
        return f"{distance_m / 1000.0 / KMH_PER_MPH:.2f} mi"
    return f"{distance_m / 1000.0:.2f} km"


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(round(seconds)), 60)
    return f"{m:02d}:{s:02d}"
