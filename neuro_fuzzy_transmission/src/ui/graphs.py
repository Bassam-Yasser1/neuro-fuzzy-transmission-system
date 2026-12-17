"""Results-screen graphs: matplotlib (Agg) renders the three time series into Pygame surfaces."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pygame

from src.evaluation.telemetry import SessionResult
from src.ui import theme as T
from src.ui.units import kmh_to_unit, unit_label
from src.utils.config import NUM_GEARS


def _hex(c: T.Color) -> str:
    return "#%02x%02x%02x" % c


def _figure_to_surface(fig) -> pygame.Surface:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return pygame.image.frombuffer(buf.tobytes(), (w, h), "RGBA")


def render_session_graphs(result: SessionResult, size: Tuple[int, int] = (400, 200), unit: str = "kmh",
                          max_safe_rpm: float = 6000.0) -> Dict[str, pygame.Surface]:
    """Return {"speed", "rpm", "gear"} surfaces of ``size`` pixels each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = result.column("time_s")
    series = {
        "speed": (kmh_to_unit(result.column("speed_kmh"), unit), f"Speed ({unit_label(unit)})", _hex(T.ACCENT)),
        "rpm": (result.column("engine_rpm"), "Engine RPM", _hex(T.AMBER)),
        "gear": (result.column("gear"), "Selected gear", _hex(T.GREEN)),
    }
    dpi = 100
    out: Dict[str, pygame.Surface] = {}
    for key, (y, title, color) in series.items():
        fig, ax = plt.subplots(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
        fig.patch.set_facecolor(_hex(T.PANEL))
        ax.set_facecolor(_hex((16, 20, 27)))
        if key == "gear":
            ax.step(t, y, where="post", color=color, linewidth=1.8)
            ax.set_yticks(list(range(1, NUM_GEARS + 1)))
            ax.set_ylim(0.5, NUM_GEARS + 0.5)
        else:
            ax.plot(t, y, color=color, linewidth=1.5)
            ax.set_ylim(bottom=0)
            if key == "rpm":
                ax.axhline(max_safe_rpm, color=_hex(T.RED), linestyle="--", linewidth=0.8)
        ax.set_title(title + " vs time", color=_hex(T.TEXT), fontsize=10)
        ax.set_xlabel("time (s)", color=_hex(T.MUTED), fontsize=8)
        ax.tick_params(colors=_hex(T.MUTED), labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(_hex(T.BORDER))
        ax.grid(alpha=0.25, color=_hex(T.BORDER))
        ax.set_xlim(0, max(float(t[-1]), 1.0) if len(t) else 1.0)
        fig.tight_layout(pad=0.8)
        out[key] = _figure_to_surface(fig)
        plt.close(fig)
    return out
