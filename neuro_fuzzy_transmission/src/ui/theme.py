"""Colours, fonts and small drawing helpers shared by every screen (dark automotive theme)."""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import pygame

Color = Tuple[int, int, int]

# Layout is designed for a fixed 1280 x 720 canvas that the app scales to the window.
CANVAS_W, CANVAS_H = 1280, 720

BG = (14, 18, 24)
PANEL = (26, 33, 43)
PANEL_LIGHT = (36, 45, 58)
BORDER = (56, 68, 86)
TEXT = (232, 237, 242)
MUTED = (139, 152, 168)
ACCENT = (47, 211, 230)         # cyan: needles / highlights
AMBER = (255, 176, 0)
RED = (224, 59, 59)
RED_DARK = (150, 30, 30)
GREEN = (60, 207, 106)
BLUE = (79, 140, 255)
PURPLE = (175, 120, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

MODE_COLORS = {"eco": GREEN, "normal": BLUE, "sport": RED, "auto": PURPLE}
ROAD_LABELS = {"city": "City", "highway": "Highway", "mountain": "Mountain"}
MODE_LABELS = {"eco": "Eco", "normal": "Normal", "sport": "Sport", "auto": "Adaptive"}   # auto: the driver's NN

_FONT_FAMILIES = "bahnschrift,segoeui,verdana,arial"
_MONO_FAMILIES = "consolas,couriernew,monospace"


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
    """Cached system font (falls back to pygame's bundled font when none is available)."""
    if not pygame.font.get_init():
        pygame.font.init()
    try:
        f = pygame.font.SysFont(_MONO_FAMILIES if mono else _FONT_FAMILIES, size, bold=bold)
    except Exception:  # pragma: no cover - depends on the machine's fonts
        f = None
    if f is None:
        f = pygame.font.Font(None, int(size * 1.25))
        f.set_bold(bold)
    return f


def lerp_color(a: Color, b: Color, t: float) -> Color:
    t = min(1.0, max(0.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def shade(color: Color, factor: float) -> Color:
    """Darken (< 1) or lighten (> 1) a colour."""
    return tuple(min(255, max(0, int(c * factor))) for c in color)  # type: ignore[return-value]


_TEXT_CACHE: "OrderedDict[tuple, pygame.Surface]" = OrderedDict()
_TEXT_CACHE_MAX = 1500


def render_text(text: str, size: int = 18, color: Color = TEXT, bold: bool = False, mono: bool = False) -> pygame.Surface:
    """Rendered text surface, cached (labels repeat every frame; readouts churn through the LRU)."""
    key = (text, size, color, bold, mono)
    img = _TEXT_CACHE.get(key)
    if img is None:
        img = font(size, bold, mono).render(text, True, color)
        _TEXT_CACHE[key] = img
        if len(_TEXT_CACHE) > _TEXT_CACHE_MAX:
            _TEXT_CACHE.popitem(last=False)
    else:
        _TEXT_CACHE.move_to_end(key)
    return img


def draw_text(surface: pygame.Surface, text: str, pos: Tuple[int, int], size: int = 18, color: Color = TEXT,
              anchor: str = "topleft", bold: bool = False, mono: bool = False) -> pygame.Rect:
    img = render_text(text, size, color, bold, mono)
    rect = img.get_rect(**{anchor: pos})
    surface.blit(img, rect)
    return rect


def text_size(text: str, size: int = 18, bold: bool = False, mono: bool = False) -> Tuple[int, int]:
    return font(size, bold, mono).size(text)


def draw_wrapped_text(surface: pygame.Surface, text: str, pos: Tuple[int, int], max_width: int, size: int = 18,
                      color: Color = TEXT, bold: bool = False, line_gap: int = 2) -> int:
    """Draw ``text`` word-wrapped to ``max_width`` starting at top-left ``pos``; return the y below it."""
    x, y = pos
    line = ""
    for word in text.split():
        trial = f"{line} {word}" if line else word
        if line and text_size(trial, size, bold)[0] > max_width:
            draw_text(surface, line, (x, y), size, color, bold=bold)
            y += text_size(line, size, bold)[1] + line_gap
            line = word
        else:
            line = trial
    if line:
        draw_text(surface, line, (x, y), size, color, bold=bold)
        y += text_size(line, size, bold)[1] + line_gap
    return y


def draw_panel(surface: pygame.Surface, rect: pygame.Rect, fill: Color = PANEL, border: Optional[Color] = BORDER,
               radius: int = 10, width: int = 1) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=width, border_radius=radius)


def draw_bar(surface: pygame.Surface, rect: pygame.Rect, fraction: float, color: Color, back: Color = PANEL_LIGHT,
             radius: int = 4) -> None:
    fraction = min(1.0, max(0.0, fraction))
    pygame.draw.rect(surface, back, rect, border_radius=radius)
    if fraction > 0:
        inner = pygame.Rect(rect.x, rect.y, max(1, int(rect.w * fraction)), rect.h)
        pygame.draw.rect(surface, color, inner, border_radius=radius)
    pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=radius)


def vertical_gradient(size: Tuple[int, int], top: Color, bottom: Color) -> pygame.Surface:
    w, h = size
    surf = pygame.Surface((w, h))
    for y in range(h):
        pygame.draw.line(surf, lerp_color(top, bottom, y / max(1, h - 1)), (0, y), (w, y))
    return surf


def polygon_aa(surface: pygame.Surface, color: Color, points: Sequence[Tuple[float, float]]) -> None:
    """Filled polygon with an anti-aliased outline."""
    if len(points) < 3:
        return
    pygame.draw.polygon(surface, color, points)
    pygame.draw.aalines(surface, color, True, points)


# --------------------------------------------------------------------------- driving style (per-profile NN)
STYLE_CALM, STYLE_AGGRESSIVE = GREEN, RED


def style_label(style: Optional[float]) -> str:
    if style is None:
        return "Not learned yet"
    if style < 0.35:
        return "Calm"
    if style < 0.65:
        return "Balanced"
    return "Aggressive"


def mode_tag(mode: str, score: Optional[int] = None) -> str:
    """'Sport 72' (auto mode with a learned style score) or just 'Sport'."""
    return MODE_LABELS[mode] if score is None else f"{MODE_LABELS[mode]} {score}"


def style_color(style: Optional[float]) -> Color:
    if style is None:
        return MUTED
    s = min(max(style, 0.0), 1.0)
    return lerp_color(STYLE_CALM, AMBER, s * 2) if s < 0.5 else lerp_color(AMBER, STYLE_AGGRESSIVE, s * 2 - 1)


def draw_style_meter(surface: pygame.Surface, rect: pygame.Rect, style: Optional[float],
                     previous: Optional[float] = None) -> None:
    """Calm-to-aggressive gradient bar with a marker at ``style`` (and a faint one at ``previous``)."""
    steps = max(2, rect.w // 4)
    for i in range(steps):
        t = i / (steps - 1)
        x0 = rect.x + int(i * rect.w / steps)
        x1 = rect.x + int((i + 1) * rect.w / steps)
        pygame.draw.rect(surface, shade(style_color(t), 0.55), (x0, rect.y, x1 - x0, rect.h))
    pygame.draw.rect(surface, BORDER, rect, 1, border_radius=3)
    if previous is not None:
        px = rect.x + int(min(max(previous, 0.0), 1.0) * rect.w)
        pygame.draw.line(surface, MUTED, (px, rect.y - 2), (px, rect.bottom + 1), 2)
    if style is not None:
        x = rect.x + int(min(max(style, 0.0), 1.0) * rect.w)
        pygame.draw.rect(surface, WHITE, (x - 3, rect.y - 3, 6, rect.h + 6), border_radius=2)
