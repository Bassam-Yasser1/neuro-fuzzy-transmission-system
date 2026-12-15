"""Procedurally drawn side view of a generic four-door sedan (no image assets needed)."""
from __future__ import annotations

import math

import pygame

from src.ui import theme as T

CAR_W, CAR_H = 212, 84          # sprite size in pixels
GROUND_Y = 74                   # y of the tyre contact line inside the sprite
WHEEL_R = 17                    # tyre radius (px)
REAR_WHEEL_X, FRONT_WHEEL_X = 48, 166

BODY = (36, 94, 178)
BODY_DARK = (24, 62, 120)
BODY_LIGHT = (92, 150, 224)
GLASS = (120, 170, 200)
GLASS_DARK = (60, 95, 125)
TYRE = (26, 27, 30)
RIM = (176, 182, 190)
RIM_DARK = (110, 116, 124)


def _body_points():
    # Sedan silhouette, facing right.  (x, y) with y downwards, ground at GROUND_Y.
    return [
        (10, 64), (6, 52), (8, 42), (18, 38), (56, 34), (78, 18), (134, 16), (164, 34),
        (196, 38), (208, 46), (208, 60), (202, 66), (10, 66),
    ]


def draw_wheel(surface: pygame.Surface, center, radius: int, angle_rad: float) -> None:
    cx, cy = center
    pygame.draw.circle(surface, TYRE, (cx, cy), radius)
    pygame.draw.circle(surface, RIM, (cx, cy), int(radius * 0.62))
    pygame.draw.circle(surface, RIM_DARK, (cx, cy), int(radius * 0.62), width=2)
    for k in range(5):
        a = angle_rad + k * 2.0 * math.pi / 5.0
        x2 = cx + math.cos(a) * radius * 0.55
        y2 = cy + math.sin(a) * radius * 0.55
        pygame.draw.line(surface, RIM_DARK, (cx, cy), (x2, y2), 3)
    pygame.draw.circle(surface, (70, 74, 80), (cx, cy), max(2, int(radius * 0.18)))


def render_car(wheel_angle_rad: float, brake_on: bool, lights_on: bool) -> pygame.Surface:
    """Return a transparent sprite of the sedan (front to the right)."""
    s = pygame.Surface((CAR_W, CAR_H), pygame.SRCALPHA)
    # wheel arches (dark) behind the wheels
    for wx in (REAR_WHEEL_X, FRONT_WHEEL_X):
        pygame.draw.circle(s, BODY_DARK, (wx, GROUND_Y - WHEEL_R), WHEEL_R + 5)
    # body
    pts = _body_points()
    pygame.draw.polygon(s, BODY, pts)
    pygame.draw.aalines(s, BODY_DARK, True, pts)
    # lower sill / bumpers
    pygame.draw.rect(s, BODY_DARK, pygame.Rect(10, 58, 198, 8), border_radius=3)
    # roof highlight
    pygame.draw.line(s, BODY_LIGHT, (80, 19), (132, 17), 3)
    pygame.draw.line(s, BODY_LIGHT, (20, 40), (56, 36), 2)
    # glass: rear window, two side windows, windscreen
    glass = [(60, 35), (80, 21), (132, 19), (160, 35)]
    pygame.draw.polygon(s, GLASS, glass)
    pygame.draw.polygon(s, GLASS_DARK, glass, 2)
    pygame.draw.line(s, BODY_DARK, (106, 20), (106, 35), 3)          # B-pillar
    pygame.draw.line(s, (200, 225, 240), (66, 33), (76, 24), 2)      # reflection
    pygame.draw.line(s, (200, 225, 240), (140, 23), (156, 33), 2)
    # doors
    pygame.draw.line(s, BODY_DARK, (106, 36), (104, 58), 2)
    pygame.draw.line(s, BODY_DARK, (62, 36), (60, 58), 1)
    pygame.draw.rect(s, BODY_LIGHT, pygame.Rect(84, 42, 12, 3), border_radius=1)
    pygame.draw.rect(s, BODY_LIGHT, pygame.Rect(130, 42, 12, 3), border_radius=1)
    # mirror
    pygame.draw.rect(s, BODY_DARK, pygame.Rect(162, 32, 8, 5), border_radius=2)
    # headlight / tail light
    head = (255, 244, 200) if lights_on else (200, 200, 190)
    pygame.draw.polygon(s, head, [(194, 40), (207, 46), (207, 52), (194, 50)])
    tail = (255, 60, 60) if brake_on else ((200, 40, 40) if lights_on else (120, 30, 30))
    pygame.draw.polygon(s, tail, [(7, 44), (16, 41), (16, 50), (7, 52)])
    if brake_on:
        glow = pygame.Surface((40, 30), pygame.SRCALPHA)
        pygame.draw.ellipse(glow, (255, 40, 40, 90), glow.get_rect())
        s.blit(glow, (-18, 32))
    # exhaust
    pygame.draw.rect(s, (90, 90, 95), pygame.Rect(12, 62, 10, 4), border_radius=2)
    # wheels
    for wx in (REAR_WHEEL_X, FRONT_WHEEL_X):
        draw_wheel(s, (wx, GROUND_Y - WHEEL_R), WHEEL_R, wheel_angle_rad)
    return s


def car_center_offset() -> int:
    """Pixels from the sprite's centre down to its ground line."""
    return GROUND_Y - CAR_H // 2


__all__ = ["render_car", "car_center_offset", "CAR_W", "CAR_H", "WHEEL_R", "T"]
