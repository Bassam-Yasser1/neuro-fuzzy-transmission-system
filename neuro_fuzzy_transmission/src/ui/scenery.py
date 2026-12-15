"""Side-view world renderer: sky, parallax scenery per environment, the road with its real
gradient profile, lane markings and the sedan.

The camera is fixed on the car: the road and scenery scroll with the distance travelled.  The
road's screen height follows the elevation integrated from the road's gradient profile, so slopes
are visible (and the car tilts with them).  All geometry is procedural; no image assets are needed.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import pygame

from src.ui import car as car_sprite
from src.ui import theme as T

PX_PER_M = 44.0                 # horizontal and vertical scale
CAR_X_FRAC = 0.40               # car position across the view
ROAD_H = 74                     # thickness of the road band (px)
PERIOD = 2560                   # repeat length of the parallax layers (px) - two canvas widths

SKY = {
    "city": ((150, 190, 230), (222, 232, 240)),
    "highway": ((96, 160, 232), (205, 228, 248)),
    "mountain": ((70, 120, 200), (190, 215, 240)),
}
GROUND = {"city": (72, 74, 70), "highway": (88, 120, 66), "mountain": (96, 84, 70)}
ASPHALT = {"city": (54, 57, 62), "highway": (62, 64, 70), "mountain": (58, 56, 58)}


class WorldView:
    def __init__(self, rect: pygame.Rect, road, environment: str, seed: int = 0) -> None:
        self.rect = pygame.Rect(rect)
        self.road = road
        self.env = environment if environment in SKY else "city"
        self.ground_y = self.rect.bottom - 118
        self.horizon_y = self.ground_y - 190
        self.car_sx = self.rect.x + int(self.rect.w * CAR_X_FRAC)
        self._elev: List[float] = [0.0]           # elevation (m) at 1 m steps
        self._rng = random.Random(f"scenery:{self.env}:{seed}")
        top, bottom = SKY[self.env]
        self._sky = T.vertical_gradient((self.rect.w, self.horizon_y - self.rect.y + 40), top, bottom)
        self._clouds = [(self._rng.uniform(0, PERIOD), self._rng.uniform(20, 120), self._rng.uniform(50, 120))
                        for _ in range(7)]
        self._far = self._make_far()
        self._mid = self._make_mid()
        # The parallax layers never change: render each once into a PERIOD-wide transparent strip.
        self._far_strip = self._render_strip(self._far, self.horizon_y + 30, 360)
        self._mid_strip = self._render_strip(self._mid, self.ground_y - 6, 260)
        self.wheel_angle = 0.0

    # ------------------------------------------------------------------ elevation
    def _extend(self, x_m: float) -> None:
        need = int(x_m) + 3
        while len(self._elev) < need:
            i = len(self._elev)                                    # elevation at x = i metres
            g = math.radians(self.road.gradient_deg_at(float(i - 1)))
            self._elev.append(self._elev[-1] + math.tan(g))

    def elevation(self, x_m: float) -> float:
        x = max(0.0, x_m)
        self._extend(x)
        i = int(x)
        t = x - i
        return self._elev[i] + (self._elev[i + 1] - self._elev[i]) * t

    def gradient_deg(self, x_m: float) -> float:
        return self.road.gradient_deg_at(max(0.0, x_m))

    # ------------------------------------------------------------------ layers
    def _make_far(self) -> List[Dict]:
        rng, out = self._rng, []
        if self.env == "city":
            x = 0.0
            while x < PERIOD:
                w, h = rng.uniform(40, 110), rng.uniform(60, 220)
                out.append({"kind": "tower", "x": x, "w": w, "h": h, "shade": rng.uniform(0.75, 1.0)})
                x += w + rng.uniform(4, 30)
        elif self.env == "highway":
            x = 0.0
            while x < PERIOD:
                w, h = rng.uniform(300, 700), rng.uniform(30, 80)
                out.append({"kind": "hill", "x": x, "w": w, "h": h, "shade": rng.uniform(0.85, 1.05)})
                x += w * rng.uniform(0.5, 0.8)
        else:
            x = 0.0
            while x < PERIOD:
                w, h = rng.uniform(260, 520), rng.uniform(180, 320)
                out.append({"kind": "peak", "x": x, "w": w, "h": h, "snow": rng.uniform(0.2, 0.35)})
                x += w * rng.uniform(0.55, 0.85)
        return out

    def _make_mid(self) -> List[Dict]:
        rng, out = self._rng, []
        if self.env == "city":
            x = 0.0
            palette = [(150, 120, 110), (130, 140, 150), (170, 150, 120), (110, 115, 130), (160, 130, 140)]
            while x < PERIOD:
                w, h = rng.uniform(70, 150), rng.uniform(90, 200)
                out.append({"kind": "building", "x": x, "w": w, "h": h, "color": rng.choice(palette),
                            "floors": int(h // 22), "cols": int(w // 24)})
                x += w + rng.uniform(6, 40)
        elif self.env == "highway":
            x = 0.0
            while x < PERIOD:
                out.append({"kind": "tree", "x": x, "h": rng.uniform(50, 100), "round": rng.random() < 0.7})
                x += rng.uniform(40, 140)
        else:
            x = 0.0
            while x < PERIOD:
                out.append({"kind": "ridge", "x": x, "w": rng.uniform(120, 260), "h": rng.uniform(70, 150)})
                x += rng.uniform(70, 160)
        return out

    # ------------------------------------------------------------------ drawing helpers
    def _sx(self, x_m: float, cam_x: float) -> float:
        return self.car_sx + (x_m - cam_x) * PX_PER_M

    def _sy(self, h_m: float, cam_h: float) -> float:
        return self.ground_y - (h_m - cam_h) * PX_PER_M

    def _render_strip(self, objs: List[Dict], base_y: int, height: int) -> pygame.Surface:
        """Draw a layer once into a transparent strip of width PERIOD (objects may wrap around)."""
        strip = pygame.Surface((PERIOD, height), pygame.SRCALPHA)
        local_base = height - 4
        for dx in (-PERIOD, 0, PERIOD):           # draw wrapped copies so the seam is continuous
            self._draw_objects(strip, objs, dx, local_base, (-900, PERIOD + 900))
        return strip

    def _blit_strip(self, surface: pygame.Surface, strip: pygame.Surface, distance_m: float, factor: float,
                    base_y: int) -> None:
        off = (distance_m * PX_PER_M * factor) % PERIOD
        top = base_y - (strip.get_height() - 4)
        for k in (-1, 0, 1):
            x = self.rect.x - off + k * PERIOD
            if x < self.rect.right and x + PERIOD > self.rect.x:
                surface.blit(strip, (int(x), top))

    def _draw_objects(self, surface: pygame.Surface, objs: List[Dict], dx: float, base_y: int,
                      x_range: Tuple[float, float]) -> None:
        for o in objs:
            x = dx + o["x"]
            if x > x_range[1] or x < x_range[0]:
                continue
            kind = o["kind"]
            if kind == "tower":
                c = T.shade((96, 112, 140), o["shade"])
                r = pygame.Rect(int(x), int(base_y - o["h"]), int(o["w"]), int(o["h"]) + 2)
                pygame.draw.rect(surface, c, r)
                for wy in range(r.y + 10, r.bottom - 6, 14):
                    for wx in range(r.x + 6, r.right - 6, 12):
                        if (wx * 7 + wy * 13) % 5 < 2:
                            pygame.draw.rect(surface, (230, 225, 170), (wx, wy, 4, 6))
            elif kind == "hill":
                c = T.shade((110, 150, 90), o["shade"])
                pygame.draw.ellipse(surface, c, pygame.Rect(int(x), int(base_y - o["h"]), int(o["w"]), int(o["h"] * 2)))
            elif kind == "peak":
                w, h = o["w"], o["h"]
                pts = [(x, base_y), (x + w * 0.5, base_y - h), (x + w, base_y)]
                pygame.draw.polygon(surface, (96, 104, 128), pts)
                s = o["snow"]
                cap = [(x + w * 0.5, base_y - h), (x + w * (0.5 - s * 0.5), base_y - h * (1 - s)),
                       (x + w * (0.5 + s * 0.5), base_y - h * (1 - s))]
                pygame.draw.polygon(surface, (235, 240, 248), cap)
            elif kind == "building":
                r = pygame.Rect(int(x), int(base_y - o["h"]), int(o["w"]), int(o["h"]) + 2)
                pygame.draw.rect(surface, o["color"], r)
                pygame.draw.rect(surface, T.shade(o["color"], 0.7), r, 2)
                for fy in range(o["floors"]):
                    for cx in range(o["cols"]):
                        wx = r.x + 8 + cx * 24
                        wy = r.y + 8 + fy * 22
                        if wx + 12 < r.right and wy + 12 < r.bottom:
                            lit = (wx * 3 + fy * 5) % 4 == 0
                            pygame.draw.rect(surface, (250, 240, 190) if lit else (70, 90, 120), (wx, wy, 12, 12))
            elif kind == "tree":
                h = o["h"]
                pygame.draw.rect(surface, (90, 62, 40), (int(x) - 3, int(base_y - h * 0.45), 7, int(h * 0.45)))
                if o["round"]:
                    pygame.draw.circle(surface, (56, 120, 60), (int(x), int(base_y - h * 0.65)), int(h * 0.38))
                    pygame.draw.circle(surface, (80, 150, 76), (int(x) - 6, int(base_y - h * 0.72)), int(h * 0.24))
                else:
                    for lvl in range(3):
                        top = base_y - h + lvl * h * 0.22
                        half = h * (0.18 + 0.1 * lvl)
                        pygame.draw.polygon(surface, (40, 100, 60), [(x, top), (x - half, top + h * 0.35), (x + half, top + h * 0.35)])
            elif kind == "ridge":
                w, h = o["w"], o["h"]
                pygame.draw.polygon(surface, (62, 92, 72), [(x, base_y), (x + w * 0.5, base_y - h), (x + w, base_y)])

    def _road_points(self, distance_m: float, cam_h: float) -> List[Tuple[float, float]]:
        x0 = distance_m - self.car_sx / PX_PER_M - 2.0
        x1 = distance_m + (self.rect.right - self.car_sx) / PX_PER_M + 2.0
        pts = []
        x = math.floor(x0)
        while x <= x1:
            pts.append((self._sx(x, distance_m), self._sy(self.elevation(x), cam_h)))
            x += 1.0
        return pts

    def _draw_dashes(self, surface, distance_m, cam_h, y_off, period_m, dash_m, color, width) -> None:
        x0 = distance_m - self.car_sx / PX_PER_M - period_m
        x1 = distance_m + (self.rect.right - self.car_sx) / PX_PER_M + period_m
        k = math.floor(x0 / period_m)
        while k * period_m < x1:
            a = k * period_m
            b = a + dash_m
            p1 = (self._sx(a, distance_m), self._sy(self.elevation(a), cam_h) + y_off)
            p2 = (self._sx(b, distance_m), self._sy(self.elevation(b), cam_h) + y_off)
            pygame.draw.line(surface, color, p1, p2, width)
            k += 1

    def _draw_near_objects(self, surface, distance_m, cam_h) -> None:
        """Objects standing on the road's far edge (their base follows the road elevation)."""
        spacing = {"city": 28.0, "highway": 60.0, "mountain": 24.0}[self.env]
        x0 = distance_m - self.car_sx / PX_PER_M - spacing
        x1 = distance_m + (self.rect.right - self.car_sx) / PX_PER_M + spacing
        i = math.floor(x0 / spacing)
        while i * spacing < x1:
            x = i * spacing + 3.0
            if x >= 0:
                sx = self._sx(x, distance_m)
                sy = self._sy(self.elevation(x), cam_h)
                h = hash((self.env, i)) & 0xFFFF
                if self.env == "city":
                    if i % 2 == 0:       # streetlight
                        pygame.draw.line(surface, (70, 74, 80), (sx, sy), (sx, sy - 120), 4)
                        pygame.draw.line(surface, (70, 74, 80), (sx, sy - 120), (sx + 34, sy - 126), 4)
                        pygame.draw.rect(surface, (255, 240, 170), (sx + 28, sy - 132, 14, 7), border_radius=3)
                    else:                # sign
                        c = [(40, 120, 200), (30, 140, 70), (220, 60, 40)][h % 3]
                        pygame.draw.line(surface, (120, 124, 130), (sx, sy), (sx, sy - 62), 3)
                        pygame.draw.rect(surface, c, (sx - 16, sy - 92, 32, 30), border_radius=4)
                        pygame.draw.rect(surface, T.WHITE, (sx - 16, sy - 92, 32, 30), 2, border_radius=4)
                elif self.env == "highway":
                    if i % 3 == 0:       # km marker / sign
                        pygame.draw.line(surface, (120, 124, 130), (sx, sy), (sx, sy - 70), 4)
                        pygame.draw.rect(surface, (30, 110, 60), (sx - 36, sy - 104, 72, 34), border_radius=3)
                        T.draw_text(surface, f"{(i * 6) % 400 + 12} km", (sx, sy - 87), 15, T.WHITE, anchor="center", bold=True)
                    else:                # lamp post
                        pygame.draw.line(surface, (80, 84, 90), (sx, sy), (sx, sy - 140), 4)
                        pygame.draw.line(surface, (80, 84, 90), (sx, sy - 140), (sx + 40, sy - 146), 4)
                        pygame.draw.rect(surface, (255, 240, 170), (sx + 34, sy - 152, 14, 7), border_radius=3)
                else:
                    if h % 4 == 0:       # rock
                        pygame.draw.polygon(surface, (110, 104, 100), [(sx - 18, sy), (sx - 8, sy - 20), (sx + 10, sy - 14), (sx + 20, sy)])
                    else:                # pine tree
                        th = 70 + (h % 50)
                        pygame.draw.rect(surface, (80, 56, 36), (sx - 4, sy - th * 0.4, 8, th * 0.4))
                        for lvl in range(3):
                            top = sy - th + lvl * th * 0.22
                            half = th * (0.2 + 0.11 * lvl)
                            pygame.draw.polygon(surface, (36, 92, 56), [(sx, top), (sx - half, top + th * 0.36), (sx + half, top + th * 0.36)])
            i += 1

    # ------------------------------------------------------------------ main draw
    def draw(self, surface: pygame.Surface, distance_m: float, speed_mps: float, brake_on: bool,
             lights_on: bool, dt: float = 0.0, wheel_radius_m: float = 0.29) -> None:
        r = self.rect
        prev_clip = surface.get_clip()
        surface.set_clip(r)
        cam_h = self.elevation(distance_m)
        # sky + clouds
        surface.blit(self._sky, (r.x, r.y))
        pygame.draw.rect(surface, SKY[self.env][1], pygame.Rect(r.x, self.horizon_y + 40, r.w, r.bottom - self.horizon_y - 40))
        off = (distance_m * PX_PER_M * 0.04) % PERIOD
        for cx, cy, cw in self._clouds:
            for k in (-1, 0, 1):
                x = r.x + cx - off + k * PERIOD
                if -200 < x < r.right + 200:
                    pygame.draw.ellipse(surface, (250, 252, 255), pygame.Rect(int(x), int(r.y + cy), int(cw), int(cw * 0.38)))
                    pygame.draw.ellipse(surface, (250, 252, 255), pygame.Rect(int(x + cw * 0.3), int(r.y + cy - cw * 0.14), int(cw * 0.5), int(cw * 0.4)))
        # distant and middle scenery (fixed horizon, parallax)
        self._blit_strip(surface, self._far_strip, distance_m, 0.12, self.horizon_y + 30)
        pygame.draw.rect(surface, T.shade(GROUND[self.env], 1.15), pygame.Rect(r.x, self.horizon_y + 30, r.w, r.bottom - self.horizon_y - 30))
        self._blit_strip(surface, self._mid_strip, distance_m, 0.35, self.ground_y - 6)
        # ground below the road
        pts = self._road_points(distance_m, cam_h)
        ground_poly = [(pts[0][0], r.bottom)] + pts + [(pts[-1][0], r.bottom)]
        pygame.draw.polygon(surface, GROUND[self.env], ground_poly)
        # roadside objects (stand on the road's far edge)
        self._draw_near_objects(surface, distance_m, cam_h)
        if self.env == "highway":          # guardrail along the far edge
            rail = [(x, y - 16) for x, y in pts]
            pygame.draw.lines(surface, (190, 194, 200), False, rail, 4)
            for x, y in pts[::3]:
                pygame.draw.line(surface, (120, 124, 130), (x, y - 16), (x, y), 3)
        # road band
        band = pts + [(x, y + ROAD_H) for x, y in reversed(pts)]
        pygame.draw.polygon(surface, ASPHALT[self.env], band)
        pygame.draw.lines(surface, T.shade(ASPHALT[self.env], 1.5), False, pts, 2)
        edge = [(x, y + 6) for x, y in pts]
        pygame.draw.lines(surface, (225, 225, 220), False, edge, 2)
        if self.env == "highway":
            self._draw_dashes(surface, distance_m, cam_h, ROAD_H * 0.36, 12.0, 4.0, (235, 235, 230), 3)
            self._draw_dashes(surface, distance_m, cam_h, ROAD_H * 0.68, 12.0, 4.0, (235, 235, 230), 3)
        else:
            self._draw_dashes(surface, distance_m, cam_h, ROAD_H * 0.5, 9.0, 3.0, (235, 235, 230), 3)
        kerb = [(x, y + ROAD_H) for x, y in pts]
        kerb_color = {"city": (190, 190, 185), "highway": (120, 122, 118), "mountain": (130, 118, 100)}[self.env]
        pygame.draw.lines(surface, kerb_color, False, kerb, 6)
        if self.env == "mountain":         # guard posts on the near (valley) side
            for x, y in pts[::4]:
                pygame.draw.rect(surface, (230, 230, 225), (x - 2, y + ROAD_H + 2, 5, 14))
        # car shadow + car
        self.wheel_angle = (self.wheel_angle + speed_mps * dt / max(0.05, wheel_radius_m)) % (2 * math.pi)
        grade = self.gradient_deg(distance_m)
        sprite = car_sprite.render_car(self.wheel_angle, brake_on, lights_on)
        shadow = pygame.Surface((car_sprite.CAR_W, 24), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 90), shadow.get_rect())
        shadow_r = shadow.get_rect(center=(self.car_sx, self.ground_y + 6))
        surface.blit(pygame.transform.rotate(shadow, grade), shadow_r)
        rotated = pygame.transform.rotate(sprite, grade)
        center_y = self.ground_y - car_sprite.car_center_offset() - 2
        surface.blit(rotated, rotated.get_rect(center=(self.car_sx, center_y)))
        surface.set_clip(prev_clip)
