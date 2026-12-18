"""Driving-screen instrument panel: gauges, gear, readouts, timer, ignition/End buttons, pedals.

Everything shown comes from the current :class:`VehicleState`, the latest controller output and
the session (timer, pause).  Speed is converted to the display unit here; the simulation stays in
km/h.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import pygame

from src.app.pedals import Pedal
from src.app.session import DrivingSession
from src.fuzzy.inference import ShiftRequest
from src.hybrid.controller import style_score
from src.simulation.engine import IgnitionState
from src.ui import theme as T
from src.ui.units import kmh_to_unit, unit_label, format_duration
from src.ui.widgets import Button
from src.utils.config import NUM_GEARS

GAUGE_START_DEG = 225.0      # math convention (counter-clockwise from +x), sweep clockwise
GAUGE_SWEEP_DEG = 270.0


def _arc_points(center, r_in: float, r_out: float, a0_deg: float, a1_deg: float, steps: int = 24):
    """Polygon covering the ring sector between two radii from a0 to a1 (degrees, math convention)."""
    cx, cy = center
    outer, inner = [], []
    for i in range(steps + 1):
        a = math.radians(a0_deg + (a1_deg - a0_deg) * i / steps)
        outer.append((cx + r_out * math.cos(a), cy - r_out * math.sin(a)))
        inner.append((cx + r_in * math.cos(a), cy - r_in * math.sin(a)))
    return outer + inner[::-1]


def _gauge_angle(value: float, vmin: float, vmax: float) -> float:
    frac = min(1.0, max(0.0, (value - vmin) / max(1e-9, vmax - vmin)))
    return GAUGE_START_DEG - frac * GAUGE_SWEEP_DEG


_FACE_CACHE: dict = {}


def gauge_face(radius: int, vmin: float, vmax: float, major: float, label_every: float, redline_from: Optional[float],
               label_scale: float, label_fmt: str) -> pygame.Surface:
    """Static part of a gauge (dial, redline, ticks, labels), rendered once and cached."""
    key = (radius, vmin, vmax, major, label_every, redline_from, label_scale, label_fmt)
    face = _FACE_CACHE.get(key)
    if face is not None:
        return face
    size = 2 * (radius + 10)
    face = pygame.Surface((size, size), pygame.SRCALPHA)
    center = (size // 2, size // 2)
    cx, cy = center
    angle = lambda v: _gauge_angle(v, vmin, vmax)
    pygame.draw.circle(face, (18, 22, 30), center, radius + 8)
    pygame.draw.circle(face, T.BORDER, center, radius + 8, width=2)
    pygame.draw.polygon(face, (30, 36, 48), _arc_points(center, radius - 14, radius, angle(vmin), angle(vmax), 48))
    if redline_from is not None and redline_from < vmax:
        pygame.draw.polygon(face, T.RED_DARK, _arc_points(center, radius - 14, radius, angle(redline_from), angle(vmax), 16))
    v = vmin
    while v <= vmax + 1e-9:
        a = math.radians(angle(v))
        is_label = abs((v - vmin) / label_every - round((v - vmin) / label_every)) < 1e-6
        r1 = radius - (16 if is_label else 10)
        color = T.TEXT if is_label else T.MUTED
        p1 = (cx + r1 * math.cos(a), cy - r1 * math.sin(a))
        p2 = (cx + radius * math.cos(a), cy - radius * math.sin(a))
        pygame.draw.line(face, color, p1, p2, 3 if is_label else 1)
        if is_label:
            lp = (cx + (radius - 32) * math.cos(a), cy - (radius - 32) * math.sin(a))
            T.draw_text(face, label_fmt.format(v * label_scale), (int(lp[0]), int(lp[1])), 15, T.TEXT, anchor="center", bold=True)
        v += major
    _FACE_CACHE[key] = face
    return face


def draw_gauge(surface: pygame.Surface, center: Tuple[int, int], radius: int, value: float, vmin: float, vmax: float,
               major: float, label_every: float, title: str, readout: str, needle_color: T.Color = T.ACCENT,
               redline_from: Optional[float] = None, label_scale: float = 1.0, label_fmt: str = "{:.0f}") -> None:
    cx, cy = center
    face = gauge_face(radius, vmin, vmax, major, label_every, redline_from, label_scale, label_fmt)
    surface.blit(face, face.get_rect(center=center))
    # needle
    a = math.radians(_gauge_angle(value, vmin, vmax))
    tip = (cx + (radius - 6) * math.cos(a), cy - (radius - 6) * math.sin(a))
    tail = (cx - 16 * math.cos(a), cy + 16 * math.sin(a))
    pygame.draw.line(surface, needle_color, tail, tip, 4)
    pygame.draw.circle(surface, (40, 46, 58), center, 12)
    pygame.draw.circle(surface, needle_color, center, 12, width=2)
    T.draw_text(surface, readout, (cx, cy + radius - 30), 24, T.TEXT, anchor="center", bold=True, mono=True)
    T.draw_text(surface, title, (cx, cy + radius - 8), 15, T.MUTED, anchor="center")


class PedalSlider:
    """Horizontal mouse slider bound to a :class:`Pedal` (drag right = press; release = spring back)."""

    def __init__(self, rect: pygame.Rect, pedal: Pedal, label: str, color: T.Color) -> None:
        self.rect = pygame.Rect(rect)
        self.pedal = pedal
        self.label = label
        self.color = color
        self.active = False

    def _pct(self, x: int) -> float:
        return 100.0 * min(1.0, max(0.0, (x - self.rect.x) / max(1, self.rect.w)))

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.inflate(16, 18).collidepoint(event.pos):
            self.active = True
            self.pedal.press(self._pct(event.pos[0]))
            return True
        if event.type == pygame.MOUSEMOTION and self.active:
            self.pedal.press(self._pct(event.pos[0]))
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.active:
            self.active = False
            self.pedal.release()
            return True
        return False

    def release(self) -> None:
        self.active = False
        self.pedal.release()

    def draw(self, surface: pygame.Surface) -> None:
        T.draw_text(surface, self.label, (self.rect.x, self.rect.y - 6), 16, T.TEXT, anchor="bottomleft", bold=True)
        T.draw_text(surface, f"{self.pedal.value:3.0f} %", (self.rect.right, self.rect.y - 6), 16, T.MUTED,
                    anchor="bottomright", mono=True)
        track = pygame.Rect(self.rect.x, self.rect.y, self.rect.w, self.rect.h)
        T.draw_bar(surface, track, self.pedal.fraction, self.color, back=(20, 24, 32), radius=self.rect.h // 2)
        kx = self.rect.x + int(self.rect.w * self.pedal.fraction)
        knob = pygame.Rect(0, 0, 18, self.rect.h + 10)
        knob.center = (kx, self.rect.centery)
        pygame.draw.rect(surface, T.WHITE if self.active else (210, 215, 222), knob, border_radius=6)
        pygame.draw.rect(surface, self.color, knob, width=2, border_radius=6)
        if self.pedal.value <= 0.0 and not self.active:
            T.draw_text(surface, "drag right  >>>", (self.rect.centerx + 10, self.rect.centery), 14, T.MUTED, anchor="center")


class Dashboard:
    def __init__(self, rect: pygame.Rect, session: DrivingSession) -> None:
        self.rect = pygame.Rect(rect)
        self.session = session
        r = self.rect
        self.ignition_button = Button(pygame.Rect(r.right - 350, r.y + 8, 160, 32), "IGNITION (I/O)", size=16)
        self.end_button = Button(pygame.Rect(r.right - 178, r.y + 8, 166, 32), "END SESSION", color=T.RED, size=16)
        self.speed_center = (r.x + 150, r.y + 160)
        self.rpm_center = (r.right - 150, r.y + 160)
        self.gauge_radius = 102
        self.accel_slider = PedalSlider(pygame.Rect(r.x + 310, r.bottom - 44, 290, 22), session.accelerator,
                                        "ACCELERATOR", T.GREEN)
        self.brake_slider = PedalSlider(pygame.Rect(r.x + 680, r.bottom - 44, 290, 22), session.brake,
                                        "BRAKE", T.RED)

    # ------------------------------------------------------------------ events
    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        """Returns "ignition" / "end" when a button is activated; pedal events are consumed silently."""
        if self.ignition_button.handle_event(event) and event.type == pygame.MOUSEBUTTONUP:
            return "ignition"
        if self.end_button.handle_event(event) and event.type == pygame.MOUSEBUTTONUP:
            return "end"
        if self.session.running:
            self.accel_slider.handle_event(event)
            self.brake_slider.handle_event(event)
        return None

    def release_pedals(self) -> None:
        self.accel_slider.release()
        self.brake_slider.release()

    # ------------------------------------------------------------------ drawing
    def draw(self, surface: pygame.Surface, unit: str) -> None:
        s = self.session
        st = s.state
        r = self.rect
        T.draw_panel(surface, r, fill=T.PANEL, border=T.BORDER, radius=0)
        pygame.draw.line(surface, T.BORDER, (r.x, r.y), (r.right, r.y), 2)
        self._draw_top_strip(surface)
        # gauges
        if unit == "mph":
            vmax, major, every = 150.0, 10.0, 30.0
        else:
            vmax, major, every = 240.0, 20.0, 40.0
        speed_disp = kmh_to_unit(st.speed_kmh, unit)
        draw_gauge(surface, self.speed_center, self.gauge_radius, speed_disp, 0.0, vmax, major, every, unit_label(unit),
                   f"{speed_disp:5.0f}", T.ACCENT)
        draw_gauge(surface, self.rpm_center, self.gauge_radius, st.engine_rpm, 0.0, 7000.0, 500.0, 1000.0, "RPM x1000",
                   f"{st.engine_rpm:5.0f}", T.AMBER, redline_from=s.cfg.engine.max_safe_rpm, label_scale=0.001)
        self._draw_center(surface, unit)
        self.accel_slider.draw(surface)
        self.brake_slider.draw(surface)

    def _draw_top_strip(self, surface: pygame.Surface) -> None:
        s, st, r = self.session, self.session.state, self.rect
        y = r.y + 24
        road = T.ROAD_LABELS[s.setup.road]
        T.draw_text(surface, road.upper(), (r.x + 16, y), 17, T.TEXT, anchor="midleft", bold=True)
        mode = s.active_mode                    # auto mode: the mode the neural network picked
        score = style_score(s.style) if s.controller.auto else None
        badge = pygame.Rect(r.x + 116, y - 13, 124, 26)
        if s.controller.auto:                   # Adaptive: purple ring around the picked mode
            pygame.draw.rect(surface, T.MODE_COLORS["auto"], badge.inflate(6, 6), border_radius=16)
        pygame.draw.rect(surface, T.MODE_COLORS[mode], badge, border_radius=13)
        T.draw_text(surface, T.mode_tag(mode, score).upper(), badge.center, 15, T.BLACK, anchor="center", bold=True)
        if s.controller.auto:
            T.draw_text(surface, "ADAPTIVE", (badge.centerx, badge.bottom + 5), 11, T.MODE_COLORS["auto"],
                        anchor="midtop", bold=True)
        # timer
        T.draw_text(surface, "REMAINING", (r.x + 250, y - 1), 13, T.MUTED, anchor="midleft")
        T.draw_text(surface, format_duration(s.remaining_s), (r.x + 335, y), 22, T.TEXT, anchor="midleft", bold=True, mono=True)
        # ignition state pill
        ign = st.ignition
        color = {IgnitionState.OFF: T.RED, IgnitionState.STARTING: T.AMBER, IgnitionState.RUNNING: T.GREEN}[ign]
        label = f"ENGINE {ign.value}"
        pill_w = max(118, 26 + T.text_size(label, 13, bold=True)[0] + 14)   # fit the text ("ENGINE STARTING" is long)
        pill = pygame.Rect(0, y - 13, pill_w, 26)
        pill.right = self.ignition_button.rect.x - 12                        # grows to the left, never under the button
        pygame.draw.rect(surface, T.shade(color, 0.35), pill, border_radius=13)
        pygame.draw.rect(surface, color, pill, width=2, border_radius=13)
        pygame.draw.circle(surface, color, (pill.x + 14, pill.centery), 6)
        T.draw_text(surface, label, (pill.x + 26, pill.centery), 13, T.TEXT, anchor="midleft", bold=True)
        if s.paused:
            pr = pygame.Rect(r.x + 470, y - 13, 100, 26)
            pygame.draw.rect(surface, T.AMBER, pr, border_radius=13)
            T.draw_text(surface, "PAUSED", pr.center, 15, T.BLACK, anchor="center", bold=True)
        self.ignition_button.draw(surface)
        self.end_button.draw(surface)

    def _draw_center(self, surface: pygame.Surface, unit: str) -> None:
        s, st, r = self.session, self.session.state, self.rect
        out = s.last_output
        panel = pygame.Rect(r.x + 296, r.y + 50, 688, 168)
        T.draw_panel(surface, panel, fill=(20, 25, 33), border=T.BORDER, radius=12)
        # gear block
        gx, gy = panel.centerx, panel.y + 52
        T.draw_text(surface, "GEAR", (gx, panel.y + 12), 13, T.MUTED, anchor="center")
        T.draw_text(surface, str(st.gear), (gx, gy + 4), 60, T.TEXT, anchor="center", bold=True)
        if st.shifting and st.pending_gear is not None:
            arrow = "^" if st.pending_gear > st.gear else "v"
            T.draw_text(surface, f"{arrow} {st.pending_gear}", (gx + 46, gy + 2), 22, T.AMBER, anchor="center", bold=True)
        for i, g in enumerate(range(1, NUM_GEARS + 1)):
            cell = pygame.Rect(gx - 73 + i * 30, panel.y + 94, 26, 22)
            active = g == st.gear
            pygame.draw.rect(surface, T.ACCENT if active else T.PANEL_LIGHT, cell, border_radius=5)
            T.draw_text(surface, str(g), cell.center, 15, T.BLACK if active else T.MUTED, anchor="center", bold=True)
        # left column: throttle / load / fuel
        lx, lw = panel.x + 16, 220
        rows = [
            ("THROTTLE", st.throttle_request_pct / 100.0, f"{st.throttle_request_pct:3.0f} % > engine {s.vehicle.engine_throttle_pct(st.throttle_request_pct):3.0f} %",
             T.GREEN),
            ("ENGINE LOAD", st.engine_load_pct / 100.0, f"{st.engine_load_pct:3.0f} %", T.AMBER),
            ("FUEL LEVEL", st.fuel_level_l / s.cfg.fuel.tank_capacity_l, f"{st.fuel_level_l:4.1f} L", T.BLUE),
        ]
        for i, (label, frac, text, color) in enumerate(rows):
            y = panel.y + 14 + i * 50
            T.draw_text(surface, label, (lx, y), 13, T.MUTED)
            T.draw_text(surface, text, (lx + lw, y), 14, T.TEXT, anchor="topright", mono=True)
            T.draw_bar(surface, pygame.Rect(lx, y + 20, lw, 12), frac, color)
        # right column: gradient, consumption, NN demand, fuzzy score
        rx, rw = panel.right - 16 - 220, 220
        grad = st.road_gradient_deg
        y = panel.y + 14
        T.draw_text(surface, "ROAD GRADIENT", (rx, y), 13, T.MUTED)
        T.draw_text(surface, f"{grad:+5.1f} deg", (rx + rw, y), 14, T.TEXT, anchor="topright", mono=True)
        # slope icon
        ix, iy = rx, y + 24
        ang = math.radians(max(-10.0, min(10.0, grad)) * 3.0)      # exaggerated for visibility
        pygame.draw.line(surface, T.MUTED, (ix, iy + 6), (ix + rw, iy + 6), 1)
        pygame.draw.line(surface, T.ACCENT, (ix + rw / 2 - 50 * math.cos(ang), iy + 6 + 50 * math.sin(ang)),
                         (ix + rw / 2 + 50 * math.cos(ang), iy + 6 - 50 * math.sin(ang)), 3)
        y = panel.y + 64
        cons = s.instantaneous_consumption()
        l100 = cons["l_per_100km"]
        T.draw_text(surface, "INSTANT. CONSUMPTION", (rx, y), 13, T.MUTED)
        T.draw_text(surface, f"{cons['l_per_h']:4.1f} L/h", (rx + rw, y), 14, T.TEXT, anchor="topright", mono=True)
        T.draw_text(surface, (f"{min(l100, 99.9):4.1f} L/100km" if l100 is not None else " --  L/100km"),
                    (rx + rw, y + 18), 14, T.TEXT, anchor="topright", mono=True)
        y = panel.y + 108
        demand = out.demand if out else 0.0
        nn = getattr(self.session.controller.estimator, "model", None) is not None
        T.draw_text(surface, "DRIVER DEMAND (NN est.)" if nn else "DRIVER DEMAND (pedals)", (rx, y), 13, T.MUTED)
        T.draw_text(surface, f"{demand:3.0f} %", (rx + rw, y), 14, T.TEXT, anchor="topright", mono=True)
        T.draw_bar(surface, pygame.Rect(rx, y + 18, rw, 10), demand / 100.0, T.PURPLE)
        # fuzzy shift score (-100..100) under the gear block
        score = out.score if out else 0.0
        bar = pygame.Rect(gx - 100, panel.bottom - 16, 200, 10)
        pygame.draw.rect(surface, T.PANEL_LIGHT, bar, border_radius=4)
        mid = bar.centerx
        if score >= 0:
            pygame.draw.rect(surface, T.GREEN, pygame.Rect(mid, bar.y, int(score / 100.0 * 100), bar.h), border_radius=3)
        else:
            w = int(-score / 100.0 * 100)
            pygame.draw.rect(surface, T.RED, pygame.Rect(mid - w, bar.y, w, bar.h), border_radius=3)
        for thr in (-20, 20):
            x = mid + thr
            pygame.draw.line(surface, T.TEXT, (x, bar.y - 3), (x, bar.bottom + 3), 1)
        pygame.draw.rect(surface, T.BORDER, bar, width=1, border_radius=4)
        req = out.request if out else ShiftRequest.MAINTAIN
        name = {ShiftRequest.UPSHIFT: "UPSHIFT", ShiftRequest.MAINTAIN: "MAINTAIN", ShiftRequest.DOWNSHIFT: "DOWNSHIFT"}[req]
        T.draw_text(surface, f"FUZZY SCORE {score:+4.0f}  ->  {name}", (gx, bar.y - 13), 12, T.MUTED, anchor="center")
