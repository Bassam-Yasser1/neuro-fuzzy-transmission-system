"""Application screens: main menu, pre-drive setup, settings and results.

Each scene gets the :class:`App` (window, settings, audio, scene switching) and implements
``enter / exit / handle_event / update / draw``.  Scenes draw onto the fixed 1280 x 720 canvas.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pygame

from src.app.session import DrivingSession, SessionSetup
from src.simulation.road import Road
from src.ui import theme as T
from src.ui.graphs import render_session_graphs
from src.ui.scenery import WorldView
from src.ui.units import format_distance, format_duration, format_speed
from src.ui.widgets import Button, Segmented, Slider, Stepper, Toggle
from src.utils.config import DRIVING_MODES, ROADS

ROAD_INFO = {
    "city": "Mostly level urban road, repeated stop-and-go. Buildings, streetlights, signs.",
    "highway": "Long level cruising sections, occasional mild gradients, high speeds.",
    "mountain": "Alternating uphill, level and downhill sections up to +/-10 degrees.",
}
MODE_INFO = {
    "eco": "Earlier upshifts, avoids high RPM (shift-score bias +15).",
    "normal": "Neutral fuzzy calibration (bias 0).",
    "sport": "Later upshifts, tolerates higher RPM (bias -15).",
}


class Scene:
    def __init__(self, app) -> None:
        self.app = app

    def enter(self, **kwargs) -> None: ...
    def exit(self) -> None: ...
    def handle_event(self, event: pygame.event.Event) -> None: ...
    def update(self, dt: float) -> None: ...
    def draw(self, surface: pygame.Surface) -> None: ...


# --------------------------------------------------------------------------- main menu
class MainMenuScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        cx = T.CANVAS_W // 2
        self.buttons = [
            Button(pygame.Rect(cx - 150, 352, 300, 54), "START DRIVING", color=T.ACCENT, text_color=T.BLACK, size=22,
                   on_click=lambda: app.switch("setup")),
            Button(pygame.Rect(cx - 150, 420, 300, 54), "SETTINGS", size=22,
                   on_click=lambda: app.switch("settings", return_to="menu")),
            Button(pygame.Rect(cx - 150, 488, 300, 54), "EXIT", color=T.RED_DARK, size=22, on_click=app.quit),
        ]
        self.world = WorldView(pygame.Rect(0, 0, T.CANVAS_W, T.CANVAS_H), Road("highway", 7), "highway", seed=7)
        self._distance = 0.0

    def handle_event(self, event: pygame.event.Event) -> None:
        for b in self.buttons:
            b.handle_event(event)

    def update(self, dt: float) -> None:
        self._distance += 22.0 * dt
        self._dt = dt

    def draw(self, surface: pygame.Surface) -> None:
        self.world.draw(surface, self._distance, 22.0, False, True, getattr(self, "_dt", 0.0))
        shade = pygame.Surface((T.CANVAS_W, T.CANVAS_H), pygame.SRCALPHA)
        shade.fill((10, 14, 20, 150))
        surface.blit(shade, (0, 0))
        cx = T.CANVAS_W // 2
        T.draw_text(surface, "NEURO-FUZZY", (cx, 120), 64, T.TEXT, anchor="center", bold=True)
        T.draw_text(surface, "AUTOMATIC TRANSMISSION SIMULATOR", (cx, 185), 30, T.ACCENT, anchor="center", bold=True)
        T.draw_text(surface, "Custom NumPy neural network estimates driver demand - a Mamdani fuzzy controller "
                    "decides the gear shifts", (cx, 238), 18, T.MUTED, anchor="center")
        T.draw_text(surface, "Nissan-inspired educational simulation with generic illustrative vehicle parameters",
                    (cx, 264), 16, T.MUTED, anchor="center")
        for b in self.buttons:
            b.draw(surface)
        est = self.app.hybrid_cfg.estimator_type
        note = ("Demand estimator: placeholder heuristic (Track B neural network pending)" if est == "heuristic"
                else "Demand estimator: trained neural network")
        T.draw_text(surface, note, (cx, T.CANVAS_H - 48), 15, T.AMBER if est == "heuristic" else T.GREEN, anchor="center")
        T.draw_text(surface, "Mouse: pedals and buttons   |   I / O: ignition on / off   |   Esc: pause",
                    (cx, T.CANVAS_H - 24), 15, T.MUTED, anchor="center")


# --------------------------------------------------------------------------- pre-drive setup
class SetupScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        self.panel = pygame.Rect(240, 90, 800, 560)
        x, w = self.panel.x + 40, self.panel.w - 80
        limits = app.config.app
        self.road = Segmented(pygame.Rect(x, 190, w, 48), [(r, T.ROAD_LABELS[r]) for r in ROADS], app.last_setup.road)
        self.mode = Segmented(pygame.Rect(x, 310, w, 48), [(m, T.MODE_LABELS[m]) for m in DRIVING_MODES],
                              app.last_setup.mode, colors=T.MODE_COLORS)
        self.duration = Stepper(pygame.Rect(x + 200, 430, w - 400, 48), app.last_setup.duration_min,
                                limits.session_min_minutes, limits.session_max_minutes, suffix=" min")
        self.back = Button(pygame.Rect(x, 570, 200, 50), "BACK", size=20, on_click=lambda: app.switch("menu"))
        self.start = Button(pygame.Rect(x + w - 240, 570, 240, 50), "START", color=T.GREEN, text_color=T.BLACK, size=22,
                            on_click=self._start)
        self.error: Optional[str] = None

    def enter(self, **kwargs) -> None:
        last = self.app.last_setup
        self.road.value, self.mode.value, self.duration.value = last.road, last.mode, last.duration_min
        self.error = None

    def _start(self) -> None:
        setup = SessionSetup(self.road.value, self.mode.value, int(self.duration.value), seed=self.app.next_seed())
        limits = self.app.config.app
        err = setup.validate(limits.session_min_minutes, limits.session_max_minutes)
        if err:
            self.error = err
            return
        self.app.last_setup = setup
        self.app.switch("driving", setup=setup)

    def handle_event(self, event: pygame.event.Event) -> None:
        for w in (self.road, self.mode, self.duration, self.back, self.start):
            w.handle_event(event)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.app.switch("menu")

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(T.BG)
        T.draw_panel(surface, self.panel, radius=16)
        T.draw_text(surface, "PRE-DRIVE SETUP", (self.panel.centerx, 125), 32, T.TEXT, anchor="center", bold=True)
        x = self.panel.x + 40
        T.draw_text(surface, "ROAD ENVIRONMENT", (x, 165), 16, T.MUTED, bold=True)
        self.road.draw(surface)
        T.draw_text(surface, ROAD_INFO[self.road.value], (x, 250), 15, T.MUTED)
        T.draw_text(surface, "DRIVING MODE (controller calibration preset)", (x, 285), 16, T.MUTED, bold=True)
        self.mode.draw(surface)
        T.draw_text(surface, MODE_INFO[self.mode.value], (x, 370), 15, T.MUTED)
        limits = self.app.config.app
        T.draw_text(surface, f"SESSION DURATION ({limits.session_min_minutes}-{limits.session_max_minutes} minutes; "
                    "End early anytime with the red End button)", (x, 405), 16, T.MUTED, bold=True)
        self.duration.draw(surface)
        T.draw_text(surface, "The session starts stationary in 1st gear with the ignition OFF. Press I or the "
                    "dashboard ignition button to start the engine.", (x, 500), 15, T.MUTED)
        T.draw_text(surface, "Accelerator and brake are two independent mouse sliders (spring-return on release).",
                    (x, 522), 15, T.MUTED)
        if self.error:
            T.draw_text(surface, self.error, (self.panel.centerx, 548), 16, T.RED, anchor="center", bold=True)
        self.back.draw(surface)
        self.start.draw(surface)


# --------------------------------------------------------------------------- settings
class SettingsScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        self.panel = pygame.Rect(290, 110, 700, 500)
        x, w = self.panel.x + 50, self.panel.w - 100
        user = app.config.user
        self.volume = Slider(pygame.Rect(x, 215, w, 24), 0, 100, user.audio_volume * 100, "AUDIO VOLUME",
                             on_change=self._volume, fmt=lambda v: f"{v:.0f} %")
        self.mute = Toggle(pygame.Rect(x, 265, w, 40), "Mute all audio", user.audio_muted, on_change=self._mute)
        self.fullscreen = Toggle(pygame.Rect(x, 325, w, 40), "Fullscreen (windowed when off)", user.fullscreen,
                                 on_change=self._fullscreen)
        self.unit = Segmented(pygame.Rect(x, 415, w, 46), [("kmh", "km/h"), ("mph", "mph")], user.speed_unit,
                              on_change=self._unit)
        self.back = Button(pygame.Rect(self.panel.centerx - 120, 535, 240, 50), "BACK (SAVE)", color=T.ACCENT,
                           text_color=T.BLACK, size=20, on_click=self._back)
        self.return_to = "menu"
        self.status: Optional[str] = None

    def enter(self, return_to: str = "menu", **kwargs) -> None:
        self.return_to = return_to
        user = self.app.config.user
        self.volume.value = user.audio_volume * 100
        self.mute.value, self.fullscreen.value, self.unit.value = user.audio_muted, user.fullscreen, user.speed_unit
        self.status = None

    def _volume(self, v: float) -> None:
        self.app.config.user.audio_volume = round(v / 100.0, 3)
        self.app.audio.apply_settings()

    def _mute(self, v: bool) -> None:
        self.app.config.user.audio_muted = v
        self.app.audio.apply_settings()

    def _fullscreen(self, v: bool) -> None:
        self.app.config.user.fullscreen = v
        self.app.apply_display_settings()

    def _unit(self, v: str) -> None:
        self.app.config.user.speed_unit = v

    def _back(self) -> None:
        try:
            self.app.save_settings()
        except Exception as exc:  # the UI must survive an unwritable config file
            self.status = f"Could not save settings: {exc}"
            return
        self.app.switch(self.return_to)

    def handle_event(self, event: pygame.event.Event) -> None:
        for w in (self.volume, self.mute, self.fullscreen, self.unit, self.back):
            w.handle_event(event)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self._back()

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(T.BG)
        T.draw_panel(surface, self.panel, radius=16)
        T.draw_text(surface, "SETTINGS", (self.panel.centerx, 150), 32, T.TEXT, anchor="center", bold=True)
        self.volume.draw(surface)
        self.mute.draw(surface)
        self.fullscreen.draw(surface)
        T.draw_text(surface, "SPEED UNIT (simulation always runs in km/h; display only)", (self.panel.x + 50, 392), 16,
                    T.MUTED, bold=True)
        self.unit.draw(surface)
        audio = self.app.audio
        note = ("Audio unavailable on this system (mixer could not be opened)." if not audio.available else
                "Engine sound: synthesised 4-cylinder (no recordings bundled)." if audio.synthesized else
                "Engine sound: recordings from assets/audio/.")
        T.draw_text(surface, note, (self.panel.centerx, 490), 15, T.MUTED, anchor="center")
        T.draw_text(surface, "Saved to config/app_settings.json", (self.panel.centerx, 512), 14, T.MUTED, anchor="center")
        if self.status:
            T.draw_text(surface, self.status, (self.panel.centerx, 600), 15, T.RED, anchor="center")
        self.back.draw(surface)


# --------------------------------------------------------------------------- results
class ResultsScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        self.session: Optional[DrivingSession] = None
        self.graphs: Dict[str, pygame.Surface] = {}
        self.again = Button(pygame.Rect(T.CANVAS_W // 2 - 270, 652, 260, 50), "DRIVE AGAIN", color=T.ACCENT,
                            text_color=T.BLACK, size=20, on_click=lambda: app.switch("setup"))
        self.menu = Button(pygame.Rect(T.CANVAS_W // 2 + 10, 652, 260, 50), "MAIN MENU", size=20,
                           on_click=lambda: app.switch("menu"))

    def enter(self, session: Optional[DrivingSession] = None, **kwargs) -> None:
        self.session = session
        self.graphs = {}
        if session is not None and session.result is not None:
            self.graphs = render_session_graphs(session.result, size=(405, 230), unit=self.app.config.user.speed_unit,
                                                max_safe_rpm=self.app.vehicle_cfg.engine.max_safe_rpm)

    def handle_event(self, event: pygame.event.Event) -> None:
        self.again.handle_event(event)
        self.menu.handle_event(event)

    def _rows(self) -> list:
        s = self.session
        m: Dict[str, Any] = s.metrics or {}
        unit = self.app.config.user.speed_unit
        l100 = m.get("l_per_100km")
        avg_cons = f"{l100:.2f} L/100 km" if l100 is not None else "N/A (distance too short)"
        return [
            ("Total fuel consumed", f"{m.get('fuel_used_l', 0.0):.3f} L"),
            ("Average fuel consumption", avg_cons),
            ("Average speed", format_speed(m.get("avg_speed_kmh", 0.0), unit, 1)),
            ("Distance travelled", format_distance(m.get("distance_km", 0.0) * 1000.0, unit)),
            ("Average engine RPM", f"{m.get('avg_rpm', 0.0):.0f} rpm"),
            ("Total gear shifts", f"{m.get('total_shifts', 0)}  ({m.get('upshifts', 0)} up, {m.get('downshifts', 0)} down, "
                                  f"{m.get('standstill_resets', 0)} standstill)"),
        ]

    def _meta(self) -> list:
        s = self.session
        m: Dict[str, Any] = s.metrics or {}
        return [
            ("Road", T.ROAD_LABELS[s.setup.road]),
            ("Driving mode", T.MODE_LABELS[s.setup.mode]),
            ("Requested duration", format_duration(s.setup.duration_s)),
            ("Actual elapsed", format_duration(m.get("elapsed_s", 0.0))),
            ("Ended by", {"timer": "timer expiry", "user": "End button"}.get(s.end_reason or "", s.end_reason or "-")),
            ("Max speed / RPM", f"{format_speed(m.get('max_speed_kmh', 0.0), self.app.config.user.speed_unit)} / "
                                f"{m.get('max_rpm', 0.0):.0f} rpm"),
        ]

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(T.BG)
        T.draw_text(surface, "SESSION RESULTS", (T.CANVAS_W // 2, 40), 32, T.TEXT, anchor="center", bold=True)
        if self.session is None or self.session.metrics is None:
            T.draw_text(surface, "No session data.", (T.CANVAS_W // 2, 300), 20, T.MUTED, anchor="center")
            self.menu.draw(surface)
            return
        left = pygame.Rect(30, 80, 600, 300)
        right = pygame.Rect(650, 80, 600, 300)
        T.draw_panel(surface, left, radius=12)
        T.draw_panel(surface, right, radius=12)
        T.draw_text(surface, "SUMMARY", (left.x + 20, left.y + 14), 16, T.MUTED, bold=True)
        for i, (k, v) in enumerate(self._rows()):
            y = left.y + 48 + i * 40
            T.draw_text(surface, k, (left.x + 20, y), 17, T.TEXT)
            T.draw_text(surface, v, (left.right - 20, y), 17, T.ACCENT, anchor="topright", bold=True)
        T.draw_text(surface, "SESSION", (right.x + 20, right.y + 14), 16, T.MUTED, bold=True)
        for i, (k, v) in enumerate(self._meta()):
            y = right.y + 48 + i * 40
            T.draw_text(surface, k, (right.x + 20, y), 17, T.TEXT)
            T.draw_text(surface, v, (right.right - 20, y), 17, T.TEXT, anchor="topright", bold=True)
        if self.app.hybrid_cfg.estimator_type == "heuristic":
            T.draw_text(surface, "Development build: demand estimated by the placeholder heuristic, not the neural network.",
                        (T.CANVAS_W // 2, 395), 14, T.AMBER, anchor="center")
        xs = (30, 437, 845)
        for key, x in zip(("speed", "rpm", "gear"), xs):
            g = self.graphs.get(key)
            if g is not None:
                surface.blit(g, (x, 410))
                pygame.draw.rect(surface, T.BORDER, g.get_rect(topleft=(x, 410)), 1, border_radius=4)
        self.again.draw(surface)
        self.menu.draw(surface)
