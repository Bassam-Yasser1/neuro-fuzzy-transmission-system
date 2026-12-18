"""Application screens: main menu, driver profiles, pre-drive setup, settings and results.

Each scene gets the :class:`App` (window, settings, audio, scene switching) and implements
``enter / exit / handle_event / update / draw``.  Scenes draw onto the fixed 1280 x 720 canvas.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pygame

from src.app.profiles import MAX_NAME_LENGTH, MAX_PROFILES, ProfileError
from src.app.session import DrivingSession, SessionSetup
from src.fuzzy.inference import FuzzyController
from src.hybrid.controller import car_character, shift_up_rpm, style_score
from src.neural_network.labels import calibrate_style, drive_habits, style_index_raw
from src.simulation.road import Road
from src.ui import theme as T
from src.ui.graphs import render_session_graphs
from src.ui.scenery import WorldView
from src.ui.units import format_distance, format_duration, format_speed
from src.ui.widgets import Button, Segmented, Slider, Stepper, TextInput, Toggle
from src.utils.config import AUTO_MODE, ROADS, SESSION_MODES

ROAD_INFO = {
    "city": "Mostly level urban road, repeated stop-and-go. Buildings, streetlights, signs.",
    "highway": "Long level cruising sections, occasional mild gradients, high speeds.",
    "mountain": "Alternating uphill, level and downhill sections up to +/-10 degrees.",
}
MODE_INFO = {
    "eco": "Soft pedal, early and smooth gear changes, low RPM, lowest consumption.",
    "normal": "Balanced pedal and gear changes.",
    "sport": "Sharp pedal, holds every gear to high RPM, quick gear changes.",
    "auto": "Your car picks Eco / Normal / Sport from your driving style, learned by your neural network.",
}

HABIT_LABELS = {"foot_speed": "Pedal speed", "pedal_depth": "Pedal depth", "acceleration": "Acceleration",
                "braking": "Braking force"}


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
            Button(pygame.Rect(cx - 150, 340, 300, 54), "START DRIVING", color=T.ACCENT, text_color=T.BLACK, size=22,
                   on_click=self._start),
            Button(pygame.Rect(cx - 150, 404, 300, 54), "PROFILES", size=22,
                   on_click=lambda: app.switch("profiles")),
            Button(pygame.Rect(cx - 150, 468, 300, 54), "SETTINGS", size=22,
                   on_click=lambda: app.switch("settings", return_to="menu")),
            Button(pygame.Rect(cx - 150, 532, 300, 54), "EXIT", color=T.RED_DARK, size=22, on_click=app.quit),
        ]
        self.world = WorldView(pygame.Rect(0, 0, T.CANVAS_W, T.CANVAS_H), Road("highway", 7), "highway", seed=7)
        self._distance = 0.0

    def _start(self) -> None:
        """Driving needs a driver profile: without one, create/pick it first, then continue to setup."""
        if self.app.profiles.active is None:
            self.app.switch("profiles", return_to="setup")
        else:
            self.app.switch("setup")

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
        active = self.app.profiles.active
        if active is not None:
            T.draw_text(surface, f"Driver:  {active.name}", (cx, 306), 22, T.TEXT, anchor="center", bold=True)
        else:
            T.draw_text(surface, "No driver profile yet - create one to start driving", (cx, 306), 18, T.AMBER,
                        anchor="center")
        for b in self.buttons:
            b.draw(surface)
        nn = self.app.uses_neural_network
        note = ("Demand estimator: trained neural network - each driver profile's car learns from its driver"
                if nn else "Demand estimator: placeholder heuristic (no trained neural network found)")
        T.draw_text(surface, note, (cx, T.CANVAS_H - 48), 15, T.GREEN if nn else T.AMBER, anchor="center")
        T.draw_text(surface, "Mouse: pedals and buttons   |   I / O: ignition on / off   |   Esc: pause",
                    (cx, T.CANVAS_H - 24), 15, T.MUTED, anchor="center")


# --------------------------------------------------------------------------- driver profiles
class ProfilesScene(Scene):
    """Create, pick, rename and delete driver profiles.  The highlighted row is the active driver."""

    ROW_H, ROW_GAP = 50, 6

    def __init__(self, app) -> None:
        super().__init__(app)
        self.panel = pygame.Rect(170, 50, 940, 620)
        self.list_rect = pygame.Rect(self.panel.x + 36, 150, 520, MAX_PROFILES * (self.ROW_H + self.ROW_GAP))
        rx, rw = self.list_rect.right + 36, self.panel.right - self.list_rect.right - 72
        self.name_input = TextInput(pygame.Rect(rx, 178, rw, 50), max_length=MAX_NAME_LENGTH,
                                    placeholder="Driver name...", on_submit=lambda _: self._create())
        self.create_btn = Button(pygame.Rect(rx, 242, rw, 48), "CREATE PROFILE", color=T.GREEN, text_color=T.BLACK,
                                 size=19, on_click=self._create)
        self.rename_btn = Button(pygame.Rect(rx, 302, rw, 48), "RENAME SELECTED", size=19, on_click=self._rename)
        self.delete_btn = Button(pygame.Rect(rx, 362, rw, 48), "DELETE SELECTED", color=T.RED_DARK, size=19,
                                 on_click=self._delete)
        self.done_btn = Button(pygame.Rect(rx, self.panel.bottom - 82, rw, 52), "DONE", color=T.ACCENT,
                               text_color=T.BLACK, size=21, on_click=self._done)
        self.return_to = "menu"
        self.confirm_delete: Optional[str] = None
        self.message: Optional[str] = None
        self.message_ok = True

    # ------------------------------------------------------------------ helpers
    def row_rects(self) -> list:
        x, y, w = self.list_rect.x, self.list_rect.y, self.list_rect.w
        return [pygame.Rect(x, y + i * (self.ROW_H + self.ROW_GAP), w, self.ROW_H)
                for i in range(len(self.app.profiles.profiles))]

    def _say(self, text: str, ok: bool = True) -> None:
        self.message, self.message_ok = text, ok

    def _run(self, action, success: str) -> bool:
        """Run a store operation; report ProfileError / save failures on screen instead of crashing."""
        self.confirm_delete = None
        try:
            action()
        except ProfileError as exc:
            self._say(str(exc), ok=False)
            return False
        except OSError as exc:
            self._say(f"Could not save profiles: {exc}", ok=False)
            return False
        self._say(success)
        return True

    # ------------------------------------------------------------------ actions
    def _create(self) -> None:
        name = self.name_input.value
        if self._run(lambda: self.app.create_profile(name), f"Created profile '{' '.join(name.split())}'"):
            self.name_input.value = ""

    def _rename(self) -> None:
        active = self.app.profiles.active
        if active is None:
            self._say("Select a profile to rename", ok=False)
            return
        name = self.name_input.value
        if self._run(lambda: self.app.profiles.rename(active.id, name), f"Renamed to '{' '.join(name.split())}'"):
            self.name_input.value = ""

    def _delete(self) -> None:
        active = self.app.profiles.active
        if active is None:
            self._say("Select a profile to delete", ok=False)
            return
        if self.confirm_delete != active.id:              # first click arms, second click deletes
            self.confirm_delete = active.id
            self._say(f"Click DELETE again to remove '{active.name}' and its statistics", ok=False)
            return
        self._run(lambda: self.app.delete_profile(active.id), f"Deleted profile '{active.name}'")

    def _select(self, profile_id: str) -> None:
        if self._run(lambda: self.app.select_profile(profile_id), ""):
            self.message = None

    def _done(self) -> None:
        if self.return_to == "setup" and self.app.profiles.active is not None:
            self.app.switch("setup")
        else:
            self.app.switch("menu")

    # ------------------------------------------------------------------ scene
    def enter(self, return_to: str = "menu", **kwargs) -> None:
        self.return_to = return_to
        self.confirm_delete = None
        self.message = None
        self.name_input.value = ""
        self.name_input.focused = not self.app.profiles.profiles     # first run: type straight away
        try:
            pygame.key.start_text_input()
        except pygame.error:                                         # pragma: no cover - headless edge cases
            pass

    def exit(self) -> None:
        self.name_input.focused = False

    def handle_event(self, event: pygame.event.Event) -> None:
        if self.name_input.handle_event(event):
            return
        for b in (self.create_btn, self.rename_btn, self.delete_btn, self.done_btn):
            b.handle_event(event)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for p, r in zip(list(self.app.profiles.profiles), self.row_rects()):
                if r.collidepoint(event.pos):
                    self._select(p.id)
                    break
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self._done()

    def update(self, dt: float) -> None:
        self.name_input.update(dt)

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(T.BG)
        T.draw_panel(surface, self.panel, radius=16)
        T.draw_text(surface, "DRIVER PROFILES", (self.panel.centerx, 82), 32, T.TEXT, anchor="center", bold=True)
        store = self.app.profiles
        T.draw_text(surface, f"PROFILES ({len(store.profiles)}/{MAX_PROFILES})  -  click one to drive as it",
                    (self.list_rect.x, 122), 16, T.MUTED, bold=True)
        if not store.profiles:
            T.draw_text(surface, "No profiles yet. Type a name on the right and press CREATE.",
                        (self.list_rect.x + 10, self.list_rect.y + 16), 17, T.MUTED)
        for p, r in zip(store.profiles, self.row_rects()):
            is_active = p.id == store.active_id
            T.draw_panel(surface, r, fill=T.shade(T.ACCENT, 0.35) if is_active else T.PANEL_LIGHT,
                         border=T.ACCENT if is_active else T.BORDER, radius=8, width=2 if is_active else 1)
            T.draw_text(surface, p.name, (r.x + 16, r.centery), 21, T.TEXT, anchor="midleft", bold=is_active)
            st = p.stats
            info = (f"{st.sessions} drive{'s' if st.sessions != 1 else ''}  |  "
                    f"{format_distance(st.distance_km * 1000.0, self.app.config.user.speed_unit)}")
            T.draw_text(surface, info, (r.right - 16, r.centery), 15, T.MUTED, anchor="midright")
            if self.app.uses_neural_network and p.learning.style is not None:
                tag = T.mode_tag(self.app.mode_for_style(p.learning.style), style_score(p.learning.style))
                iw = T.text_size(info, 15)[0]
                T.draw_text(surface, tag, (r.right - 32 - iw, r.centery), 15,
                            T.MODE_COLORS[self.app.mode_for_style(p.learning.style)],
                            anchor="midright", bold=True)
        rx = self.name_input.rect.x
        T.draw_text(surface, "NAME (new profile or rename)", (rx, 150), 16, T.MUTED, bold=True)
        self.name_input.draw(surface)
        self.delete_btn.label = "CONFIRM DELETE" if self.confirm_delete else "DELETE SELECTED"
        for b in (self.create_btn, self.rename_btn, self.delete_btn):
            b.draw(surface)
        active = store.active
        if active is not None:
            T.draw_text(surface, "ACTIVE DRIVER", (rx, 432), 15, T.MUTED, bold=True)
            T.draw_text(surface, active.name, (rx, 454), 22, T.ACCENT, bold=True)
            T.draw_text(surface, f"Last setup: {T.ROAD_LABELS[active.road]}, {T.MODE_LABELS[active.mode]}, "
                        f"{active.duration_min} min", (rx, 486), 14, T.MUTED)
            T.draw_text(surface, f"Fuel used: {active.stats.fuel_l:.2f} L   Time: "
                        f"{format_duration(active.stats.drive_time_s)}", (rx, 506), 14, T.MUTED)
            if self.app.uses_neural_network:
                self._draw_learning(surface, active, rx, self.name_input.rect.w)
        if self.message:
            T.draw_text(surface, self.message, (self.panel.centerx, self.panel.bottom - 16), 15,
                        T.GREEN if self.message_ok else T.AMBER, anchor="center", bold=True)
        self.done_btn.label = ("CONTINUE" if self.return_to == "setup" and active is not None else "DONE")
        self.done_btn.draw(surface)


    def _draw_learning(self, surface: pygame.Surface, profile, x: int, w: int) -> None:
        """The mode the profile's personal neural network has learned (style score 0..100)."""
        lrn = profile.learning
        status = self.app.learning_status.get(profile.id, "")
        T.draw_text(surface, "YOUR CAR'S MODE (learned)", (x, 530), 13, T.MUTED, bold=True)
        if lrn.style is None:
            text = "learning..." if status == "learning" else "Normal 50 - drive to teach your car"
            T.draw_text(surface, text, (x + w, 530), 13, T.MUTED, anchor="topright")
        else:
            mode = self.app.mode_for_style(lrn.style)
            T.draw_text(surface, f"{T.mode_tag(mode, style_score(lrn.style))}  "
                        f"({lrn.sessions} drive{'s' if lrn.sessions != 1 else ''})",
                        (x + w, 530), 13, T.MODE_COLORS[mode], anchor="topright", bold=True)
        T.draw_style_meter(surface, pygame.Rect(x, 552, w, 10), lrn.style)
        T.draw_text(surface, "eco 0", (x, 566), 12, T.MUTED)
        T.draw_text(surface, "100 sport", (x + w, 566), 12, T.MUTED, anchor="topright")


# --------------------------------------------------------------------------- pre-drive setup
class SetupScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        self.panel = pygame.Rect(240, 90, 800, 560)
        x, w = self.panel.x + 40, self.panel.w - 80
        limits = app.config.app
        self.road = Segmented(pygame.Rect(x, 190, w, 48), [(r, T.ROAD_LABELS[r]) for r in ROADS], app.last_setup.road)
        self.mode = Segmented(pygame.Rect(x, 310, w, 48), [(m, T.MODE_LABELS[m]) for m in SESSION_MODES],
                              app.last_setup.mode, colors=T.MODE_COLORS)
        self.duration = Stepper(pygame.Rect(x + 200, 430, w - 400, 48), app.last_setup.duration_min,
                                limits.session_min_minutes, limits.session_max_minutes, suffix=" min")
        self.back = Button(pygame.Rect(x, 570, 200, 50), "BACK", size=20, on_click=lambda: app.switch("menu"))
        self.start = Button(pygame.Rect(x + w - 240, 570, 240, 50), "START", color=T.GREEN, text_color=T.BLACK, size=22,
                            on_click=self._start)
        self.error: Optional[str] = None
        self._fuzzy = FuzzyController(mode="normal")
        self._car_text: Dict[tuple, str] = {}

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
        self.app.remember_setup(setup)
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
        active = self.app.profiles.active
        if active is not None:
            T.draw_text(surface, f"Driver: {active.name}", (self.panel.right - 30, 105), 16, T.ACCENT,
                        anchor="topright", bold=True)
        x = self.panel.x + 40
        T.draw_text(surface, "ROAD ENVIRONMENT", (x, 165), 16, T.MUTED, bold=True)
        self.road.draw(surface)
        T.draw_text(surface, ROAD_INFO[self.road.value], (x, 250), 15, T.MUTED)
        T.draw_text(surface, "DRIVING MODE", (x, 285), 16, T.MUTED, bold=True)
        self.mode.draw(surface)
        if self.mode.value == AUTO_MODE:
            self._draw_adaptive_info(surface, active, x)
        else:
            T.draw_text(surface, MODE_INFO[self.mode.value], (x, 362), 15, T.MUTED)
        T.draw_text(surface, self._car_line(active), (x, 380), 15, T.TEXT)
        limits = self.app.config.app
        T.draw_text(surface, f"SESSION DURATION ({limits.session_min_minutes}-{limits.session_max_minutes} minutes; "
                    "End early anytime with the red End button)", (x, 405), 16, T.MUTED, bold=True)
        self.duration.draw(surface)
        y = T.draw_wrapped_text(surface, "The session starts stationary in 1st gear with the ignition OFF. Press I or "
                                "the dashboard ignition button to start the engine.", (x, 488),
                                self.panel.w - 80, 15, T.MUTED)
        T.draw_wrapped_text(surface, "Accelerator and brake are two independent mouse sliders (spring-return on "
                            "release).", (x, y), self.panel.w - 80, 15, T.MUTED)
        if self.error:
            T.draw_text(surface, self.error, (self.panel.centerx, 556), 16, T.RED, anchor="center", bold=True)
        self.back.draw(surface)
        self.start.draw(surface)


    def _car_line(self, profile) -> str:
        """The numbers behind the selected mode; for Adaptive: this driver's own car."""
        mode, cfg = self.mode.value, self.app.hybrid_cfg
        style = profile.learning.style if profile is not None and self.app.uses_neural_network else None
        key = (mode, style if mode == AUTO_MODE else None)
        if key not in self._car_text:
            ch = car_character(mode, style, cfg)
            v = self.app.vehicle_cfg
            opening = 100.0 * 0.4 ** (v.controls.throttle_response_exponent * ch.throttle_exponent_factor)
            self._car_text[key] = (f"Car: 40 % pedal opens the engine {opening:.0f} %  |  shifts up near "
                                   f"{round(shift_up_rpm(mode, style, cfg, self._fuzzy), -2):,.0f} rpm  |  gear change "
                                   f"{v.transmission.shift_duration_s * ch.shift_duration_factor:.2f} s")
        return self._car_text[key]

    def _draw_adaptive_info(self, surface: pygame.Surface, profile, x: int) -> None:
        """Adaptive: which mode the driver's network has learned (the drive starts in it)."""
        if not self.app.uses_neural_network:
            T.draw_text(surface, "No trained neural network found: Adaptive drives as Normal.", (x, 362), 15, T.AMBER)
            return
        style = profile.learning.style if profile is not None else None
        mode = self.app.mode_for_style(style)
        tag = T.mode_tag(mode, style_score(style) if style is not None else 50)
        if style is None:
            rest = " - new driver: starts in Normal; your car learns your style after every drive."
        else:
            n = profile.learning.sessions
            rest = f" - learned from {n} drive{'s' if n != 1 else ''}; it can still change while you drive."
        T.draw_text(surface, "Your style now: ", (x, 362), 15, T.MUTED)
        x2 = x + T.text_size("Your style now: ", 15)[0]
        T.draw_text(surface, tag, (x2, 362), 15, T.MODE_COLORS[mode], bold=True)
        T.draw_text(surface, rest, (x2 + T.text_size(tag, 15, bold=True)[0], 362), 15, T.MUTED)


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
                "Engine sound: simulated V8 in real time (add recordings to assets/audio/ to replace it)." if audio.synthesized
                else f"Engine sound: {len(audio.recordings)} recordings from assets/audio/.")
        T.draw_text(surface, note, (self.panel.centerx, 490), 15, T.MUTED, anchor="center")
        T.draw_text(surface, "Saved to config/app_settings.json", (self.panel.centerx, 512), 14, T.MUTED, anchor="center")
        if self.status:
            T.draw_text(surface, self.status, (self.panel.centerx, 600), 15, T.RED, anchor="center")
        self.back.draw(surface)


# --------------------------------------------------------------------------- results
def session_style(session: DrivingSession, base_model=None) -> Optional[float]:
    """This drive's style (0 calm .. 1 aggressive), or None without enough active driving.

    Measured after the drive with the same calibrated style index the profile's network is trained on,
    so it agrees with the habit bars and with the direction the learned score moves in."""
    calibration = base_model.metadata.get("style_calibration") if base_model is not None else None
    F = session.drive_features()
    if calibration is None or len(F) < 60:
        return None
    raw, valid = style_index_raw(F, session.dt)
    if valid.sum() < 60:
        return None
    return float(np.mean(calibrate_style(raw[valid], calibration)))


class ResultsScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        self.session: Optional[DrivingSession] = None
        self.habits: Optional[Dict[str, float]] = None
        self.graphs: Dict[str, pygame.Surface] = {}
        self.again = Button(pygame.Rect(T.CANVAS_W // 2 - 270, 652, 260, 50), "DRIVE AGAIN", color=T.ACCENT,
                            text_color=T.BLACK, size=20, on_click=lambda: app.switch("setup"))
        self.menu = Button(pygame.Rect(T.CANVAS_W // 2 + 10, 652, 260, 50), "MAIN MENU", size=20,
                           on_click=lambda: app.switch("menu"))

    def enter(self, session: Optional[DrivingSession] = None, **kwargs) -> None:
        self.session = session
        self.graphs = {}
        active = self.app.profiles.active
        self.profile_id = active.id if active is not None else None
        self.style_before = (self.app.style_before.get(active.id, active.learning.style)
                             if active is not None else None)
        self.drive_style = session_style(session, self.app.base_model) if session is not None else None
        self.habits = drive_habits(session.drive_features(), session.dt) if session is not None else None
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
        active = self.app.profiles.active
        return [
            ("Driver", active.name if active is not None else "-"),
            ("Road", T.ROAD_LABELS[s.setup.road]),
            ("Driving mode", self._mode_text()),
            ("Requested duration", format_duration(s.setup.duration_s)),
            ("Actual elapsed", format_duration(m.get("elapsed_s", 0.0))),
            ("Ended by", {"timer": "timer expiry", "user": "End button"}.get(s.end_reason or "", s.end_reason or "-")),
            ("Max speed / RPM", f"{format_speed(m.get('max_speed_kmh', 0.0), self.app.config.user.speed_unit)} / "
                                f"{m.get('max_rpm', 0.0):.0f} rpm"),
        ]

    def _mode_text(self) -> str:
        s = self.session
        if s.setup.mode != AUTO_MODE:
            return T.MODE_LABELS[s.setup.mode]
        if self.drive_style is None:
            return f"Adaptive ({T.MODE_LABELS[s.active_mode]})"
        return f"Adaptive ({T.mode_tag(self.app.mode_for_style(self.drive_style), style_score(self.drive_style))})"

    def _tag(self, style: Optional[float]) -> str:
        if style is None:
            return "Normal 50"
        return T.mode_tag(self.app.mode_for_style(style), style_score(style))

    def _draw_habits(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        """The four habits the style score is made of: what the network learns about the driver."""
        pygame.draw.line(surface, T.BORDER, (rect.x, rect.y - 6), (rect.right, rect.y - 6))
        T.draw_text(surface, "HOW YOU DROVE (what your car learns from)", (rect.x, rect.y), 14, T.MUTED, bold=True)
        if self.habits is None:
            T.draw_text(surface, "Not enough driving to measure.", (rect.x, rect.y + 24), 15, T.MUTED)
            return
        col = (rect.w - 30) // 2
        for i, (key, label) in enumerate(HABIT_LABELS.items()):
            x, y = rect.x + (i % 2) * (col + 30), rect.y + 22 + (i // 2) * 23
            v = self.habits[key]
            T.draw_text(surface, label, (x, y), 14, T.TEXT)
            T.draw_bar(surface, pygame.Rect(x + 130, y + 3, col - 172, 10), v, T.style_color(v))
            T.draw_text(surface, f"{100 * v:.0f}", (x + col, y), 14, T.TEXT, anchor="topright", mono=True)

    def _draw_learning(self, surface: pygame.Surface) -> None:
        """One line: this drive's style score, and how the profile's car mode changed after it."""
        parts = []
        if self.drive_style is not None:
            parts.append((f"This drive: {self._tag(self.drive_style)}",
                          T.MODE_COLORS[self.app.mode_for_style(self.drive_style)]))
        p = self.app.profiles.get(self.profile_id)
        if p is not None:
            status = self.app.learning_status.get(p.id, "")
            if status == "learning":
                parts.append((f"{p.name}'s car is learning from this drive...", T.MUTED))
            elif status == "updated" and p.learning.style is not None:
                before, now = self._tag(self.style_before), self._tag(p.learning.style)
                parts.append((f"{p.name}'s car: {before} -> {now}",
                              T.MODE_COLORS[self.app.mode_for_style(p.learning.style)]))
            elif status.startswith("skipped"):
                parts.append(("Car not updated: " + status.split(": ", 1)[-1], T.MUTED))
        if not parts:
            return
        widths = [T.text_size(t, 15, bold=True)[0] for t, _ in parts]
        gap = 40
        x = T.CANVAS_W // 2 - (sum(widths) + gap * (len(parts) - 1)) // 2
        for (text, color), w in zip(parts, widths):
            T.draw_text(surface, text, (x, 387), 15, color, bold=True)
            x += w + gap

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
            y = left.y + 42 + i * 29
            T.draw_text(surface, k, (left.x + 20, y), 17, T.TEXT)
            T.draw_text(surface, v, (left.right - 20, y), 17, T.ACCENT, anchor="topright", bold=True)
        self._draw_habits(surface, pygame.Rect(left.x + 20, left.y + 222, left.w - 40, 70))
        T.draw_text(surface, "SESSION", (right.x + 20, right.y + 14), 16, T.MUTED, bold=True)
        for i, (k, v) in enumerate(self._meta()):
            y = right.y + 44 + i * 36
            T.draw_text(surface, k, (right.x + 20, y), 17, T.TEXT)
            T.draw_text(surface, v, (right.right - 20, y), 17, T.TEXT, anchor="topright", bold=True)
        if not self.app.uses_neural_network:
            T.draw_text(surface, "Development build: demand estimated by the placeholder heuristic, not the neural network.",
                        (T.CANVAS_W // 2, 395), 14, T.AMBER, anchor="center")
        else:
            self._draw_learning(surface)
        xs = (30, 437, 845)
        for key, x in zip(("speed", "rpm", "gear"), xs):
            g = self.graphs.get(key)
            if g is not None:
                surface.blit(g, (x, 410))
                pygame.draw.rect(surface, T.BORDER, g.get_rect(topleft=(x, 410)), 1, border_radius=4)
        self.again.draw(surface)
        self.menu.draw(surface)
