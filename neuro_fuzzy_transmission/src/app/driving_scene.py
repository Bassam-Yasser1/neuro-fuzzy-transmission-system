"""The driving screen: side-view world, dashboard, pedals, ignition, pause overlay and timer."""
from __future__ import annotations

from typing import Optional

import pygame

from src.app.scenes import Scene
from src.app.session import DrivingSession, SessionSetup
from src.simulation.engine import IgnitionState
from src.ui import theme as T
from src.ui.dashboard import Dashboard
from src.ui.scenery import WorldView
from src.ui.widgets import Button

WORLD_RECT = pygame.Rect(0, 0, T.CANVAS_W, 440)
DASH_RECT = pygame.Rect(0, 440, T.CANVAS_W, T.CANVAS_H - 440)


class DrivingScene(Scene):
    def __init__(self, app) -> None:
        super().__init__(app)
        self.session: Optional[DrivingSession] = None
        self.world: Optional[WorldView] = None
        self.dashboard: Optional[Dashboard] = None
        cx = T.CANVAS_W // 2
        self.pause_buttons = [
            Button(pygame.Rect(cx - 140, 262, 280, 50), "RESUME (Esc)", color=T.ACCENT, text_color=T.BLACK, size=20,
                   on_click=self._resume),
            Button(pygame.Rect(cx - 140, 322, 280, 50), "RESET SESSION", size=20, on_click=self._reset),
            Button(pygame.Rect(cx - 140, 382, 280, 50), "END SESSION -> RESULTS", color=T.RED, size=20,
                   on_click=lambda: self._finish("user")),
        ]
        self._frame_dt = 0.0
        self._off_refused_s = 0.0      # how long to show the 'cannot switch off while moving' notice
        self._recorded = False

    # ------------------------------------------------------------------ lifecycle
    def enter(self, setup: Optional[SessionSetup] = None, **kwargs) -> None:
        setup = setup or self.app.last_setup
        self.session = DrivingSession(setup, self.app.vehicle_cfg, self.app.hybrid_cfg,
                                      estimator=self.app.session_estimator(setup.mode))
        self._recorded = False
        self.world = WorldView(WORLD_RECT, self.session.road, setup.road, seed=setup.seed)
        self.dashboard = Dashboard(DASH_RECT, self.session)
        self.app.audio.resume()

    def exit(self) -> None:
        self.app.audio.resume()
        self.app.audio.stop_engine()

    # ------------------------------------------------------------------ actions
    def _toggle_pause(self) -> None:
        s = self.session
        if s is None or s.ended:
            return
        s.toggle_pause()
        if s.paused:
            self.dashboard.release_pedals()
            self.app.audio.pause()
        else:
            self.app.audio.resume()

    def _resume(self) -> None:
        if self.session and self.session.paused:
            self._toggle_pause()

    def _reset(self) -> None:
        self.session.reset()
        self.dashboard.release_pedals()
        self.app.audio.resume()
        self.app.audio.stop_engine()

    def _finish(self, reason: str) -> None:
        if self.session is None:
            return
        if not self.session.ended:
            self.session.end(reason)
        if not self._recorded:                      # credit the driver's profile exactly once
            self._recorded = True
            self.app.record_session(self.session)
        self.app.audio.stop_engine()
        self.app.switch("results", session=self.session)

    # ------------------------------------------------------------------ events
    def handle_event(self, event: pygame.event.Event) -> None:
        s = self.session
        if s is None:
            return
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self._toggle_pause()
            elif event.key == pygame.K_i:
                s.ignition_on()
            elif event.key == pygame.K_o:
                self._request_engine_off()
            return
        if s.paused:
            for b in self.pause_buttons:
                b.handle_event(event)
            return
        action = self.dashboard.handle_event(event)
        if action == "ignition":
            if s.state.ignition is IgnitionState.OFF:
                s.ignition_on()
            else:
                self._request_engine_off()
        elif action == "end":
            self._finish("user")

    def _request_engine_off(self) -> None:
        s = self.session
        if s.running and s.engine_off_locked:
            self._off_refused_s = 2.0       # ignored while moving; tell the driver why
            return
        s.ignition_off()

    # ------------------------------------------------------------------ frame
    def update(self, dt: float) -> None:
        s = self.session
        if s is None:
            return
        self._frame_dt = dt if s.running else 0.0
        self._off_refused_s = max(0.0, self._off_refused_s - dt)
        if s.running:
            s.advance(dt)
        self.app.audio.update(s.state)
        if s.ended:
            self._finish(s.end_reason or "timer")

    def draw(self, surface: pygame.Surface) -> None:
        s = self.session
        st = s.state
        self.world.draw(surface, st.distance_m, st.speed_mps, st.brake_pct > s.cfg.brakes.torque_cut_brake_percent,
                        st.ignition is IgnitionState.RUNNING, self._frame_dt, s.cfg.vehicle.wheel_radius_m)
        hint = "I: ignition on    O: ignition off    Esc: pause / resume"
        T.draw_text(surface, hint, (14, 12), 14, (235, 240, 245))
        if st.ignition is IgnitionState.OFF and st.speed_kmh < 1:
            T.draw_text(surface, "Engine OFF - press I or the IGNITION button to start", (T.CANVAS_W // 2, 60), 22,
                        T.AMBER, anchor="center", bold=True)
        if self._off_refused_s > 0 and st.ignition is not IgnitionState.OFF:
            T.draw_text(surface, "Cannot switch the engine off while the car is moving - stop first",
                        (T.CANVAS_W // 2, 60), 22, T.AMBER, anchor="center", bold=True)
        self.dashboard.draw(surface, self.app.config.user.speed_unit)
        if s.paused:
            overlay = pygame.Surface((T.CANVAS_W, T.CANVAS_H), pygame.SRCALPHA)
            overlay.fill((8, 10, 14, 170))
            surface.blit(overlay, (0, 0))
            T.draw_text(surface, "PAUSED", (T.CANVAS_W // 2, 180), 56, T.AMBER, anchor="center", bold=True)
            T.draw_text(surface, "Physics, timer, controller and statistics are frozen", (T.CANVAS_W // 2, 226), 17,
                        T.MUTED, anchor="center")
            for b in self.pause_buttons:
                b.draw(surface)
