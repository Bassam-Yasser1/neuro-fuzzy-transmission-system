"""Pygame application shell: window, fixed-size canvas scaled to the window, scene switching,
settings persistence, audio manager and the main loop.

The screens draw onto a fixed 1280 x 720 canvas which is scaled (letter-boxed) to the actual
window or fullscreen surface; mouse positions are mapped back to canvas coordinates, so layout code
never has to care about the window size.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Tuple

import pygame

from src.app.driving_scene import DrivingScene
from src.app.scenes import MainMenuScene, ResultsScene, SettingsScene, SetupScene
from src.app.session import SessionSetup
from src.audio.engine_audio import AudioManager
from src.ui import theme as T
from src.utils.config import (AppConfig, load_app_config, load_hybrid_config, load_vehicle_config,
                              save_app_config)
from src.utils.log import get_logger

log = get_logger(__name__)
TITLE = "Neuro-Fuzzy Automatic Transmission Simulator"


class App:
    def __init__(self, config: Optional[AppConfig] = None, headless: bool = False, audio: bool = True) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        self.config = config or load_app_config()
        self.vehicle_cfg = load_vehicle_config()
        self.hybrid_cfg = load_hybrid_config()
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        self.canvas = pygame.Surface((T.CANVAS_W, T.CANVAS_H))
        self.screen: Optional[pygame.Surface] = None
        self.apply_display_settings()
        pygame.display.set_caption(TITLE)
        self.clock = pygame.time.Clock()
        self.audio = AudioManager(self.config.user, enabled=audio)
        a = self.config.app
        self.last_setup = SessionSetup(a.default_road, a.default_mode, a.session_default_minutes, seed=0)
        self._seed = 0
        self.running = True
        self.frames = 0
        self.scenes = {
            "menu": MainMenuScene(self), "setup": SetupScene(self), "driving": DrivingScene(self),
            "results": ResultsScene(self), "settings": SettingsScene(self),
        }
        self.scene = None
        self.scene_name = ""
        self.switch("menu")

    # ------------------------------------------------------------------ scenes
    def switch(self, name: str, **kwargs) -> None:
        if self.scene is not None:
            self.scene.exit()
        self.scene = self.scenes[name]
        self.scene_name = name
        self.scene.enter(**kwargs)

    def next_seed(self) -> int:
        """Road-profile seed for the next session (deterministic sequence per app run)."""
        self._seed += 1
        return self._seed

    # ------------------------------------------------------------------ window
    def apply_display_settings(self) -> None:
        a, u = self.config.app, self.config.user
        if u.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode((a.window_width, a.window_height), pygame.RESIZABLE)

    def save_settings(self) -> None:
        save_app_config(self.config)

    def quit(self) -> None:
        self.running = False

    def _transform(self) -> Tuple[float, int, int]:
        sw, sh = self.screen.get_size()
        scale = min(sw / T.CANVAS_W, sh / T.CANVAS_H)
        ox = int((sw - T.CANVAS_W * scale) / 2)
        oy = int((sh - T.CANVAS_H * scale) / 2)
        return scale, ox, oy

    def translate_event(self, event: pygame.event.Event) -> pygame.event.Event:
        """Map window mouse coordinates onto the canvas."""
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            scale, ox, oy = self._transform()
            if scale == 1.0 and ox == 0 and oy == 0:
                return event
            d = dict(event.dict)
            x, y = event.pos
            d["pos"] = (int((x - ox) / scale), int((y - oy) / scale))
            if "rel" in d:
                d["rel"] = (int(d["rel"][0] / scale), int(d["rel"][1] / scale))
            return pygame.event.Event(event.type, d)
        return event

    # ------------------------------------------------------------------ loop
    def process_events(self, events: Iterable[pygame.event.Event]) -> None:
        for event in events:
            if event.type == pygame.QUIT:
                self.quit()
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                self.config.user.fullscreen = not self.config.user.fullscreen
                self.apply_display_settings()
                continue
            self.scene.handle_event(self.translate_event(event))

    def step_frame(self, dt: float, events: Optional[Iterable[pygame.event.Event]] = None) -> None:
        """One frame: events -> update -> draw -> present (used by ``run`` and by tests)."""
        self.process_events(pygame.event.get() if events is None else events)
        if not self.running:
            return
        self.scene.update(dt)
        self.scene.draw(self.canvas)
        self.present()
        self.frames += 1

    def present(self) -> None:
        sw, sh = self.screen.get_size()
        if (sw, sh) == (T.CANVAS_W, T.CANVAS_H):
            self.screen.blit(self.canvas, (0, 0))
        else:
            scale, ox, oy = self._transform()
            size = (max(1, int(T.CANVAS_W * scale)), max(1, int(T.CANVAS_H * scale)))
            self.screen.fill(T.BLACK)
            self.screen.blit(pygame.transform.smoothscale(self.canvas, size), (ox, oy))
        pygame.display.flip()

    def run(self) -> int:
        fps = self.config.app.target_fps
        try:
            while self.running:
                dt = min(0.25, self.clock.tick(fps) / 1000.0)
                self.step_frame(dt)
        finally:
            self.shutdown()
        return 0

    def shutdown(self) -> None:
        try:
            self.audio.shutdown()
        finally:
            pygame.quit()
