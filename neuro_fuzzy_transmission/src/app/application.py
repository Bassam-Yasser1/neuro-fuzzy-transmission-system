"""Pygame application shell: window, fixed-size canvas scaled to the window, scene switching,
settings persistence, audio manager and the main loop.

The screens draw onto a fixed 1280 x 720 canvas which is scaled (letter-boxed) to the actual
window or fullscreen surface; mouse positions are mapped back to canvas coordinates, so layout code
never has to care about the window size.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pygame

from src.app.driving_scene import DrivingScene
from src.app.profiles import Profile, ProfileStore
from src.app.scenes import MainMenuScene, ProfilesScene, ResultsScene, SettingsScene, SetupScene
from src.app.session import DrivingSession, SessionSetup
from src.audio.engine_audio import AudioManager
from src.hybrid.controller import mode_for_style
from src.hybrid.estimators import (DemandEstimator, NeuralDemandEstimator, create_estimator,
                                   resolve_model_path)
from src.neural_network.model import NeuralNetwork, try_load
from src.neural_network.personalization import LearningWorker, delete_profile_data, load_profile_model
from src.ui import theme as T
from src.utils import paths
from src.utils.config import (AUTO_MODE, AppConfig, load_app_config, load_hybrid_config, load_nn_config,
                              load_vehicle_config, save_app_config)
from src.utils.log import get_logger

log = get_logger(__name__)
TITLE = "Neuro-Fuzzy Automatic Transmission Simulator"


class App:
    def __init__(self, config: Optional[AppConfig] = None, headless: bool = False, audio: bool = True,
                 profiles: Optional[ProfileStore] = None, profile_models_dir: Optional[Path] = None) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        self.config = config or load_app_config()
        self.vehicle_cfg = load_vehicle_config()
        self.hybrid_cfg = load_hybrid_config()
        self.nn_cfg = load_nn_config()
        self.base_model: Optional[NeuralNetwork] = None
        if self.hybrid_cfg.estimator_type == "neural_network":
            self.base_model = try_load(resolve_model_path(self.hybrid_cfg))
            if self.base_model is None:
                log.warning("No trained base model at %s; driving with the heuristic estimator. "
                            "Run scripts/generate_dataset.py and scripts/train_nn.py.", self.hybrid_cfg.model_path)
        self.profile_models_dir = Path(profile_models_dir) if profile_models_dir else paths.PROFILE_MODELS_DIR
        self.learning = LearningWorker(self.base_model, self.nn_cfg.personalization, self.profile_models_dir)
        self.learning_status: Dict[str, str] = {}      # profile id -> "learning" | "updated" | "skipped: ..."
        self.style_before: Dict[str, Optional[float]] = {}   # profile id -> learned style before the last drive
        pygame.mixer.pre_init(44100, -16, 2, 512)
        pygame.init()
        self.canvas = pygame.Surface((T.CANVAS_W, T.CANVAS_H))
        self.screen: Optional[pygame.Surface] = None
        self.apply_display_settings()
        pygame.display.set_caption(TITLE)
        self.clock = pygame.time.Clock()
        eng = self.vehicle_cfg.engine
        self.audio = AudioManager(self.config.user, enabled=audio, idle_rpm=eng.idle_rpm, max_rpm=eng.max_safe_rpm)
        a = self.config.app
        self.default_setup = SessionSetup(a.default_road, a.default_mode, a.session_default_minutes, seed=0)
        self.last_setup = self.default_setup
        self.profiles = profiles if profiles is not None else ProfileStore.load()
        self._load_profile_setup()
        for p in self.profiles.profiles:               # base network retrained: rebuild the drivers' networks
            if self.learning.submit_rebase(p.id) is not None:
                self.learning_status[p.id] = "learning"
        self._seed = 0
        self.running = True
        self.frames = 0
        self.scenes = {
            "menu": MainMenuScene(self), "profiles": ProfilesScene(self), "setup": SetupScene(self),
            "driving": DrivingScene(self),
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

    # ------------------------------------------------------------------ driver profiles
    def _load_profile_setup(self) -> None:
        """Pre-fill the setup screen from the active profile's last choices (clamped to current limits)."""
        p = self.profiles.active
        if p is None:
            self.last_setup = self.default_setup
            return
        a = self.config.app
        minutes = min(a.session_max_minutes, max(a.session_min_minutes, p.duration_min))
        self.last_setup = SessionSetup(p.road, p.mode, minutes, seed=self.last_setup.seed)

    def create_profile(self, name: str) -> Profile:
        p = self.profiles.create(name, defaults=self.default_setup)
        self._load_profile_setup()
        return p

    def select_profile(self, profile_id: str) -> Profile:
        p = self.profiles.select(profile_id)
        self._load_profile_setup()
        return p

    def delete_profile(self, profile_id: str) -> None:
        self.profiles.delete(profile_id)
        delete_profile_data(profile_id, self.profile_models_dir)   # the profile's personal network + replay buffer
        self.learning_status.pop(profile_id, None)
        self._load_profile_setup()

    # ------------------------------------------------------------------ neural network per profile
    @property
    def uses_neural_network(self) -> bool:
        return self.base_model is not None

    def mode_for_style(self, style: Optional[float]) -> str:
        """Eco / Normal / Sport for a learned style (Normal until the profile has been trained)."""
        if style is None:
            return "normal"
        return mode_for_style(style, self.hybrid_cfg.style.auto_mode_thresholds)

    def session_estimator(self, mode: str = AUTO_MODE) -> DemandEstimator:
        """Estimator for the next drive - every mode uses the trained network for the demand.

        * Eco / Normal / Sport: the SHARED base network, never a profile's personal copy, so the fixed
          modes behave the same for every driver.  The session runs them with ``use_style=False``, so
          the network only supplies the demand and the learned style bias stays off.
        * Adaptive (``"auto"``): the active profile's personal network (a copy of the base model until
          the profile has been trained), demand and style - the car follows this driver.
        * When no trained model exists, every mode falls back to the pedal-based heuristic estimator
          (with a warning), so the game stays playable.
        """
        if self.base_model is None:
            return create_estimator(self.hybrid_cfg, allow_fallback=True)
        if mode != AUTO_MODE:
            return NeuralDemandEstimator(self.base_model)
        p = self.profiles.active
        model = load_profile_model(p.id, self.base_model, self.profile_models_dir) if p is not None else None
        return NeuralDemandEstimator(model if model is not None else self.base_model)

    def learn_from_session(self, session: DrivingSession) -> None:
        """Queue background fine-tuning of the active profile's network on this session."""
        p = self.profiles.active
        if p is None or not self.learning.available:
            return
        self.style_before[p.id] = p.learning.style
        fallback = p.learning.style if p.learning.style is not None else 0.5
        if self.learning.submit(p.id, session.drive_features(), session.dt, fallback) is not None:
            self.learning_status[p.id] = "learning"

    def poll_learning(self) -> None:
        """Apply finished fine-tuning jobs to the profile store (main thread only)."""
        for r in self.learning.poll():
            if not r.trained:
                self.learning_status[r.profile_id] = "skipped: " + r.message
                continue
            try:
                exists = self.profiles.record_learning(r.profile_id, r.learned_style, r.trained_sessions,
                                                       r.replay_samples, r.finished)
            except OSError as exc:
                log.warning("Could not save profile learning: %s", exc)
                exists = True
            if not exists:                            # profile deleted while it was training
                delete_profile_data(r.profile_id, self.profile_models_dir)
                continue
            self.learning_status[r.profile_id] = "updated"

    def remember_setup(self, setup: SessionSetup) -> None:
        try:
            self.profiles.remember_setup(setup)
        except OSError as exc:  # never block driving because the profile file is unwritable
            log.warning("Could not save profile setup: %s", exc)

    def record_session(self, session: DrivingSession) -> None:
        try:
            self.profiles.record_session(session.metrics)
        except OSError as exc:
            log.warning("Could not save profile statistics: %s", exc)
        self.learn_from_session(session)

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
        self.poll_learning()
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
            self.learning.shutdown(wait=True)          # finish saving a profile's model before exit
            self.poll_learning()
            self.audio.shutdown()
        finally:
            pygame.quit()
