"""Tests for step A.6: pedals, driving session, units, settings persistence, audio synthesis and the
Pygame application (run headless with SDL's dummy video/audio drivers)."""
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from src.app.pedals import Pedal
from src.app.session import DrivingSession, SessionSetup
from src.audio.engine_audio import AudioManager, synthesize_engine_loop
from src.simulation.engine import IgnitionState
from src.ui.units import format_duration, format_speed, kmh_to_unit
from src.utils.config import AppConfig, UserSettings, load_app_config, load_vehicle_config, save_app_config

VCFG = load_vehicle_config()


def _steps(session, n, throttle=None, brake=None):
    if throttle is not None:
        session.accelerator.press(throttle)
    if brake is not None:
        session.brake.press(brake)
    for _ in range(n):
        session.step()


class PedalTests(unittest.TestCase):
    def test_follows_pointer_while_held_and_springs_back(self):
        p = Pedal(250.0)
        p.press(80)
        p.update(1.0)
        self.assertEqual(p.value, 80.0)                      # held: no return
        p.release()
        p.update(0.1)
        self.assertAlmostEqual(p.value, 55.0)                # 250 %/s * 0.1 s
        p.update(1.0)
        self.assertEqual(p.value, 0.0)

    def test_clamped_and_validated(self):
        p = Pedal(250.0)
        p.press(150)
        self.assertEqual(p.value, 100.0)
        p.press(-5)
        self.assertEqual(p.value, 0.0)
        with self.assertRaises(ValueError):
            p.press(float("nan"))
        with self.assertRaises(ValueError):
            Pedal(0.0)
        with self.assertRaises(ValueError):
            p.update(-0.1)


class SessionSetupTests(unittest.TestCase):
    def test_validation(self):
        self.assertIsNone(SessionSetup("city", "normal", 5).validate(1, 30))
        self.assertIn("Duration", SessionSetup("city", "normal", 0).validate(1, 30))
        self.assertIn("Duration", SessionSetup("city", "normal", 31).validate(1, 30))
        self.assertIn("road", SessionSetup("desert", "normal", 5).validate(1, 30))
        self.assertIn("mode", SessionSetup("city", "race", 5).validate(1, 30))
        with self.assertRaises(ValueError):
            DrivingSession(SessionSetup("city", "normal", 0), VCFG)


class DrivingSessionTests(unittest.TestCase):
    def make(self, road="city", mode="normal", minutes=1):
        return DrivingSession(SessionSetup(road, mode, minutes, seed=1), VCFG)

    def test_starts_stationary_first_gear_ignition_off(self):
        s = self.make()
        st = s.state
        self.assertEqual((st.speed_kmh, st.gear, st.ignition), (0.0, 1, IgnitionState.OFF))
        self.assertEqual(s.remaining_s, 60.0)

    def test_ignition_off_prevents_movement_and_keys_toggle_it(self):
        s = self.make()
        _steps(s, 120, throttle=100)
        self.assertEqual(s.state.speed_kmh, 0.0)
        self.assertTrue(s.ignition_on())
        self.assertEqual(s.state.ignition, IgnitionState.OFF)        # STARTING begins on the next step
        _steps(s, 2)
        self.assertEqual(s.state.ignition, IgnitionState.STARTING)
        _steps(s, 120, throttle=100)
        self.assertEqual(s.state.ignition, IgnitionState.RUNNING)
        self.assertGreater(s.state.speed_kmh, 5.0)
        self.assertTrue(s.ignition_off())
        _steps(s, 2)
        self.assertEqual(s.state.engine_rpm, 0.0)

    def test_pause_freezes_time_physics_and_timer(self):
        s = self.make()
        s.ignition_on()
        _steps(s, 120, throttle=60)
        t, v = s.elapsed_s, s.state.speed_kmh
        s.toggle_pause()
        self.assertEqual(s.advance(1.0), 0)
        self.assertEqual((s.elapsed_s, s.state.speed_kmh), (t, v))
        self.assertFalse(s.ignition_on())                           # no commands while paused
        s.toggle_pause()
        self.assertEqual(s.advance(0.05), 3)                         # 0.05 s = 3 physics steps
        self.assertAlmostEqual(s.elapsed_s, t + 0.05, places=6)

    def test_advance_uses_fixed_steps_and_caps_catch_up(self):
        s = self.make()
        self.assertEqual(s.advance(1 / 120), 0)                      # not enough for a step yet
        self.assertEqual(s.advance(1 / 120), 1)
        self.assertEqual(s.advance(5.0), 6)                          # capped; backlog dropped
        self.assertEqual(s.advance(0.0), 0)

    def test_end_button_computes_results_from_actual_elapsed_time(self):
        s = self.make(minutes=5)
        s.ignition_on()
        _steps(s, 60 * 20, throttle=50)
        m = s.end("user")
        self.assertTrue(s.ended)
        self.assertAlmostEqual(m["elapsed_s"], 20.0, places=3)
        self.assertEqual(m["requested_duration_s"], 300.0)
        self.assertEqual(m["end_reason"], "user")
        self.assertGreater(m["distance_km"], 0.0)
        self.assertGreater(m["fuel_used_l"], 0.0)
        self.assertIsNotNone(m["l_per_100km"])
        self.assertIsNotNone(s.result)
        self.assertEqual(s.step(), s.state)                           # no more stepping after the end
        self.assertEqual(s.end("user"), m)                            # idempotent

    def test_timer_expiry_ends_the_session(self):
        s = self.make(minutes=1)
        _steps(s, 60 * 60 + 5)
        self.assertTrue(s.ended)
        self.assertEqual(s.end_reason, "timer")
        self.assertAlmostEqual(s.metrics["elapsed_s"], 60.0, places=3)

    def test_ending_immediately_gives_na_consumption(self):
        s = self.make()
        m = s.end("user")
        self.assertIsNone(m["l_per_100km"])
        self.assertEqual(m["distance_km"], 0.0)

    def test_reset_restores_the_initial_state_and_clears_statistics(self):
        s = self.make()
        s.ignition_on()
        _steps(s, 60 * 15, throttle=70)
        self.assertGreater(s.controller.safety.stats()["accepted_upshifts"], 0)
        s.reset()
        self.assertEqual((s.state.time_s, s.state.gear, s.state.ignition), (0.0, 1, IgnitionState.OFF))
        self.assertEqual(s.controller.safety.stats()["accepted_upshifts"], 0)
        self.assertEqual(s.accelerator.value, 0.0)
        self.assertFalse(s.ended)

    def test_pedals_spring_back_inside_the_physics_step(self):
        s = self.make()
        s.ignition_on()
        _steps(s, 120, throttle=100)
        s.accelerator.release()
        _steps(s, 60)
        self.assertEqual(s.accelerator.value, 0.0)
        self.assertEqual(s.state.throttle_request_pct, 0.0)

    def test_braking_in_game_downshifts_gradually(self):
        s = self.make(road="highway", minutes=5)
        s.ignition_on()
        s.accelerator.press(80)
        for _ in range(60 * 60):
            s.step()
            if s.state.gear == 4 and not s.state.shifting:
                break
        self.assertEqual(s.state.gear, 4)
        s.accelerator.release()
        gears = [s.state.gear]
        s.brake.press(50)
        for _ in range(60 * 25):
            s.step()
            if s.state.gear != gears[-1]:
                gears.append(s.state.gear)
        self.assertEqual(gears, [4, 3, 2, 1])
        self.assertEqual(s.controller.safety.standstill_resets, 0)

    def test_road_gradient_is_fed_from_the_selected_road(self):
        s = self.make(road="mountain", minutes=10)
        s.ignition_on()
        grads = set()
        s.accelerator.press(90)
        for _ in range(60 * 120):
            s.step()
            grads.add(round(s.state.road_gradient_deg))
        self.assertGreater(len(grads), 2)                             # mountain road really slopes


class UnitTests(unittest.TestCase):
    def test_conversions(self):
        self.assertAlmostEqual(kmh_to_unit(100.0, "mph"), 62.137, places=2)
        self.assertEqual(kmh_to_unit(100.0, "kmh"), 100.0)
        self.assertEqual(format_speed(100.0, "kmh"), "100 km/h")
        self.assertEqual(format_speed(160.9344, "mph"), "100 mph")
        self.assertEqual(format_duration(125), "02:05")
        with self.assertRaises(ValueError):
            kmh_to_unit(1.0, "knots")


class SettingsPersistenceTests(unittest.TestCase):
    def test_round_trip_and_corrupt_file_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "settings.json"
            cfg = AppConfig(user=UserSettings(audio_volume=0.25, audio_muted=True, fullscreen=False, speed_unit="mph"))
            save_app_config(cfg, path)
            loaded = load_app_config(path)
            self.assertEqual(loaded.user, cfg.user)
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(load_app_config(path).user, UserSettings())


class AudioTests(unittest.TestCase):
    def test_synthesised_loop_is_seamless_and_in_range(self):
        for rpm in (800, 3000, 6000):
            arr = synthesize_engine_loop(rpm, sample_rate=22050, channels=2)
            self.assertEqual(arr.dtype, np.int16)
            self.assertEqual(arr.shape[1], 2)
            self.assertLess(np.abs(arr).max(), 32767 * 0.85)
            self.assertGreater(np.abs(arr).max(), 32767 * 0.5)
            # a seamless loop: the waveform at the loop end continues smoothly into its start
            self.assertLess(abs(int(arr[-1, 0]) - int(arr[0, 0])), 32767 * 0.3)

    def test_manager_runs_with_dummy_driver_or_degrades_gracefully(self):
        pygame.init()
        am = AudioManager(UserSettings(), assets_dir=Path(tempfile.gettempdir()) / "no_such_audio_dir")
        s = DrivingSession(SessionSetup("city", "normal", 1), VCFG)
        am.update(s.state)                                           # engine OFF: nothing plays
        s.ignition_on()
        for _ in range(90):
            s.step()
            am.update(s.state)
        if am.available:
            w = am.band_weights(1300.0)
            self.assertAlmostEqual(sum(w), 1.0)
            self.assertTrue(am.synthesized)
            self.assertTrue(am.missing_assets)
        am.pause()
        am.resume()
        am.stop_engine()
        am.set_disabled = None
        am.shutdown()
        self.assertFalse(am.available)


class ApplicationFlowTests(unittest.TestCase):
    """Drive the real App through every screen with synthetic events (headless)."""

    @classmethod
    def setUpClass(cls):
        from src.app.application import App
        cls.app = App(headless=True, audio=False)

    @classmethod
    def tearDownClass(cls):
        cls.app.shutdown()

    def click(self, pos):
        self.app.step_frame(1 / 60, [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1)])
        self.app.step_frame(1 / 60, [pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=1)])

    def key(self, k):
        self.app.step_frame(1 / 60, [pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")])

    def test_full_user_journey(self):
        app = self.app
        app.switch("menu")
        app.step_frame(1 / 60, [])
        self.assertEqual(app.scene_name, "menu")
        self.click(app.scenes["menu"].buttons[0].rect.center)
        self.assertEqual(app.scene_name, "setup")
        setup = app.scenes["setup"]
        self.click((setup.road.cells[1].centerx, setup.road.rect.centery))         # highway
        self.click((setup.mode.cells[0].centerx, setup.mode.rect.centery))         # eco
        self.click(setup.duration.buttons[1][0].rect.center)                      # -1 minute
        self.click(setup.start.rect.center)
        self.assertEqual(app.scene_name, "driving")
        drv = app.scenes["driving"]
        self.assertEqual((drv.session.setup.road, drv.session.setup.mode, drv.session.setup.duration_min),
                         ("highway", "eco", 4))
        self.assertEqual(drv.session.state.ignition, IgnitionState.OFF)
        self.key(pygame.K_i)
        for _ in range(80):
            app.step_frame(1 / 60, [])
        self.assertEqual(drv.session.state.ignition, IgnitionState.RUNNING)
        acc = drv.dashboard.accel_slider.rect
        app.step_frame(1 / 60, [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(acc.x + acc.w * 3 // 4, acc.centery), button=1)])
        for _ in range(60 * 8):
            app.step_frame(1 / 60, [])
        self.assertGreater(drv.session.state.speed_kmh, 20.0)
        app.step_frame(1 / 60, [pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(acc.x, acc.centery), button=1)])
        self.key(pygame.K_ESCAPE)                                                  # pause
        self.assertTrue(drv.session.paused)
        t = drv.session.elapsed_s
        for _ in range(30):
            app.step_frame(1 / 60, [])
        self.assertEqual(drv.session.elapsed_s, t)
        self.key(pygame.K_ESCAPE)                                                  # resume
        self.assertFalse(drv.session.paused)
        self.click(drv.dashboard.end_button.rect.center)                           # red End button
        self.assertEqual(app.scene_name, "results")
        res = app.scenes["results"]
        self.assertEqual(set(res.graphs), {"speed", "rpm", "gear"})
        self.assertGreater(res.session.metrics["distance_km"], 0.0)
        self.click(res.again.rect.center)
        self.assertEqual(app.scene_name, "setup")                                  # prefilled
        self.assertEqual((setup.road.value, setup.mode.value, setup.duration.value), ("highway", "eco", 4))
        self.click(setup.back.rect.center)
        self.assertEqual(app.scene_name, "menu")
        self.click(app.scenes["menu"].buttons[1].rect.center)
        self.assertEqual(app.scene_name, "settings")
        st = app.scenes["settings"]
        self.click((st.unit.cells[1].centerx, st.unit.rect.centery))
        self.assertEqual(app.config.user.speed_unit, "mph")
        self.click((st.unit.cells[0].centerx, st.unit.rect.centery))
        self.key(pygame.K_ESCAPE)
        self.assertEqual(app.scene_name, "menu")

    def test_timer_expiry_opens_results_and_pause_menu_reset_works(self):
        app = self.app
        app.last_setup = SessionSetup("city", "sport", 1, seed=3)
        app.switch("driving", setup=app.last_setup)
        drv = app.scenes["driving"]
        self.key(pygame.K_ESCAPE)
        self.click(drv.pause_buttons[1].rect.center)                                # reset session
        self.assertFalse(drv.session.paused)
        self.assertLess(drv.session.elapsed_s, 0.05)                 # fresh session (one frame may have run)
        for _ in range(60 * 60 + 10):
            app.step_frame(1 / 60, [])
            if app.scene_name != "driving":
                break
        self.assertEqual(app.scene_name, "results")
        self.assertEqual(app.scenes["results"].session.end_reason, "timer")
        self.assertAlmostEqual(app.scenes["results"].session.metrics["elapsed_s"], 60.0, places=3)

    def test_window_scaling_maps_mouse_coordinates(self):
        app = self.app
        app.screen = pygame.display.set_mode((640, 360))
        ev = app.translate_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(320, 180), button=1))
        self.assertEqual(ev.pos, (640, 360))
        app.present()
        app.apply_display_settings()

    def test_every_scene_draws_without_error(self):
        app = self.app
        for name in ("menu", "setup", "settings", "results"):
            app.switch(name) if name != "results" else app.switch(name, session=None)
            app.step_frame(1 / 60, [])
        app.switch("menu")


if __name__ == "__main__":
    unittest.main()
