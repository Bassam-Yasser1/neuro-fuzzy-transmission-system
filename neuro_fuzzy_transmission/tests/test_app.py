"""Tests for step A.6: pedals, driving session, units, settings persistence, audio synthesis and the
Pygame application (run headless with SDL's dummy video/audio drivers)."""
import os
import tempfile
import time
import dataclasses
import unittest
from unittest import mock
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from src.app.pedals import Pedal
from src.app.profiles import MAX_NAME_LENGTH, MAX_PROFILES, ProfileError, ProfileStore
from src.app.session import DrivingSession, SessionSetup
from src.audio.brake_synth import BrakeSynth
from src.audio.engine_audio import AudioManager
from src.audio.engine_samples import SampleEngine, make_seamless
from src.audio.engine_synth import EngineInput, EngineSynth, render_to_array
from src.audio.engine_v8 import V8Engine
from src.audio.render_process import V8Process
from src.utils import paths
from src.hybrid.estimators import HeuristicDemandEstimator, NeuralDemandEstimator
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
        self.assertFalse(s.ignition_off())                          # refused while moving
        self.assertFalse(s.toggle_ignition())
        _steps(s, 2)
        self.assertEqual(s.state.ignition, IgnitionState.RUNNING)
        s.accelerator.release()
        _steps(s, 3000, brake=100)                                  # come to a stop
        self.assertLess(s.state.speed_kmh, 1.0)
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
            if s.state.gear == 5 and not s.state.shifting:
                break
        self.assertEqual(s.state.gear, 5)
        s.accelerator.release()
        gears = [s.state.gear]
        s.brake.press(50)
        for _ in range(60 * 25):
            s.step()
            if s.state.gear != gears[-1]:
                gears.append(s.state.gear)
        self.assertEqual(gears, [5, 4, 3, 2, 1])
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
    SR = 22050

    def _render(self, p, seconds=1.5, synth=None):
        synth = synth or EngineSynth(self.SR)
        a = render_to_array(synth, [(p, int(seconds * self.SR / 512))], block=512)
        return a, synth

    @staticmethod
    def _rms(a):
        return float(np.sqrt(np.mean(a ** 2)))

    def test_pitch_follows_rpm(self):
        for rpm in (900, 2400, 5000):
            a, _ = self._render(EngineInput("run", rpm, 1.0, 0.8))
            x = a[self.SR // 2:, 0]
            x = x - x.mean()
            ac = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * len(x))) ** 2)
            firing = rpm / 30.0                                   # 4-cyl 4-stroke: 2 firings / rev
            lo, hi = int(self.SR / (firing * 1.3)), int(self.SR / (firing * 0.7))
            lag = lo + int(np.argmax(ac[lo:hi]))
            self.assertAlmostEqual(self.SR / lag, firing, delta=firing * 0.03)

    def test_throttle_rpm_and_state_shape_the_sound(self):
        idle, _ = self._render(EngineInput("run", 800, 0.0, 0.0))
        wot_low, _ = self._render(EngineInput("run", 1500, 1.0, 0.9))
        wot_high, _ = self._render(EngineInput("run", 5500, 1.0, 0.9))
        overrun, _ = self._render(EngineInput("run", 3000, 0.0, 0.0))
        off, _ = self._render(EngineInput("off"))
        self.assertGreater(self._rms(wot_low), 1.8 * self._rms(idle))
        self.assertGreater(self._rms(wot_high), self._rms(wot_low))
        self.assertLess(self._rms(overrun), 0.5 * self._rms(wot_low))
        self.assertEqual(self._rms(off), 0.0)
        for a in (idle, wot_low, wot_high, overrun):
            self.assertEqual(a.dtype, np.float32)
            self.assertLessEqual(np.abs(a).max(), 1.0)
            steps = np.abs(np.diff(a[:, 0]))
            at_seams = steps[511::512]                                  # block boundaries
            self.assertLessEqual(at_seams.max(), steps.max() * 0.999 + 1e-6)  # no clicks between blocks
            self.assertLess(np.percentile(at_seams, 99), np.percentile(steps, 99.9) + 1e-6)

    def test_crank_catch_and_spin_down(self):
        crank, synth = self._render(EngineInput("crank"), seconds=0.8)
        self.assertGreater(self._rms(crank), 0.01)                     # starter + compression
        self.assertLess(synth.audible_rpm, 400)
        self._render(EngineInput("run", 800), seconds=0.25, synth=synth)
        self.assertGreater(synth.audible_rpm, 900)                     # start flare above idle
        self._render(EngineInput("run", 800), seconds=2.5, synth=synth)
        self.assertAlmostEqual(synth.audible_rpm, 800, delta=40)
        tail, _ = self._render(EngineInput("off"), seconds=3.0, synth=synth)
        self.assertEqual(synth.audible_rpm, 0.0)                       # spun down
        n = len(tail)
        self.assertLess(self._rms(tail[-n // 4:]), 0.05 * self._rms(tail[: n // 10]) + 1e-6)

    def test_sport_turbo_blow_off_and_overrun_pops(self):
        synth = EngineSynth(self.SR, sport=True)
        self._render(EngineInput("run", 5000, 1.0, 0.9), seconds=2.0, synth=synth)
        self.assertGreater(synth._boost, 0.5)                          # spooled up under load
        fired = []
        for _ in range(int(0.6 * self.SR / 512)):
            synth.render(512, EngineInput("run", 4800, 0.0, 0.0))
            fired.append(synth._bov)
        self.assertGreater(max(fired), 0.5)                            # blow-off valve on lift
        self.assertLess(synth._boost, 0.1)
        calm = EngineSynth(self.SR, sport=False)
        self._render(EngineInput("run", 5000, 1.0, 0.9), seconds=1.0, synth=calm)
        self.assertEqual(calm._boost, 0.0)

    @staticmethod
    def _write_loop(path, rpm, sr, seconds=1.0):
        import wave
        t = np.arange(int(sr * seconds)) / sr
        f = rpm / 30.0
        x = 0.5 * np.sin(2 * np.pi * f * t) + 0.2 * np.sin(4 * np.pi * f * t)
        pcm = (x * 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())

    def test_recordings_are_pitch_shifted_and_cross_faded(self):
        sr = self.SR
        with tempfile.TemporaryDirectory() as d:
            for rpm in (1000, 3000, 5000):
                self._write_loop(Path(d) / f"on_{rpm}.wav", rpm, sr)
                self._write_loop(Path(d) / f"off_{rpm}.wav", rpm, sr)
            eng = SampleEngine(Path(d), sample_rate=sr)
            self.assertEqual(len(eng.files), 6)
            self.assertEqual(eng._weights(eng.on, 2000), [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0])
            for rpm in (1500, 4000):                                   # between recordings
                eng.reset()
                a = render_to_array(eng, [(EngineInput("run", rpm, 1.0, 0.8), int(1.5 * sr / 512))], 512)
                x = a[sr // 2:, 0]
                spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                peak = np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spec)]
                self.assertAlmostEqual(peak, rpm / 30.0, delta=rpm / 30.0 * 0.03)
            on_lvl = self._rms(render_to_array(eng, [(EngineInput("run", 3000, 1.0, 0.8), 40)], 512)[10000:])
            off_lvl = self._rms(render_to_array(eng, [(EngineInput("run", 3000, 0.0, 0.0), 40)], 512)[10000:])
            self.assertGreater(on_lvl, off_lvl)
            tail = render_to_array(eng, [(EngineInput("off"), int(3 * sr / 512))], 512)
            self.assertLess(self._rms(tail[-sr // 2:]), 1e-3)          # spun down and faded out

    def test_make_seamless_removes_loop_click(self):
        x = np.linspace(-0.8, 0.8, 4000, dtype=np.float32)[:, None].repeat(2, axis=1)   # ramp: big jump at wrap
        y = make_seamless(x, 22050)
        self.assertLess(abs(float(y[-1, 0] - y[0, 0])), 0.05)

    def test_manager_runs_with_dummy_driver_or_degrades_gracefully(self):
        pygame.init()
        am = AudioManager(UserSettings(), assets_dir=Path(tempfile.gettempdir()) / "no_such_audio_dir")
        s = DrivingSession(SessionSetup("city", "normal", 1), VCFG)
        am.update(s.state)                                           # engine OFF: silence
        s.ignition_on()
        for _ in range(90):
            s.step()
            am.update(s.state)
        if am.available:
            self.assertTrue(am.synthesized)
            self.assertEqual(am._input.mode, "run")
        am.pause()
        am.resume()
        am.stop_engine()
        am.shutdown()
        self.assertFalse(am.available)

    def _brake(self, brake, kmh, synth=None, blocks=20, n=2048):
        synth = synth or BrakeSynth(44100)
        return np.concatenate([synth.render(n, brake, kmh / 3.6) for _ in range(blocks)])

    def test_only_hard_braking_at_speed_is_heard(self):
        for brake, kmh in ((0, 100), (50, 100), (100, 0), (100, 5)):
            self.assertEqual(self._rms(self._brake(brake, kmh)), 0.0, (brake, kmh))
        hard, medium = self._brake(100, 100), self._brake(75, 100)
        self.assertGreater(self._rms(hard), 1.5 * self._rms(medium))
        self.assertGreater(self._rms(medium), 0.005)
        self.assertLess(float(np.abs(hard).max()), 0.6)              # restrained, leaves headroom

    def test_brake_sound_bites_then_settles_and_fades_smoothly(self):
        synth = BrakeSynth(44100)
        x = self._brake(100, 100, synth, blocks=44)
        self.assertGreater(self._rms(x[4410:17640]), 1.1 * self._rms(x[-44100:]))
        tail = self._brake(0, 100, synth, blocks=30)
        self.assertLess(abs(float(tail[0, 0] - x[-1, 0])), 0.1)      # no click at the block boundary
        self.assertEqual(self._rms(tail[-2048:]), 0.0)
        self._brake(100, 100, synth, blocks=3)
        synth.reset()
        self.assertEqual(self._rms(self._brake(0, 100, synth, blocks=1)), 0.0)

    EXHAUST = paths.ASSETS_DIR / "audio" / "exhaust"

    def test_v8_is_rich_follows_rpm_and_throttle(self):
        sr = 44100
        eng = V8Engine(self.EXHAUST, sr)
        levels = {}
        for rpm, throttle in ((2400, 1.0), (4800, 1.0), (4800, 0.0)):
            eng.reset()
            x = render_to_array(eng, [(EngineInput("run", rpm, throttle, 0.9 * throttle), 60)], 2048)[sr:, 0]
            levels[rpm, throttle] = self._rms(x)
            spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
            f = np.fft.rfftfreq(len(x), 1 / sr)
            order = f / (rpm / 120.0)                                   # everything sits on engine half-orders
            near = np.abs(order - np.rint(order)) < 0.15
            band = (f > 30) & (f < 600)
            self.assertGreater(spec[band & near].sum(), 0.8 * spec[band].sum())
            if throttle:                                                # not a hum: real upper harmonics
                self.assertGreater(spec[f > 800].sum(), 0.05 * spec.sum())
        self.assertGreater(levels[4800, 1.0], 1.5 * levels[4800, 0.0])

    def test_v8_states_shift_cut_and_blocks(self):
        sr = 44100
        eng = V8Engine(self.EXHAUST, sr)
        self.assertEqual(self._rms(eng.render(1024, EngineInput("off"))), 0.0)
        self.assertGreater(self._rms(render_to_array(eng, [(EngineInput("crank"), 30)], 1024)), 0.01)
        pull = EngineInput("run", 5000, 1.0, 0.9)
        render_to_array(eng, [(pull, 80)], 1024)
        self.assertGreater(eng._boost, 0.5)
        eng.render(1024, EngineInput("run", 5000, 1.0, 0.0, shifting=True))
        self.assertGreater(eng._bov, 0.3)                               # blow-off valve on the shift
        render_to_array(eng, [(EngineInput("run", 4000, 1.0, 0.0, shifting=True), 8)], 1024)
        self.assertLess(eng._drive, 0.2)                                # ignition cut
        tail = render_to_array(eng, [(EngineInput("off"), 200)], 1024)
        self.assertEqual(self._rms(tail[-sr:]), 0.0)
        # the block size must not change the sound's continuity
        eng.reset()
        a = render_to_array(eng, [(EngineInput("run", 3000, 0.5, 0.5), 300)], 512)
        steps = np.abs(np.diff(a[sr // 2:, 0]))
        seams = np.abs(np.diff(a[:, 0]))[511::512][50:]
        self.assertLess(np.percentile(seams, 95), 1.5 * np.percentile(steps, 95))

    def test_v8_process_matches_local_engine_and_survives_a_crash(self):
        p = EngineInput("run", 3000, 1.0, 0.8)
        proc = V8Process(self.EXHAUST, 22050)
        try:
            local = V8Engine(self.EXHAUST, 22050)
            for _ in range(3):
                np.testing.assert_allclose(proc.render(1024, p), local.render(1024, p), atol=1e-6)
            proc._proc.kill()
            proc._proc.wait()
            self.assertEqual(proc.render(1024, p).shape, (1024, 2))     # falls back in-process
            self.assertIsNotNone(proc._local)
        finally:
            proc.close()

    def test_manager_prefers_recordings(self):
        pygame.init()
        with tempfile.TemporaryDirectory() as d:
            for rpm in (1000, 4000):
                self._write_loop(Path(d) / f"on_{rpm}.wav", rpm, 44100, seconds=0.5)
            am = AudioManager(UserSettings(), assets_dir=Path(d))
            if am.available:
                self.assertFalse(am.synthesized)
                self.assertEqual(len(am.recordings), 2)
            am.shutdown()


class ProfileStoreTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "profiles.json"

    def tearDown(self):
        self._dir.cleanup()

    def test_create_select_rename_delete_and_persist(self):
        store = ProfileStore.load(self.path)
        self.assertEqual((store.profiles, store.active), ([], None))
        a = store.create("  Alice   Smith ")
        self.assertEqual(a.name, "Alice Smith")                   # whitespace collapsed
        self.assertIs(store.active, a)                            # new profile becomes active
        b = store.create("Bob", defaults=SessionSetup("mountain", "sport", 7))
        self.assertEqual((b.road, b.mode, b.duration_min), ("mountain", "sport", 7))
        store.select(a.id)
        store.rename(b.id, "Robert")
        loaded = ProfileStore.load(self.path)
        self.assertEqual([p.name for p in loaded.profiles], ["Alice Smith", "Robert"])
        self.assertEqual(loaded.active.name, "Alice Smith")
        loaded.delete(a.id)                                       # deleting the active one picks another
        self.assertEqual(loaded.active.name, "Robert")
        loaded.delete(b.id)
        self.assertIsNone(ProfileStore.load(self.path).active)

    def test_name_validation_and_limits(self):
        store = ProfileStore.load(self.path)
        store.create("Alice")
        for bad in ("", "   ", "x" * (MAX_NAME_LENGTH + 1), "ALICE", "tab\x00"):
            with self.assertRaises(ProfileError, msg=bad):
                store.create(bad)
        with self.assertRaises(ProfileError):
            store.rename("no-such-id", "Zed")
        for i in range(MAX_PROFILES - 1):
            store.create(f"Driver {i}")
        with self.assertRaises(ProfileError):
            store.create("One too many")

    def test_setup_and_session_statistics_are_per_profile(self):
        store = ProfileStore.load(self.path)
        a = store.create("Alice")
        store.remember_setup(SessionSetup("highway", "eco", 12))
        store.record_session({"distance_km": 1.5, "fuel_used_l": 0.1, "elapsed_s": 60.0})
        store.record_session({"distance_km": 0.5, "fuel_used_l": 0.05, "elapsed_s": 30.0})
        b = store.create("Bob")
        store.record_session({"distance_km": 9.0, "fuel_used_l": 1.0, "elapsed_s": 600.0})
        a = ProfileStore.load(self.path).get(a.id)
        self.assertEqual((a.road, a.mode, a.duration_min), ("highway", "eco", 12))
        self.assertEqual(a.stats.sessions, 2)
        self.assertAlmostEqual(a.stats.distance_km, 2.0)
        self.assertAlmostEqual(a.stats.drive_time_s, 90.0)
        self.assertEqual(ProfileStore.load(self.path).get(b.id).stats.sessions, 1)

    def test_corrupt_or_invalid_file_is_forgiving(self):
        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(ProfileStore.load(self.path).profiles, [])
        self.path.write_text('{"active": "zzz", "profiles": [{"id": "1", "name": "Ok", "road": "moon"},'
                             ' {"id": "2", "name": ""}, {"name": "no id"}, {"id": "3", "name": "ok"}]}',
                             encoding="utf-8")
        store = ProfileStore.load(self.path)
        self.assertEqual([p.name for p in store.profiles], ["Ok"])   # blank, id-less and duplicate skipped
        self.assertEqual(store.profiles[0].road, "city")              # invalid road falls back
        self.assertIsNone(store.active)                               # unknown active id dropped


class ApplicationFlowTests(unittest.TestCase):
    """Drive the real App through every screen with synthetic events (headless)."""

    @classmethod
    def setUpClass(cls):
        from src.app.application import App
        cls._profiles_dir = tempfile.TemporaryDirectory()
        cls.profiles_path = Path(cls._profiles_dir.name) / "profiles.json"
        cls.app = App(headless=True, audio=False, profiles=ProfileStore.load(cls.profiles_path),
                      profile_models_dir=Path(cls._profiles_dir.name) / "models")

    @classmethod
    def tearDownClass(cls):
        cls.app.shutdown()
        cls._profiles_dir.cleanup()

    def type_text(self, text):
        self.app.step_frame(1 / 60, [pygame.event.Event(pygame.TEXTINPUT, text=text)])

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
        if app.profiles.active is None:                      # no driver yet: START goes via profiles
            self.click(app.scenes["menu"].buttons[0].rect.center)
            self.assertEqual(app.scene_name, "profiles")
            prof = app.scenes["profiles"]
            self.click(prof.name_input.rect.center)
            self.type_text("Journey")
            self.app.step_frame(1 / 60, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0, unicode="\r")])
            self.assertEqual(app.profiles.active.name, "Journey")
            self.click(prof.done_btn.rect.center)              # CONTINUE -> setup
        else:
            self.click(app.scenes["menu"].buttons[0].rect.center)
        self.assertEqual(app.scene_name, "setup")
        driver = app.profiles.active
        sessions_before = driver.stats.sessions
        setup = app.scenes["setup"]
        self.click((setup.road.cells[1].centerx, setup.road.rect.centery))         # highway
        self.assertEqual([k for k, _ in setup.mode.options], ["eco", "normal", "sport", "auto"])
        self.click((setup.mode.cells[3].centerx, setup.mode.rect.centery))         # Adaptive (driver's NN)
        self.assertEqual(setup.mode.value, "auto")
        self.click((setup.mode.cells[0].centerx, setup.mode.rect.centery))         # eco
        self.click(setup.duration.buttons[1][0].rect.center)                      # -1 minute
        self.click(setup.start.rect.center)
        self.assertEqual(app.scene_name, "driving")
        drv = app.scenes["driving"]
        self.assertEqual((drv.session.setup.road, drv.session.setup.mode, drv.session.setup.duration_min),
                         ("highway", "eco", 4))
        self.assertEqual(drv.session.active_mode, "eco")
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
        self.assertEqual(driver.stats.sessions, sessions_before + 1)            # credited to the driver
        self.assertGreater(driver.stats.distance_km, 0.0)
        saved = ProfileStore.load(self.profiles_path).get(driver.id)
        self.assertEqual((saved.road, saved.mode, saved.duration_min), ("highway", "eco", 4))
        self.click(res.again.rect.center)
        self.assertEqual(app.scene_name, "setup")                                  # prefilled
        self.assertEqual((setup.road.value, setup.mode.value, setup.duration.value), ("highway", "eco", 4))
        self.click(setup.back.rect.center)
        self.assertEqual(app.scene_name, "menu")
        self.click(app.scenes["menu"].buttons[2].rect.center)
        self.assertEqual(app.scene_name, "settings")
        st = app.scenes["settings"]
        self.click((st.unit.cells[1].centerx, st.unit.rect.centery))
        self.assertEqual(app.config.user.speed_unit, "mph")
        self.click((st.unit.cells[0].centerx, st.unit.rect.centery))
        self.key(pygame.K_ESCAPE)
        self.assertEqual(app.scene_name, "menu")

    def test_each_profile_learns_its_own_network(self):
        """A finished drive fine-tunes the active profile's own network in the background."""
        app = self.app
        if not app.uses_neural_network:
            self.skipTest("no trained base model")
        p = app.create_profile("Learner")
        self.assertIsNone(p.learning.style)
        est = app.session_estimator()
        self.assertIsNone(est.learned_style)                  # untrained profile: base-model copy
        s = DrivingSession(SessionSetup("city", "normal", 2, seed=1), app.vehicle_cfg, app.hybrid_cfg, estimator=est)
        s.ignition_on()
        for i in range(60 * 70):                              # 70 s of hard accelerate / brake cycles
            phase = (i // 60) % 10
            if phase < 6:
                s.accelerator.press(100.0)
            else:
                s.accelerator.release()
            if phase >= 8:
                s.brake.press(80.0)
            else:
                s.brake.release()
            s.step()
        s.end("user")
        app.record_session(s)
        self.assertEqual(app.learning_status.get(p.id), "learning")
        for _ in range(600):
            if not app.learning.busy(p.id):
                break
            time.sleep(0.05)
        app.poll_learning()
        self.assertEqual(app.learning_status.get(p.id), "updated")
        self.assertEqual(p.learning.sessions, 1)
        self.assertIsNotNone(p.learning.style)
        self.assertTrue((app.profile_models_dir / p.id / "model.json").exists())
        est2 = app.session_estimator()
        self.assertAlmostEqual(est2.learned_style, p.learning.style, places=3)
        fixed = app.session_estimator("sport")               # fixed modes: the SHARED base network
        self.assertIsInstance(fixed, NeuralDemandEstimator)
        self.assertIs(fixed.model, app.base_model)            # not the profile's personal copy
        self.assertIsNone(fixed.learned_style)
        for m in ("eco", "normal"):
            self.assertIs(app.session_estimator(m).model, app.base_model)
        fs = DrivingSession(SessionSetup("city", "sport", 2, seed=1), app.vehicle_cfg, app.hybrid_cfg, estimator=fixed)
        fs.ignition_on()
        for _ in range(60 * 3):
            fs.accelerator.press(100.0)
            fs.step()
        self.assertIsNone(fs.style)
        self.assertEqual((fs.active_mode, fs.last_output.style_bias), ("sport", 0.0))
        adaptive = DrivingSession(SessionSetup("city", "auto", 2, seed=1), app.vehicle_cfg, app.hybrid_cfg,
                                  estimator=est2)
        self.assertAlmostEqual(adaptive.style, p.learning.style, places=3)   # starts from the learned style
        self.assertEqual(ProfileStore.load(self.profiles_path).get(p.id).learning.sessions, 1)
        app.switch("results", session=s)                      # indicator renders without errors
        app.step_frame(1 / 60, [])
        app.switch("profiles")
        app.step_frame(1 / 60, [])
        app.delete_profile(p.id)
        self.assertFalse((app.profile_models_dir / p.id).exists())

    def test_fixed_modes_fall_back_to_heuristic_without_model(self):
        """No trained model file: every mode (fixed and Adaptive) drives with the pedal heuristic."""
        from src.app.application import App
        from src.utils.config import load_hybrid_config
        missing = Path(self._profiles_dir.name) / "no_such_model.json"
        cfg = dataclasses.replace(load_hybrid_config(), estimator_type="neural_network", model_path=str(missing))
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("src.app.application.load_hybrid_config", return_value=cfg):
            app = App(headless=True, audio=False, profiles=ProfileStore.load(Path(d) / "profiles.json"),
                      profile_models_dir=Path(d) / "models")
            try:
                self.assertIsNone(app.base_model)
                self.assertFalse(app.uses_neural_network)
                for m in ("eco", "normal", "sport", "auto"):
                    with self.assertLogs("src.hybrid.estimators", level="WARNING"):
                        est = app.session_estimator(m)
                    self.assertIsInstance(est, HeuristicDemandEstimator)
            finally:
                app.learning.shutdown(wait=True)   # not app.shutdown(): pygame.quit() would break the shared App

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

    def test_profiles_screen_create_switch_rename_delete(self):
        app = self.app
        app.switch("menu")
        self.click(app.scenes["menu"].buttons[1].rect.center)
        self.assertEqual(app.scene_name, "profiles")
        prof = app.scenes["profiles"]
        start = len(app.profiles.profiles)
        for name in ("Screen A", "Screen B"):
            self.click(prof.name_input.rect.center)
            self.type_text(name)
            self.click(prof.create_btn.rect.center)
        self.assertEqual(len(app.profiles.profiles), start + 2)
        self.assertEqual(app.profiles.active.name, "Screen B")
        self.click(prof.name_input.rect.center)                 # duplicate name is refused on screen
        self.type_text("screen a")
        self.click(prof.create_btn.rect.center)
        self.assertFalse(prof.message_ok)
        self.assertEqual(len(app.profiles.profiles), start + 2)
        a_row = prof.row_rects()[start]                         # pick "Screen A"; setup follows the profile
        app.profiles.get(app.profiles.profiles[start].id).mode = "sport"
        self.click(a_row.center)
        self.assertEqual(app.profiles.active.name, "Screen A")
        self.assertEqual(app.last_setup.mode, "sport")
        prof.name_input.value = ""
        self.click(prof.name_input.rect.center)
        self.type_text("Renamed A")
        self.click(prof.rename_btn.rect.center)
        self.assertEqual(app.profiles.active.name, "Renamed A")
        self.click(prof.delete_btn.rect.center)                 # first click only arms
        self.assertEqual(len(app.profiles.profiles), start + 2)
        self.click(prof.delete_btn.rect.center)
        self.assertEqual(len(app.profiles.profiles), start + 1)
        self.assertNotIn("Renamed A", [p.name for p in ProfileStore.load(self.profiles_path).profiles])
        self.key(pygame.K_ESCAPE)
        self.assertEqual(app.scene_name, "menu")

    def test_every_scene_draws_without_error(self):
        app = self.app
        for name in ("menu", "profiles", "setup", "settings", "results"):
            app.switch(name) if name != "results" else app.switch(name, session=None)
            app.step_frame(1 / 60, [])
        app.switch("menu")


if __name__ == "__main__":
    unittest.main()
