"""Tests for the custom NumPy network, dataset generator, labels and per-profile learning."""
import dataclasses
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.hybrid.controller import HybridController, car_character, mode_for_style, style_score
from src.hybrid.estimators import HeuristicDemandEstimator, NeuralDemandEstimator, create_estimator
from src.neural_network.activations import relu, relu_grad, sigmoid, sigmoid_grad
from src.neural_network.dataset import ScriptedDriver, run_episode, split_episodes
from src.neural_network.labels import (calibrate_style, drive_habits, driving_labels, fit_style_calibration, hindsight_demand,
                                       style_index_raw)
from src.neural_network.losses import mse, mse_grad
from src.neural_network.model import NeuralNetwork
from src.neural_network.personalization import (LearningWorker, delete_profile_data, fine_tune_profile,
                                                load_profile_model, needs_rebase, prepare_session, profile_dir)
from src.neural_network.trainer import TrainConfig, regression_metrics, to_unit_targets, train
from src.simulation.road import ConstantGradientRoad
from src.simulation.vehicle import Vehicle
from src.utils.config import (ConfigError, load_hybrid_config, load_nn_config, load_vehicle_config,
                              parse_nn_config)

VCFG = load_vehicle_config()
HCFG = load_hybrid_config()
PCFG = load_nn_config().personalization
CAL = {"raw": [0.1, 0.2, 0.4], "style": [0.0, 0.5, 1.0]}

# performes unit testing for the nn


def drive(kind: str, seconds: float = 60.0, dt: float = 1 / 60) -> np.ndarray:
    """Synthetic 60 Hz feature log of a calm or an aggressive driver (repeated pedal cycles)."""
    n = int(seconds / dt)
    t = np.arange(n) * dt
    period = 10.0
    phase = (t % period) / period
    if kind == "aggressive":
        thr = np.where(phase < 0.6, np.minimum(phase / 0.05, 1.0) * 95.0, 0.0)
        brk = np.where(phase > 0.8, 70.0, 0.0)
        acc = np.where(phase < 0.6, 3.5, np.where(phase > 0.8, -6.0, -0.3))
    else:
        thr = np.where(phase < 0.7, np.minimum(phase / 0.4, 1.0) * 30.0, 0.0)
        brk = np.where(phase > 0.9, 15.0, 0.0)
        acc = np.where(phase < 0.7, 0.8, np.where(phase > 0.9, -1.5, -0.2))
    rate = np.clip(np.diff(thr, prepend=thr[0]) / dt, -100, 100)
    speed = 40.0 + 10.0 * np.sin(2 * np.pi * t / 30.0)
    return np.column_stack([thr, rate, speed, acc, brk, np.zeros(n)])


def tiny_base(seed: int = 0) -> NeuralNetwork:
    m = NeuralNetwork((6, 8, 6, 2), seed=seed)
    m.fit_normalization(np.vstack([drive("calm"), drive("aggressive")]))
    m.metadata = {"kind": "base", "style_calibration": CAL}
    return m

# mathematical unit tests
class ActivationAndLossTests(unittest.TestCase):
    def test_derivatives_match_finite_differences(self):
        z = np.linspace(-4, 4, 41) + 0.013          # avoid the ReLU kink at exactly 0
        h = 1e-6
        for f, df in ((relu, relu_grad), (sigmoid, sigmoid_grad)):
            num = (f(z + h) - f(z - h)) / (2 * h)
            np.testing.assert_allclose(df(z, f(z)), num, atol=1e-5)

    def test_sigmoid_is_stable_for_large_inputs(self):
        out = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0])
        self.assertTrue(np.all(np.isfinite(out)))

    def test_mse_gradient(self):
        rng = np.random.default_rng(1)
        p, t = rng.random((5, 2)), rng.random((5, 2))
        g = mse_grad(p, t)
        h = 1e-6
        dp = np.zeros_like(p)
        dp[2, 1] = h
        self.assertAlmostEqual((mse(p + dp, t) - mse(p - dp, t)) / (2 * h), g[2, 1], places=6)

# model tests
class NetworkTests(unittest.TestCase):
    def test_backprop_matches_numerical_gradient(self):
        m = NeuralNetwork((6, 5, 4, 2), seed=3)
        rng = np.random.default_rng(0)
        X, Y = rng.normal(size=(7, 6)), rng.random((7, 2))
        m.backward(mse_grad(m.forward(X, train=True), Y))
        h = 1e-6
        for layer in m.layers:
            for (i, j) in ((0, 0), (layer.W.shape[0] - 1, layer.W.shape[1] - 1)):
                old = layer.W[i, j]
                layer.W[i, j] = old + h
                lp = mse(m.forward(X), Y)
                layer.W[i, j] = old - h
                lm = mse(m.forward(X), Y)
                layer.W[i, j] = old
                self.assertAlmostEqual(layer.dW[i, j], (lp - lm) / (2 * h), places=5)

    def test_training_decreases_loss_on_known_function(self):
        rng = np.random.default_rng(0)
        X = rng.uniform(-1, 1, size=(600, 6)) * [100, 100, 200, 10, 100, 10]
        Y = np.column_stack([np.clip(X[:, 0], 0, 100), (X[:, 3] > 0).astype(float)])
        m = NeuralNetwork((6, 12, 8, 2), seed=0)
        m.fit_normalization(X)
        Yu = to_unit_targets(m, Y)
        before = mse(m.forward(m.normalize(X)), Yu)
        hist = train(m, X, Yu, cfg=TrainConfig(epochs=40, batch_size=32, learning_rate=0.05, patience=0))
        self.assertLess(hist.train_loss[-1], before * 0.3)
        self.assertGreater(regression_metrics(m.predict(X)[:, 0], Y[:, 0])["r2"], 0.8)

    def test_save_load_roundtrip(self):
        m = tiny_base()
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d) / "m.json")
            m2 = NeuralNetwork.load(Path(d) / "m.json")
        X = drive("aggressive")[:50]
        np.testing.assert_allclose(m.predict(X), m2.predict(X))
        self.assertEqual(m2.metadata["style_calibration"], CAL)

    def test_load_rejects_wrong_feature_order(self):
        d = tiny_base().to_dict()
        d["feature_names"] = list(reversed(d["feature_names"]))
        with self.assertRaises(ValueError):
            NeuralNetwork.from_dict(d)

    def test_predict_outputs_are_in_range(self):
        out = tiny_base().predict(np.array([100, 100, 200, 10, 100, 10.0]))
        self.assertEqual(out.shape, (2,))
        self.assertTrue(0 <= out[0] <= 100 and 0 <= out[1] <= 1)

# label tests
class LabelTests(unittest.TestCase):
    def test_hindsight_demand_anticipates_the_throttle(self):
        F = np.zeros((300, 6))
        F[120:, 0] = 80.0                       # pedal goes to 80 % at t = 2 s
        d = hindsight_demand(F, 1 / 60, horizon_s=1.0)
        self.assertGreater(d[100], 20.0)        # 1/3 s before the step the label already rises
        self.assertAlmostEqual(d[200], 80.0)
        self.assertAlmostEqual(d[0], 0.0)

    def test_braking_means_zero_demand(self):
        F = np.zeros((120, 6))
        F[:, 0] = 50.0
        F[60:, 4] = 40.0
        d = hindsight_demand(F, 1 / 60)
        self.assertTrue(np.all(d[60:] == 0.0))
        self.assertLess(d[30], 50.0)            # braking ahead lowers the label

    def test_style_index_ranks_aggressive_above_calm(self):
        r_calm, v1 = style_index_raw(drive("calm"), 1 / 60)
        r_aggr, v2 = style_index_raw(drive("aggressive"), 1 / 60)
        self.assertTrue(v1.all() and v2.all())
        self.assertGreater(np.median(r_aggr), np.median(r_calm) * 1.5)

    def test_calibration_is_monotone_and_clipped(self):
        cal = fit_style_calibration({"calm": np.array([0.1]), "normal": np.array([0.2]), "aggressive": np.array([0.4])})
        out = calibrate_style(np.array([-1.0, 0.1, 0.2, 0.3, 0.4, 9.0]), cal)
        np.testing.assert_allclose(out, [0.0, 0.0, 0.5, 0.75, 1.0, 1.0])
        with self.assertRaises(ValueError):
            fit_style_calibration({"calm": np.array([0.5]), "normal": np.array([0.2]), "aggressive": np.array([0.4])})

    def test_idle_windows_use_the_fallback_style(self):
        F = np.zeros((1200, 6))
        _, style, active = driving_labels(F, 1 / 60, CAL, fallback_style=0.37)
        self.assertTrue(np.allclose(style, 0.37))
        self.assertFalse(active.any())

# datasets tests
class DatasetTests(unittest.TestCase):
    def test_scripted_driver_is_deterministic(self):
        a = ScriptedDriver("normal", np.random.default_rng(5))
        b = ScriptedDriver("normal", np.random.default_rng(5))
        for _ in range(600):
            self.assertEqual(a.step(30.0, 2.0, 1 / 60), b.step(30.0, 2.0, 1 / 60))

    def test_episode_labels_are_not_a_throttle_copy(self):
        ep = run_episode((0, "aggressive", 7, 12.0, 6))
        self.assertEqual(ep["X"].shape, (120, 6))
        self.assertTrue(np.all((ep["demand"] >= 0) & (ep["demand"] <= 100)))
        self.assertTrue(np.all(ep["style"] == 1.0))
        self.assertGreater(np.mean(np.abs(ep["X"][:, 0] - ep["demand"])), 0.5)

    def test_split_is_by_episode_and_stratified(self):
        episode = np.repeat(np.arange(60), 5)
        cls = np.repeat(np.arange(3), 100)
        tr, va, te = split_episodes(episode, cls, (0.7, 0.15, 0.15), seed=0)
        self.assertTrue(np.all(tr.astype(int) + va + te == 1))
        for a, b in ((tr, va), (tr, te), (va, te)):
            self.assertFalse(set(episode[a]) & set(episode[b]))
        for c in range(3):
            self.assertEqual(len(np.unique(episode[tr & (cls == c)])), 14)

# config tests
class ConfigTests(unittest.TestCase):
    def test_nn_config_is_strict(self):
        import json
        from src.utils import paths
        raw = json.loads(paths.NN_CONFIG_PATH.read_text())
        parse_nn_config(raw)
        bad = json.loads(json.dumps(raw))
        bad["architecture"]["layer_sizes"] = [5, 8, 2]
        with self.assertRaises(ConfigError):
            parse_nn_config(bad)
        bad = json.loads(json.dumps(raw))
        bad["personalization"]["typo"] = 1
        with self.assertRaises(ConfigError):
            parse_nn_config(bad)

# personalization tests
class PersonalizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = tiny_base()
        self.cfg = dataclasses.replace(PCFG, epochs=8, min_active_s=10.0)

    def tearDown(self):
        self.tmp.cleanup()

    def _train(self, pid, kind, sessions=2):
        r = None
        for _ in range(sessions):
            prof = load_profile_model(pid, self.base, self.root)
            s = prepare_session(drive(kind), 1 / 60, CAL, prof.metadata.get("learned_style") or 0.5, self.cfg)
            r = fine_tune_profile(pid, self.base, s, self.cfg, self.root)
        return r

    def test_new_profile_starts_from_the_base_model(self):
        m = load_profile_model("abc123", self.base, self.root)
        np.testing.assert_allclose(m.predict(drive("calm")[:10]), self.base.predict(drive("calm")[:10]))
        self.assertIsNone(m.metadata["learned_style"])
        self.assertEqual(m.metadata["trained_sessions"], 0)

    def test_profiles_learn_different_styles(self):
        calm = self._train("calmprof", "calm")
        aggr = self._train("aggrprof", "aggressive")
        self.assertTrue(calm.trained and aggr.trained)
        self.assertEqual(calm.trained_sessions, 2)
        self.assertLess(calm.loss_after, calm.loss_before)
        self.assertGreater(aggr.learned_style, calm.learned_style + 0.2)
        # Same pedal input -> the aggressive profile's network reads more demand into a pedal jab.
        jab = np.array([25.0, 100.0, 30.0, 1.0, 0.0, 0.0])
        m_calm = load_profile_model("calmprof", self.base, self.root)
        m_aggr = load_profile_model("aggrprof", self.base, self.root)
        self.assertGreater(m_aggr.predict(jab)[0], m_calm.predict(jab)[0])
        self.assertTrue((profile_dir("aggrprof", self.root) / "replay.npz").exists())

    def test_replay_buffer_is_capped(self):
        cfg = dataclasses.replace(self.cfg, replay_max_sessions=2, replay_max_samples=500, epochs=1)
        for _ in range(3):
            s = prepare_session(drive("calm"), 1 / 60, CAL, 0.5, cfg)
            r = fine_tune_profile("cap", self.base, s, cfg, self.root)
        self.assertEqual(r.trained_sessions, 3)
        self.assertLessEqual(r.replay_samples, 500)

    def test_idle_session_is_not_learned(self):
        self.assertIsNone(prepare_session(np.zeros((3600, 6)), 1 / 60, CAL, 0.5, self.cfg))

    def test_delete_profile_data(self):
        self._train("gone", "calm", sessions=1)
        delete_profile_data("gone", self.root)
        self.assertFalse(profile_dir("gone", self.root).exists())
        with self.assertRaises(ValueError):
            profile_dir("../evil", self.root)

    def test_worker_runs_in_background_and_reports(self):
        w = LearningWorker(self.base, self.cfg, self.root)
        try:
            self.assertTrue(w.available)
            fut = w.submit("bg", drive("aggressive"), 1 / 60, 0.5)
            fut.result(timeout=60)
            results = w.poll()
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].trained)
            self.assertFalse(w.busy())
            w.submit("idle", np.zeros((100, 6)), 1 / 60, 0.5).result(timeout=60)
            self.assertFalse(w.poll()[0].trained)
        finally:
            w.shutdown()

    def test_worker_unavailable_without_calibration(self):
        base = tiny_base()
        base.metadata = {}
        w = LearningWorker(base, self.cfg, self.root)
        self.assertFalse(w.available)
        self.assertIsNone(w.submit("x", drive("calm"), 1 / 60, 0.5))
        w.shutdown()

# integration tests
class StyleControllerTests(unittest.TestCase):
    def _run(self, estimator, steps=600, throttle=60.0, mode="normal"):
        v = Vehicle(VCFG, ConstantGradientRoad(0.0))
        v.reset(engine_running=True)
        hc = HybridController(VCFG, HCFG, estimator=estimator, mode=mode)
        out = None
        for _ in range(steps):
            out = hc.control(v, throttle, 0.0)
            v.step(throttle, 0.0)
        return hc, out

    def test_heuristic_has_no_style(self):
        hc, out = self._run(HeuristicDemandEstimator(), steps=5)
        self.assertIsNone(out.style)
        self.assertEqual(out.style_bias, 0.0)

    def test_style_prior_and_bias_sign(self):
        class Fixed(NeuralDemandEstimator):
            def __init__(self, style, prior):
                self.model, self.learned_style, self.profile_id, self._s = None, prior, None, style

            def predict_full(self, f):
                return 50.0, self._s

        hc, _ = self._run(Fixed(1.0, 0.2), steps=1, throttle=0.0)
        self.assertAlmostEqual(hc.style_prior, 0.2)
        hc_a, out_a = self._run(Fixed(1.0, 0.5))
        hc_c, out_c = self._run(Fixed(0.0, 0.5))
        self.assertGreater(out_a.style, 0.5)
        self.assertLess(out_c.style, 0.5)
        self.assertLess(out_a.style_bias, 0.0)        # aggressive: hold gears (negative score bias)
        self.assertGreater(out_c.style_bias, 0.0)     # calm: upshift earlier
        hc_a.reset()
        self.assertAlmostEqual(hc_a.style, 0.5)

    class _Fixed(NeuralDemandEstimator):
        def __init__(self, style, prior):
            self.model, self.learned_style, self.profile_id, self._s = None, prior, None, style

        def predict_full(self, f):
            return 50.0, self._s

    def test_mode_for_style_bands_and_hysteresis(self):
        self.assertEqual([mode_for_style(s) for s in (0.0, 0.34, 0.35, 0.64, 0.65, 1.0)],
                         ["eco", "eco", "normal", "normal", "sport", "sport"])
        self.assertEqual(mode_for_style(0.37, current="eco", hysteresis=0.03), "eco")      # not far enough
        self.assertEqual(mode_for_style(0.39, current="eco", hysteresis=0.03), "normal")
        self.assertEqual(mode_for_style(0.63, current="sport", hysteresis=0.03), "sport")
        self.assertEqual(mode_for_style(0.33, current="normal", hysteresis=0.03), "normal")
        self.assertEqual((style_score(None), style_score(0.724), style_score(1.3)), (None, 72, 100))

    def test_auto_mode_follows_the_learned_style(self):
        biases = HybridController(VCFG, HCFG, estimator=HeuristicDemandEstimator()).fuzzy.config.mode_shift_bias
        for prior, mode in ((0.1, "eco"), (0.5, "normal"), (0.9, "sport")):
            hc = HybridController(VCFG, HCFG, estimator=self._Fixed(prior, prior), mode="auto")
            self.assertTrue(hc.auto)
            self.assertEqual(hc.fuzzy.mode, "normal")                  # whole bias comes from the style
            self.assertEqual(hc.active_mode, mode)                     # the session starts in the learned mode
        ends = [HybridController(VCFG, HCFG, estimator=self._Fixed(s, s), mode="auto").style_bias for s in (0.0, 0.5, 1.0)]
        self.assertAlmostEqual(ends[0], biases["eco"] - biases["normal"])
        self.assertAlmostEqual(ends[1], 0.0)
        self.assertAlmostEqual(ends[2], biases["sport"] - biases["normal"])
        hc, out = self._run(self._Fixed(1.0, 0.5), steps=60 * 20, mode="auto")   # drives aggressively
        self.assertEqual((hc.active_mode, out.mode), ("sport", "sport"))
        hc.reset()
        self.assertEqual(hc.active_mode, "normal")                     # back to the learned prior

    def test_auto_mode_without_style_is_normal(self):
        hc, out = self._run(HeuristicDemandEstimator(), steps=5, mode="auto")
        self.assertEqual((hc.active_mode, out.mode, out.style_bias), ("normal", "normal", 0.0))
        with self.assertRaises(ValueError):
            HybridController(VCFG, HCFG, estimator=HeuristicDemandEstimator(), mode="turbo")

    def test_mode_plus_style_bias_stays_within_the_calibrated_mode_range(self):
        hc = HybridController(VCFG, HCFG, estimator=HeuristicDemandEstimator())
        hc.style = 1.0                                    # fully aggressive
        biases = hc.fuzzy.config.mode_shift_bias
        lo, hi = min(biases.values()), max(biases.values())
        for mode in ("eco", "normal", "sport"):
            hc.set_mode(mode)
            for style in (0.0, 0.5, 1.0):
                hc.style = style
                total = biases[mode] + hc.style_bias
                self.assertGreaterEqual(total, lo - 1e-9)
                self.assertLessEqual(total, hi + 1e-9)
        hc.set_mode("sport")
        hc.style = 1.0
        self.assertAlmostEqual(hc.style_bias, 0.0)        # Sport is already the most gear-holding calibration
        hc.style = 0.0
        self.assertGreater(hc.style_bias, 0.0)            # a calm driver still softens Sport
        hc.set_mode("normal")
        hc.style = 1.0
        self.assertAlmostEqual(hc.style_bias, -HCFG.style.score_bias_gain)

    def test_fuzzy_extra_bias_shifts_the_score(self):
        from src.fuzzy.inference import FuzzyController
        fz = FuzzyController(mode="normal")
        args = dict(driver_demand=50, engine_rpm=3000, engine_load=50, road_gradient=0, brake_pressure=0)
        base = fz.evaluate(**args)
        self.assertAlmostEqual(fz.evaluate(**args, extra_bias=-10.0), base - 10.0)
        self.assertAlmostEqual(fz.evaluate(**args, extra_bias=500.0), 100.0)      # still clipped

    def test_factory_falls_back_without_model(self):
        cfg = dataclasses.replace(HCFG, estimator_type="neural_network", model_path="data/models/does_not_exist.json")
        with self.assertRaises(FileNotFoundError):
            create_estimator(cfg)
        self.assertIsInstance(create_estimator(cfg, allow_fallback=True), HeuristicDemandEstimator)


class CarCharacterTests(unittest.TestCase):
    """Adaptive: the learned style changes how the whole car responds; fixed modes ignore it."""

    def test_adaptive_blends_the_presets_by_style(self):
        lo, hi = HCFG.style.full_effect
        presets = HCFG.mode_character
        self.assertEqual(car_character("auto", lo, HCFG), presets["eco"])
        self.assertEqual(car_character("auto", 0.5, HCFG), presets["normal"])
        self.assertEqual(car_character("auto", None, HCFG), presets["normal"])
        sport = car_character("auto", 1.0, HCFG)
        self.assertAlmostEqual(sport.rpm_scale, presets["sport"].rpm_scale)
        mid = car_character("auto", (0.5 + hi) / 2, HCFG)
        self.assertTrue(presets["sport"].throttle_exponent_factor < mid.throttle_exponent_factor < 1.0)

    def test_fixed_modes_ignore_the_style(self):
        for mode, preset in HCFG.mode_character.items():
            for style in (None, 0.0, 1.0):
                self.assertEqual(car_character(mode, style, HCFG), preset)

    def test_controller_applies_the_character_to_the_car(self):
        seen = {}
        for mode in ("eco", "normal", "sport"):
            v = Vehicle(VCFG, ConstantGradientRoad(0.0))
            v.reset(engine_running=True)
            hc = HybridController(VCFG, HCFG, estimator=HeuristicDemandEstimator(), mode=mode)
            hc.control(v, 40.0, 0.0)
            seen[mode] = (v.engine_throttle_pct(40.0), v.transmission.shift_duration_s, hc.shift_point_rpm)
        self.assertTrue(seen["eco"][0] < seen["normal"][0] < seen["sport"][0])
        self.assertTrue(seen["eco"][1] > seen["normal"][1] > seen["sport"][1])
        self.assertTrue(seen["eco"][2] < seen["normal"][2] < seen["sport"][2])
        self.assertAlmostEqual(v.engine_throttle_pct(100.0), 100.0)      # full pedal is full power in every mode


class StyleHabitTests(unittest.TestCase):
    @staticmethod
    def _presses(step_frames, depth=45.0):
        """60 s of repeated presses to ``depth`` taking ``step_frames`` frames (1 = mouse click)."""
        thr = np.zeros(3600)
        for start in range(0, 3600, 360):
            thr[start + 60:start + 300] = depth
            thr[start + 60:start + 60 + step_frames] = np.linspace(depth / step_frames, depth, step_frames)
        F = np.zeros((3600, 6))
        F[:, 0], F[:, 2] = thr, 50.0
        F[:, 1] = np.clip(np.diff(thr, prepend=0.0) * 60, -100, 100)
        return F

    def test_a_stab_counts_as_faster_than_a_slow_press(self):
        stab, slow = drive_habits(self._presses(1), 1 / 60), drive_habits(self._presses(90), 1 / 60)
        self.assertGreater(stab["foot_speed"], slow["foot_speed"] + 0.4)
        self.assertGreater(np.mean(style_index_raw(self._presses(1), 1 / 60)[0]),
                           np.mean(style_index_raw(self._presses(90), 1 / 60)[0]))

    def test_no_driving_gives_no_habits(self):
        self.assertIsNone(drive_habits(np.zeros((600, 6)), 1 / 60))


class RebaseTests(unittest.TestCase):
    def test_profile_is_rebuilt_when_the_base_network_changes(self):
        cfg = load_nn_config().personalization
        old, new = tiny_base(), tiny_base()
        new.set_params([p * 1.1 for p in new.get_params()])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s = prepare_session(drive("aggressive"), 1 / 60, CAL, 0.5, cfg)
            fine_tune_profile("p1", old, s, cfg, root)
            self.assertFalse(needs_rebase("p1", old, root))
            self.assertTrue(needs_rebase("p1", new, root))
            self.assertFalse(needs_rebase("unknown", new, root))
            r = fine_tune_profile("p1", new, None, cfg, root)
            self.assertTrue(r.trained)
            self.assertEqual(r.trained_sessions, 1)              # rebuilding is not a new drive
            self.assertFalse(needs_rebase("p1", new, root))


if __name__ == "__main__":
    unittest.main()
