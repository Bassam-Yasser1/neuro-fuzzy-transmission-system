"""Tests for step A.5: recorder, metrics, scenarios, runner/export, mode calibration."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.evaluation import (SCENARIOS, EvalSettings, SessionRecorder, compute_metrics, run_evaluation,
                            run_scenario, run_session)
from src.evaluation.metrics import (_time_weighted_mean, count_hunting, count_reversals, response_time)
from src.evaluation.telemetry import TELEMETRY_COLUMNS, ShiftEvent
from src.evaluation.tuning import fuzzy_with_bias, probe_modes, upshift_speed
from src.hybrid import HybridController
from src.simulation import ConstantGradientRoad, Vehicle
from src.utils.config import load_vehicle_config

CFG = load_vehicle_config()
MODES = ("eco", "normal", "sport")


def _event(t, direction, reason="accepted", gradient=0.0, load=0.0, brake=0.0):
    return ShiftEvent(time_s=t, from_gear=2, to_gear=2 + direction, direction=direction, reason=reason,
                      score=0.0, demand_pct=0.0, engine_rpm=3000.0, speed_kmh=50.0, engine_load_pct=load,
                      gradient_deg=gradient, brake_pct=brake, throttle_pct=0.0)

# verifies the correctness of the system evaluation and the metrics choices

class RecorderTests(unittest.TestCase):
    def _run(self, seconds=2.0):
        v = Vehicle(CFG, ConstantGradientRoad(0.0))
        c = HybridController(CFG, mode="normal")
        return run_session(v, c, lambda t, s: (30.0, 0.0), seconds, SessionRecorder(CFG))

    def test_sample_rate_and_time_axis(self):
        r = self._run(2.0)
        t = r.column("time_s")
        self.assertEqual(r.samples.shape, (40, len(TELEMETRY_COLUMNS)))        # 20 Hz * 2 s
        np.testing.assert_allclose(np.diff(t), 1 / 20, atol=1e-9)
        self.assertAlmostEqual(t[-1], 2.0, places=6)

    def test_last_state_always_in_series(self):
        v = Vehicle(CFG, ConstantGradientRoad(0.0))
        c = HybridController(CFG, mode="normal")
        r = run_session(v, c, lambda t, s: (30.0, 0.0), 1.0 + 1 / 60, SessionRecorder(CFG))  # 61 steps
        self.assertAlmostEqual(r.column("time_s")[-1], 1.0 + 1 / 60, places=6)

    def test_all_values_finite_and_ranges(self):
        r = self._run(5.0)
        self.assertTrue(np.isfinite(r.samples).all())
        self.assertTrue(((r.column("gear") >= 1) & (r.column("gear") <= 4)).all())
        self.assertTrue((np.diff(r.column("fuel_cumulative_l")) >= 0).all())
        self.assertTrue((np.diff(r.column("distance_m")) >= 0).all())
        self.assertTrue(((r.column("demand_pct") >= 0) & (r.column("demand_pct") <= 100)).all())

    def test_finalize_without_samples_fails(self):
        with self.assertRaises(RuntimeError):
            SessionRecorder(CFG).finalize()

    def test_invalid_duration_rejected(self):
        v = Vehicle(CFG, ConstantGradientRoad(0.0))
        with self.assertRaises(ValueError):
            run_session(v, HybridController(CFG), lambda t, s: (0, 0), 0.0, SessionRecorder(CFG))


class MetricsTests(unittest.TestCase):
    def test_time_weighted_mean(self):
        t = np.array([1.0, 2.0, 4.0])
        x = np.array([10.0, 10.0, 40.0])        # last sample represents 2 s
        self.assertAlmostEqual(_time_weighted_mean(t, x), (10 * 1 + 10 * 1 + 40 * 2) / 4)

    def test_reversals_vs_hunting(self):
        up_down_up = [_event(0, +1), _event(3.5, -1), _event(7.0, +1)]
        self.assertEqual(count_reversals(up_down_up, 5.0), 2)
        self.assertEqual(count_hunting(up_down_up, 5.0), 1)
        kickdown_then_up = [_event(0, -1), _event(4.0, +1)]
        self.assertEqual(count_reversals(kickdown_then_up, 5.0), 1)
        self.assertEqual(count_hunting(kickdown_then_up, 5.0), 0)
        slow = [_event(0, +1), _event(10, -1), _event(20, +1)]
        self.assertEqual(count_reversals(slow, 5.0), 0)

    def test_standstill_resets_ignored_by_hunting(self):
        ev = [_event(0, +1), _event(2, -1, reason="standstill_reset"), _event(4, +1)]
        self.assertEqual(count_reversals(ev, 5.0), 0)

    def test_response_time(self):
        ev = [_event(2.0, +1), _event(9.5, -1), _event(12.0, -1)]
        self.assertAlmostEqual(response_time(ev, 9.0, -1, 5.0), 0.5)
        self.assertIsNone(response_time(ev, 9.0, +1, 5.0))          # wrong direction afterwards
        self.assertIsNone(response_time(ev, 0.0, -1, 5.0))          # too late

    def test_near_zero_distance_is_na(self):
        v = Vehicle(CFG, ConstantGradientRoad(0.0))
        r = run_session(v, HybridController(CFG), lambda t, s: (0.0, 0.0), 3.0, SessionRecorder(CFG))
        m = compute_metrics(r, min_distance_km=CFG.simulation.min_distance_for_consumption_km)
        self.assertIsNone(m["l_per_100km"])
        self.assertGreater(m["fuel_used_l"], 0.0)                    # idling burns fuel
        self.assertGreaterEqual(m["avg_rpm"], CFG.engine.idle_rpm - 1)
        self.assertEqual(m["total_shifts"], 0)

    def test_fuel_and_distance_consistent_with_final_state(self):
        run = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 0, vehicle_cfg=CFG)
        m, res = run["metrics"], run["result"]
        self.assertAlmostEqual(m["fuel_used_l"], res.final_state.fuel_used_l)
        self.assertAlmostEqual(m["l_per_100km"], m["fuel_used_l"] / m["distance_km"] * 100)
        self.assertEqual(m["total_shifts"], m["upshifts"] + m["downshifts"] + m["standstill_resets"])


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {(n, m): run_scenario(SCENARIOS[n], m, 0, vehicle_cfg=CFG)
                    for n in SCENARIOS for m in MODES}

    def test_six_required_scenarios_exist(self):
        self.assertEqual(set(SCENARIOS), {
            "gentle_acceleration", "aggressive_acceleration", "steady_cruise",
            "uphill_climb", "downhill", "deceleration_braking"})

    def test_every_run_is_sane(self):
        for (name, mode), run in self.runs.items():
            res, m = run["result"], run["metrics"]
            with self.subTest(scenario=name, mode=mode):
                self.assertTrue(np.isfinite(res.samples).all())
                self.assertAlmostEqual(m["elapsed_s"], SCENARIOS[name].duration_s, places=3)
                self.assertGreaterEqual(m["fuel_used_l"], 0.0)
                self.assertGreaterEqual(m["distance_km"], 0.0)
                self.assertEqual(m["rpm_limit_violation_episodes"], 0)
                self.assertEqual(m["shift_hunting_events"], 0)
                self.assertEqual(run["meta"]["seed"], 0)
                self.assertIn("scenario_parameters", run["meta"])

    def test_aggressive_acceleration_kicks_down_quickly_in_every_mode(self):
        for mode in MODES:
            rt = self.runs[("aggressive_acceleration", mode)]["metrics"]["response_time_s"]
            self.assertIsNotNone(rt, mode)
            self.assertLess(rt, 2.0, mode)

    def test_gentle_acceleration_upshifts(self):
        for mode in MODES:
            self.assertGreaterEqual(self.runs[("gentle_acceleration", mode)]["metrics"]["upshifts"], 1)

    def test_no_upshift_while_braking(self):
        for mode in MODES:
            m = self.runs[("deceleration_braking", mode)]["metrics"]
            self.assertEqual(m["upshifts_while_braking"], 0)
            # Sport may cruise in 4th and shift up when the throttle is released, but never once braking starts (5 s)
            late = [e for e in self.runs[("deceleration_braking", mode)]["result"].shift_events
                    if e.direction > 0 and e.time_s >= 5.0]
            self.assertEqual(late, [])

    def test_braking_scenario_decelerates_without_engine_braking(self):
        res = self.runs[("deceleration_braking", "normal")]["result"]
        t, v, thr, brk = (res.column(c) for c in ("time_s", "speed_kmh", "throttle_pct", "brake_pct"))
        coast = (t > 10.2) & (t < 12.8)                               # throttle 0, brake 0
        self.assertTrue((thr[coast] == 0).all() and (brk[coast] == 0).all())
        decel = (v[coast][0] - v[coast][-1]) / (t[coast][-1] - t[coast][0]) / 3.6
        self.assertGreater(decel, 0.0)                                # drag + rolling still act
        self.assertLess(decel, 0.8)                                   # but far weaker than service braking
        self.assertLess(v[-1], 1.0)                                   # ends stopped
        self.assertEqual(res.final_state.gear, 1)                     # standstill rule

    def test_uphill_has_no_premature_upshift_under_heavy_load(self):
        # The car is strong enough to keep accelerating up the 6 degree climb, so it must upshift
        # eventually (else it sits on the rev limiter) - but never early, at low/mid RPM.
        for mode in MODES:
            for e in self.runs[("uphill_climb", mode)]["result"].shift_events:
                if e.direction > 0:
                    self.assertGreaterEqual(e.engine_rpm, 3500.0, f"{mode}: premature upshift {e}")

    def test_downhill_does_not_downshift(self):
        for mode in MODES:
            self.assertEqual(self.runs[("downhill", mode)]["metrics"]["downshifts"], 0)

    def test_steady_cruise_holds_target_and_is_stable(self):
        for mode in MODES:
            m = self.runs[("steady_cruise", mode)]["metrics"]
            self.assertLessEqual(m["total_shifts"], 1)
            self.assertAlmostEqual(m["avg_speed_kmh"], 60.0, delta=1.5)

    def test_modes_use_the_same_pipeline_but_differ_in_calibration(self):
        # RPM, not time: the modes also accelerate differently, so Sport reaches its shift point sooner
        e, n, s = (self.runs[("gentle_acceleration", m)]["result"].shift_events[0].engine_rpm for m in MODES)
        self.assertLess(e, n)
        self.assertLess(n, s)


class ReproducibilityTests(unittest.TestCase):
    def test_same_seed_is_bit_identical(self):
        a = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 3, vehicle_cfg=CFG)["result"].samples
        b = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 3, vehicle_cfg=CFG)["result"].samples
        np.testing.assert_array_equal(a, b)

    def test_different_seeds_differ_when_noise_is_on(self):
        a = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 1, vehicle_cfg=CFG)["result"].samples
        b = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 2, vehicle_cfg=CFG)["result"].samples
        self.assertFalse(np.array_equal(a, b))

    def test_noise_zero_makes_seed_irrelevant(self):
        a = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 1, vehicle_cfg=CFG, noise_pct=0.0)["result"].samples
        b = run_scenario(SCENARIOS["gentle_acceleration"], "normal", 2, vehicle_cfg=CFG, noise_pct=0.0)["result"].samples
        np.testing.assert_array_equal(a, b)


class _ConstantEstimator:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return self.value


class HybridIntegrationTests(unittest.TestCase):
    def test_demand_estimate_drives_the_shift_decisions(self):
        """Same pedals, different estimator output -> different gearbox behaviour."""
        sc = SCENARIOS["gentle_acceleration"]
        low = run_scenario(sc, "normal", 0, vehicle_cfg=CFG, estimator=_ConstantEstimator(5.0))["result"]
        high = run_scenario(sc, "normal", 0, vehicle_cfg=CFG, estimator=_ConstantEstimator(95.0))["result"]
        self.assertNotEqual([(e.time_s, e.to_gear) for e in low.shift_events],
                            [(e.time_s, e.to_gear) for e in high.shift_events])
        self.assertTrue(np.allclose(low.column("demand_pct"), 5.0))
        self.assertTrue(np.allclose(high.column("demand_pct"), 95.0))

    def test_custom_estimator_is_labelled_not_heuristic_dev(self):
        run = run_scenario(SCENARIOS["steady_cruise"], "normal", 0, vehicle_cfg=CFG,
                           estimator=_ConstantEstimator(20.0))
        self.assertFalse(run["meta"]["development_only"])


class RunnerExportTests(unittest.TestCase):
    def test_export_files_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_evaluation(out_dir=Path(tmp), scenarios=["steady_cruise", "downhill"],
                                 seeds=(0, 1), make_plots=True)
            out = Path(tmp)
            for name in ("summary.csv", "summary.json", "summary_stats.csv", "run_metadata.json"):
                self.assertTrue((out / name).exists(), name)
            self.assertEqual(len(list((out / "telemetry").glob("*.csv"))), 2 * 3 * 2)
            self.assertEqual(len(list((out / "runs").glob("*.json"))), 12)
            self.assertTrue((out / "plots" / "steady_cruise_modes.png").exists())
            self.assertTrue((out / "plots" / "downhill_eco_seed1.png").exists())
            meta = json.loads((out / "run_metadata.json").read_text())
            self.assertEqual(meta["seeds"], [0, 1])
            self.assertIn("vehicle.json", meta["config_hashes"])
            self.assertEqual(meta["development_only"], res["metadata"]["development_only"])
            with open(out / "telemetry" / "steady_cruise_normal_seed0.csv", newline="") as fh:
                header = next(csv.reader(fh))
            self.assertEqual(tuple(header), TELEMETRY_COLUMNS)
            run = json.loads((out / "runs" / "downhill_sport_seed1.json").read_text())
            self.assertEqual(run["meta"]["seed"], 1)
            self.assertIn("rejected_requests", run)

    def test_unknown_scenario_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run_evaluation(out_dir=Path(tmp), scenarios=["nope"])

    def test_heuristic_outputs_are_flagged_development_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = run_evaluation(out_dir=Path(tmp), scenarios=["steady_cruise"], modes=("normal",),
                                 make_plots=False)
            if res["metadata"]["estimator"] == "heuristic":
                self.assertTrue(res["metadata"]["development_only"])
                self.assertIn("DEVELOPMENT ONLY", res["metadata"]["warning"])
                self.assertTrue(res["rows"][0]["development_only"])


class ModeCalibrationTests(unittest.TestCase):
    def test_configured_biases_give_ordered_upshift_points(self):
        from src.utils.config import load_fuzzy_config
        bias = dict(load_fuzzy_config().mode_shift_bias)
        for thr in (15, 40):
            r = probe_modes(bias, thr, 70, CFG)
            for gear in (1, 2):
                e, n, s = (upshift_speed(r[m]["shifts"], gear) for m in MODES)
                self.assertIsNotNone(e)
                self.assertIsNotNone(n)
                self.assertIsNotNone(s)
                self.assertLessEqual(e, n)
                self.assertLessEqual(n, s)

    def test_light_throttle_spread_between_modes_is_noticeable(self):
        from src.utils.config import load_fuzzy_config
        r = probe_modes(dict(load_fuzzy_config().mode_shift_bias), 25, 50, CFG)
        e, s = upshift_speed(r["eco"]["shifts"], 1), upshift_speed(r["sport"]["shifts"], 1)
        self.assertGreater(s - e, 4.0)           # was ~3 km/h with the +/-8 starting biases

    def test_sport_still_upshifts_at_every_throttle_level(self):
        """Over-large biases stop Sport from upshifting at all; guard against that."""
        from src.utils.config import load_fuzzy_config
        bias = dict(load_fuzzy_config().mode_shift_bias)
        for thr in (25, 55, 70, 100):
            r = probe_modes(bias, thr, 60, CFG)
            self.assertGreaterEqual(len(r["sport"]["shifts"]), 1, f"throttle {thr}")
            self.assertLessEqual(len(r["sport"]["shifts"]), 4, f"throttle {thr}")

    def test_fuzzy_with_bias_overrides_only_the_bias(self):
        c = fuzzy_with_bias({"eco": 11.0})
        self.assertEqual(c.config.mode_shift_bias["eco"], 11.0)
        base = c.evaluate(50, 3200, 50, 0, 0, driving_mode="normal")
        self.assertAlmostEqual(c.evaluate(50, 3200, 50, 0, 0, driving_mode="eco") - base, 11.0)


class ModeCharacterTests(unittest.TestCase):
    """Eco / Normal / Sport must feel clearly different, not just shift a few km/h apart."""

    @classmethod
    def setUpClass(cls):
        from src.utils.config import load_fuzzy_config
        bias = dict(load_fuzzy_config().mode_shift_bias)
        cls.runs = {thr: probe_modes(bias, thr, 45, CFG) for thr in (40, 100)}

    def test_upshift_rpm_is_far_apart(self):
        for thr, r in self.runs.items():
            e, n, s = (r[m]["shifts"][0][4] for m in MODES)
            if thr < 60:                      # at full pedal Eco deliberately gives up its early shifts
                self.assertGreater(n - e, 700, f"throttle {thr}")
            self.assertGreater(s - n, 500, f"throttle {thr}")
            self.assertLess(s, CFG.engine.max_safe_rpm)

    def test_same_pedal_gives_more_speed_and_consumption_in_sport(self):
        r = self.runs[40]
        for key in ("avg_speed_kmh", "l_per_100km"):
            e, n, s = (r[m][key] for m in MODES)
            self.assertLess(e * 1.1, n, key)
            self.assertLess(n * 1.1, s, key)


if __name__ == "__main__":
    unittest.main()
