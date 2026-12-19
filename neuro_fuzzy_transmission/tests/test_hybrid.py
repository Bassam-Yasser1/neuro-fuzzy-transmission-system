"""Tests for the hybrid layer: features, estimator, shift safety layer, controller (step A.4)."""
import copy
import dataclasses
import json
import unittest

import numpy as np

from src.fuzzy import FuzzyController, ShiftRequest
from src.hybrid import (FeatureExtractor, HeuristicDemandEstimator, HybridController,
                        ShiftSafetyLayer, create_estimator)
from src.hybrid import safety as S
from src.hybrid.estimators import NeuralDemandEstimator
from src.simulation import ConstantGradientRoad, Vehicle
from src.simulation.engine import IgnitionState
from src.utils import paths
from src.utils.config import (FEATURE_NAMES, ConfigError, load_hybrid_config, load_vehicle_config,
                              parse_hybrid_config)

VCFG = load_vehicle_config()
HCFG = load_hybrid_config()
UP, DOWN, KEEP = ShiftRequest.UPSHIFT, ShiftRequest.DOWNSHIFT, ShiftRequest.MAINTAIN

# tests the whole pipeline
# feature extractor -> nn estimator -> fuzzy controller -> safety layer -> decision making

def running_vehicle(speed_kmh=60.0, gear=3, grade=0.0):
    v = Vehicle(VCFG, ConstantGradientRoad(grade))
    v.reset(initial_speed_kmh=speed_kmh, gear=gear, engine_running=True)
    v.step(0.0, 0.0)                      # produce a RUNNING state with a time stamp
    return v


def fake_state(v, **changes):
    return dataclasses.replace(v.state, **changes)


class FeatureTests(unittest.TestCase):
    def test_order_and_shape(self):
        v = running_vehicle(50, 3, 4.0)
        f = FeatureExtractor(HCFG).extract(v.state, 40.0, 10.0, v.dt)
        self.assertEqual(f.shape, (6,))
        self.assertEqual(f[0], 40.0)
        self.assertAlmostEqual(f[2], v.state.speed_kmh)
        self.assertEqual(f[4], 10.0)
        self.assertAlmostEqual(f[5], 4.0)
        self.assertEqual(FeatureExtractor(HCFG).feature_names, FEATURE_NAMES)

    def test_first_call_rate_is_zero_then_finite_difference(self):
        v = running_vehicle()
        fx = FeatureExtractor(HCFG)
        self.assertEqual(fx.extract(v.state, 10, 0, 0.1)[1], 0.0)
        self.assertAlmostEqual(fx.extract(v.state, 15, 0, 0.1)[1], 50.0)
        fx.reset()
        self.assertEqual(fx.extract(v.state, 90, 0, 0.1)[1], 0.0)

    def test_values_are_clipped_to_configured_bounds(self):
        v = running_vehicle()
        fx = FeatureExtractor(HCFG)
        fx.extract(v.state, 0, 0, 0.01)
        f = fx.extract(v.state, 100, 0, 0.01)          # +10000 %/s -> clipped to +100
        self.assertEqual(f[1], 100.0)
        f = fx.extract(v.state, 0, 0, 0.01)
        self.assertEqual(f[1], -100.0)

    def test_bad_dt_raises(self):
        v = running_vehicle()
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                FeatureExtractor(HCFG).extract(v.state, 0, 0, bad)


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.e = HeuristicDemandEstimator(0.25)

    def f(self, throttle=0, rate=0, brake=0):
        return np.array([throttle, rate, 50, 0, brake, 0], dtype=float)

    def test_range_and_monotonic_in_throttle(self):
        vals = [self.e.predict(self.f(t)) for t in range(0, 101, 10)]
        self.assertTrue(all(0 <= x <= 100 for x in vals))
        self.assertEqual(vals, sorted(vals))

    def test_pushing_the_pedal_raises_demand_and_braking_lowers_it(self):
        self.assertGreater(self.e.predict(self.f(40, 80)), self.e.predict(self.f(40, 0)))
        self.assertLess(self.e.predict(self.f(40, 0, 60)), self.e.predict(self.f(40, 0, 0)))
        self.assertEqual(self.e.predict(self.f(100, 100)), 100.0)

    def test_wrong_feature_count_raises(self):
        with self.assertRaises(ValueError):
            self.e.predict(np.zeros(5))

    def test_factory(self):
        raw = json.load(open(paths.HYBRID_CONFIG_PATH))
        raw["estimator"]["type"] = "heuristic"
        self.assertIsInstance(create_estimator(parse_hybrid_config(raw)), HeuristicDemandEstimator)
        raw["estimator"]["type"] = "neural_network"
        self.assertIsInstance(create_estimator(parse_hybrid_config(raw)), NeuralDemandEstimator)
        raw["estimator"]["model_path"] = "data/models/missing_model.json"
        with self.assertRaises(FileNotFoundError):
            create_estimator(parse_hybrid_config(raw))


class SafetyLayerTests(unittest.TestCase):
    def setUp(self):
        self.layer = ShiftSafetyLayer(VCFG, HCFG)

    def decide(self, v, req, **changes):
        return self.layer.decide(req, fake_state(v, **changes) if changes else v.state, 0.0)

    def test_maintain_holds(self):
        d = self.decide(running_vehicle(), KEEP)
        self.assertFalse(d.shift or d.rejected)
        self.assertEqual(d.reason, S.MAINTAIN)

    def test_accepts_a_plain_upshift_and_downshift(self):
        v = running_vehicle(50, 2)          # 2nd @ 50 km/h ~ 3800 rpm; 3rd ~ 2450
        d = self.decide(v, UP)
        self.assertTrue(d.shift)
        self.assertEqual(d.target_gear, 3)
        v = running_vehicle(50, 3)
        d = self.decide(v, DOWN, throttle_effective_pct=50.0)   # kick-down under throttle
        self.assertTrue(d.shift)
        self.assertEqual(d.target_gear, 2)

    def test_gear_bounds_are_enforced_and_ignored_not_rejected(self):
        d = self.decide(running_vehicle(80, 5), UP)
        self.assertIsNone(d.target_gear)
        self.assertEqual((d.reason, d.rejected), (S.GEAR_LIMIT, False))
        d = self.decide(running_vehicle(10, 1), DOWN)
        self.assertEqual((d.reason, d.shift), (S.GEAR_LIMIT, False))

    def test_never_targets_an_invalid_gear(self):
        for gear in range(1, 6):
            for req in (UP, DOWN, KEEP):
                for speed in (0, 3, 10, 40, 90, 150):
                    v = running_vehicle(speed, gear)
                    d = ShiftSafetyLayer(VCFG, HCFG).decide(req, v.state)
                    if d.shift:
                        self.assertIn(d.target_gear, (1, 2, 3, 4, 5))

    def test_throttle_off_downshift_is_deferred_until_the_lower_gear_is_comfortable(self):
        limit = VCFG.transmission.coast_downshift_max_rpm
        # 4th at 90 km/h: 3rd would run at ~4300 rpm (> limit) -> deferred, counted as ignored
        v = running_vehicle(90, 4)
        self.assertGreater(self.layer.projected_rpm(v.state, 3), limit)
        d = self.layer.register(self.decide(v, DOWN))
        self.assertEqual((d.reason, d.rejected, d.target_gear), (S.DOWNSHIFT_DEFERRED, False, None))
        self.assertEqual(self.layer.ignored_counts[S.DOWNSHIFT_DEFERRED], 1)
        self.assertEqual(self.layer.stats()["rejected_total"], 0)
        # same speed, but the driver is on the throttle (kick-down): limited only by max safe RPM
        d = self.decide(v, DOWN, throttle_effective_pct=60.0)
        self.assertTrue(d.shift)
        self.assertEqual(d.target_gear, 3)
        # slower, 3rd would be below the limit -> accepted even with the throttle released
        v = running_vehicle(45, 4)
        self.assertLessEqual(self.layer.projected_rpm(v.state, 3), limit)
        d = ShiftSafetyLayer(VCFG, HCFG).decide(DOWN, v.state)
        self.assertTrue(d.shift)

    def test_downshift_rejected_if_it_would_over_rev(self):
        v = running_vehicle(170, 4)          # 3rd gear at 170 km/h is above 6000 rpm
        d = self.decide(v, DOWN)
        self.assertTrue(d.rejected)
        self.assertEqual(d.reason, S.OVER_REV)
        self.assertGreater(d.projected_rpm, VCFG.engine.max_safe_rpm)

    def test_upshift_rejected_if_post_shift_rpm_too_low(self):
        v = running_vehicle(20, 1)           # 2nd gear at 20 km/h ~ 1100 rpm... lower the speed
        d = self.decide(v, UP, speed_mps=8.0 / 3.6)   # 8 km/h -> ~ 450 rpm in 2nd
        self.assertTrue(d.rejected)
        self.assertEqual(d.reason, S.LOW_POST_SHIFT_RPM)

    def test_shift_in_progress_ignores_requests(self):
        v = running_vehicle()
        d = self.decide(v, UP, shifting=True, pending_gear=4)
        self.assertEqual((d.reason, d.shift, d.rejected), (S.SHIFT_IN_PROGRESS, False, False))

    def test_no_shifting_unless_engine_is_running(self):
        for ign in (IgnitionState.OFF, IgnitionState.STARTING):
            d = self.decide(running_vehicle(), UP, ignition=ign)
            self.assertEqual((d.reason, d.shift), (S.ENGINE_NOT_RUNNING, False))

    def test_standstill_selects_first_gear_directly(self):
        v = running_vehicle(2.0, 4)
        d = self.decide(v, KEEP)
        self.assertTrue(d.shift)
        self.assertEqual((d.target_gear, d.reason, d.bypass_cooldown), (1, S.STANDSTILL_RESET, True))

    def test_no_standstill_reset_when_already_in_first_or_moving(self):
        self.assertFalse(self.decide(running_vehicle(2.0, 1), KEEP).shift)
        self.assertFalse(self.decide(running_vehicle(30.0, 3), KEEP).shift)

    def test_cooldown_blocks_a_second_shift(self):
        v = running_vehicle(50, 2)
        first = self.layer.register(self.decide(v, UP), applied=True)
        self.assertTrue(first.shift)
        later = fake_state(v, time_s=v.state.time_s + 0.5, gear=3, speed_mps=60 / 3.6)
        d = self.layer.decide(UP, later)
        self.assertEqual((d.rejected, d.reason), (True, S.COOLDOWN))
        later = fake_state(v, time_s=v.state.time_s + VCFG.transmission.min_time_between_shifts_s + 0.01,
                           gear=3, speed_mps=70 / 3.6)
        self.assertTrue(self.layer.decide(UP, later).shift)

    def test_reversal_lockout_prevents_hunting(self):
        v = running_vehicle(50, 2)
        self.layer.register(self.decide(v, UP), applied=True)
        t_ok = v.state.time_s + VCFG.transmission.min_time_between_shifts_s + 0.1
        later = fake_state(v, time_s=t_ok, gear=3, throttle_effective_pct=50.0)
        d = self.layer.decide(DOWN, later)               # cooldown over, but opposite direction
        self.assertEqual((d.rejected, d.reason), (True, S.REVERSAL_LOCKOUT))
        later = fake_state(v, time_s=v.state.time_s + HCFG.reversal_lockout_s + 0.1, gear=3,
                           throttle_effective_pct=50.0)
        self.assertTrue(self.layer.decide(DOWN, later).shift)

    def test_same_direction_follow_up_is_not_locked_out(self):
        v = running_vehicle(50, 2)
        self.layer.register(self.decide(v, UP), applied=True)
        later = fake_state(v, time_s=v.state.time_s + VCFG.transmission.min_time_between_shifts_s + 0.1,
                           gear=3, speed_mps=70 / 3.6)
        self.assertTrue(self.layer.decide(UP, later).shift)

    def test_bookkeeping_counts_episodes_once(self):
        v = running_vehicle(170, 4)
        for i in range(50):                               # same rejection for 50 steps
            self.layer.register(self.layer.decide(DOWN, fake_state(v, time_s=i * 0.0167)))
        st = self.layer.stats()
        self.assertEqual(st["rejected_by_reason"], {S.OVER_REV: 1})
        self.assertEqual(st["rejected_steps"], 50)
        self.assertEqual(len(self.layer.history), 1)

    def test_transmission_refusal_is_recorded_as_rejection(self):
        v = running_vehicle(50, 2)
        d = self.layer.register(self.decide(v, UP), applied=False)
        self.assertTrue(d.rejected)
        self.assertEqual(d.reason, S.TRANSMISSION_REFUSED)
        self.assertEqual(self.layer.stats()["accepted_upshifts"], 0)

    def test_history_is_bounded(self):
        small = dataclasses.replace(HCFG, history_size=5)
        layer = ShiftSafetyLayer(VCFG, small)
        v = running_vehicle(170, 4)
        for i in range(40):
            reason = layer.decide(DOWN, fake_state(v, time_s=i))
            layer.register(reason)
            layer._last_rejection = None               # force every step to be a new episode
        self.assertLessEqual(len(layer.history), 5)


class StubFuzzy(FuzzyController):
    """Records the arguments of every evaluation (proves the demand reaches the fuzzy input)."""
    def __init__(self):
        super().__init__()
        self.calls = []

    def evaluate_detailed(self, driver_demand, engine_rpm, engine_load, road_gradient,
                          brake_pressure, driving_mode=None, extra_bias=0.0):
        self.calls.append(dict(driver_demand=driver_demand, engine_rpm=engine_rpm,
                               engine_load=engine_load, road_gradient=road_gradient,
                               brake_pressure=brake_pressure, extra_bias=extra_bias))
        return super().evaluate_detailed(driver_demand, engine_rpm, engine_load, road_gradient,
                                         brake_pressure, driving_mode, extra_bias)


class ConstantEstimator:
    def __init__(self, value):
        self.value = value
        self.seen = []

    def predict(self, features):
        self.seen.append(np.array(features))
        return self.value


def drive(controller, vehicle, seconds, throttle, brake=0.0, tick=None):
    n = int(seconds * 60)
    out = None
    for _ in range(n):
        thr = throttle(vehicle.state.time_s) if callable(throttle) else throttle
        out = controller.control(vehicle, thr, brake)
        vehicle.step(thr, brake)
        if tick:
            tick(out, vehicle.state)
    return out


class ControllerTests(unittest.TestCase):
    def fresh(self, mode="normal", grade=0.0, **kw):
        v = Vehicle(VCFG, ConstantGradientRoad(grade))
        v.reset()
        v.start_engine()
        for _ in range(120):
            v.step(0, 0)                 # complete the start sequence
        return v, HybridController(VCFG, HCFG, mode=mode, **kw)

    def test_rules_see_the_real_rpm_while_braking(self):
        for mode in ("eco", "normal", "sport"):              # the braking downshift is the same in every mode
            fz = StubFuzzy()
            v, _ = self.fresh()
            hc = HybridController(VCFG, HCFG, fuzzy=fz, estimator=ConstantEstimator(0.0), mode=mode)
            hc.control(v, 0.0, 50.0)
            self.assertEqual(fz.calls[-1]["engine_rpm"], v.state.engine_rpm)

    def test_estimator_output_is_the_fuzzy_demand_input(self):
        est, fz = ConstantEstimator(73.0), StubFuzzy()
        v, _ = self.fresh()
        hc = HybridController(VCFG, HCFG, fuzzy=fz, estimator=est)
        out = hc.control(v, 30.0, 0.0)
        self.assertEqual(out.demand, 73.0)
        self.assertEqual(fz.calls[-1]["driver_demand"], 73.0)           # NN estimate -> fuzzy
        self.assertEqual(fz.calls[-1]["brake_pressure"], 0.0)
        self.assertEqual(fz.calls[-1]["engine_rpm"], v.state.engine_rpm)
        self.assertEqual(est.seen[-1].shape, (6,))                      # six features -> estimator

    def test_changing_the_estimate_changes_the_decision(self):
        v1, _ = self.fresh()
        v2, _ = self.fresh()
        low = HybridController(VCFG, HCFG, estimator=ConstantEstimator(0.0))
        high = HybridController(VCFG, HCFG, estimator=ConstantEstimator(100.0))
        for v in (v1, v2):
            v.reset(initial_speed_kmh=40, gear=2, engine_running=True)
            v.step(0, 0)
        # rpm ~ 2900 in 2nd @ 40 km/h; low demand + light load upshifts, high demand does not
        s_low = low.control(v1, 0, 0).score
        s_high = high.control(v2, 0, 0).score
        self.assertGreater(s_low, s_high)

    def test_all_modes_use_the_same_pipeline(self):
        scores = {}
        for mode in ("eco", "normal", "sport"):
            v, _ = self.fresh()
            v.reset(initial_speed_kmh=40, gear=2, engine_running=True)
            v.step(0, 0)
            hc = HybridController(VCFG, HCFG, estimator=ConstantEstimator(10.0), mode=mode,
                                  keep_fuzzy_detail=True)
            out = hc.control(v, 10, 0)
            self.assertEqual(out.mode, mode)
            scores[mode] = out
        # Same rules and inputs in every mode; only the RPM the rules see is scaled by the mode character.
        rpms = {m: o.fuzzy.inputs["engine_rpm"] / HCFG.mode_character[m].rpm_scale for m, o in scores.items()}
        for m, o in scores.items():
            self.assertAlmostEqual(rpms[m], rpms["normal"])
            self.assertEqual({k: x for k, x in o.fuzzy.inputs.items() if k != "engine_rpm"},
                             {k: x for k, x in scores["normal"].fuzzy.inputs.items() if k != "engine_rpm"})
        self.assertGreater(scores["eco"].score, scores["sport"].score)

    def test_engine_off_makes_no_shift_decisions(self):
        v = Vehicle(VCFG, ConstantGradientRoad(0.0))
        v.reset()
        hc = HybridController(VCFG, HCFG)
        for _ in range(60):
            out = hc.control(v, 100, 0)
            v.step(100, 0)
        self.assertEqual(out.request, KEEP)
        self.assertEqual(v.state.gear, 1)
        self.assertEqual(hc.safety.stats()["accepted_upshifts"], 0)

    def test_gentle_acceleration_upshifts_through_the_gears_and_stays_valid(self):
        v, hc = self.fresh()
        gears = set()
        drive(hc, v, 40, 45.0, tick=lambda o, s: gears.add(s.gear))
        self.assertGreaterEqual(max(gears), 3)
        self.assertTrue(gears <= {1, 2, 3, 4, 5})
        self.assertLessEqual(v.state.engine_rpm, VCFG.engine.max_safe_rpm + 1)

    def test_steady_cruise_does_not_hunt(self):
        v, hc = self.fresh()
        drive(hc, v, 30, 45.0)
        before = v.transmission.shift_count
        # hold a steady speed with a small proportional throttle for 40 s
        target = 70.0

        def cruise(_t):
            return float(min(100, max(0, 25 + 4 * (target - v.state.speed_kmh))))
        drive(hc, v, 40, cruise)
        self.assertLessEqual(v.transmission.shift_count - before, 2)

    def test_no_rapid_repeat_shifts_over_a_mixed_drive(self):
        v, hc = self.fresh()
        times = []
        last = {"g": 1}

        def tick(o, s):
            if o.decision.shift:
                times.append(o.time_s)
        profile = lambda t: 70.0 if t < 20 else (0.0 if t < 35 else 50.0)
        drive(hc, v, 70, profile, tick=tick)
        gaps = np.diff(times)
        self.assertTrue(len(times) >= 2)
        self.assertGreaterEqual(gaps.min(), VCFG.transmission.min_time_between_shifts_s - 0.05)

    def test_braking_never_produces_an_accepted_upshift(self):
        v, hc = self.fresh()
        drive(hc, v, 20, 60.0)                           # get up to speed first
        ups = []
        drive(hc, v, 8, 0.0, brake=80.0, tick=lambda o, s: ups.append(o.decision.shift and o.request == UP))
        self.assertFalse(any(ups))

    def test_braking_to_a_stop_ends_in_first_gear(self):
        v, hc = self.fresh()
        drive(hc, v, 20, 60.0)
        drive(hc, v, 25, 0.0, brake=60.0)
        self.assertLess(v.state.speed_kmh, 1.0)
        self.assertEqual(v.state.gear, 1)

    def test_braking_from_speed_downshifts_gradually_one_gear_at_a_time(self):
        """Gradual downshift while braking (README design decision 1): 5 -> 4 -> 3 -> 2 -> 1."""
        limit = VCFG.transmission.coast_downshift_max_rpm
        for mode in ("eco", "normal", "sport"):
            v, hc = self.fresh(mode=mode)
            v.reset(initial_speed_kmh=100.0, gear=5, engine_running=True)
            v.step(0, 0)
            events = []
            drive(hc, v, 30, 0.0, brake=50.0,
                  tick=lambda o, s: events.append((o.decision, s)) if o.decision.shift else None)
            self.assertLess(v.state.speed_kmh, 1.0)
            gears = [d.target_gear for d, _ in events]
            self.assertEqual(gears, [4, 3, 2, 1], (mode, gears))                 # one gear at a time
            self.assertTrue(all(d.reason == S.ACCEPTED for d, _ in events), mode)  # fuzzy, not the standstill rule
            for d, _ in events:
                self.assertLessEqual(d.projected_rpm, limit + 1e-6)             # paced by the RPM limit
                self.assertGreater(d.projected_rpm, VCFG.engine.idle_rpm)
            times = [d.time_s for d, _ in events]
            self.assertGreaterEqual(min(np.diff(times)), VCFG.transmission.min_time_between_shifts_s - 0.05)
            self.assertEqual(hc.safety.stats()["accepted_upshifts"], 0)
            self.assertEqual(hc.safety.standstill_resets, 0)

    def test_light_braking_in_top_gear_at_cruise_rpm_holds_the_gear(self):
        v, hc = self.fresh()
        v.reset(initial_speed_kmh=100.0, gear=5, engine_running=True)      # ~2560 rpm in 5th
        v.step(0, 0)
        drive(hc, v, 2, 0.0, brake=10.0)
        self.assertEqual(v.state.gear, 5)
        self.assertFalse(v.state.shifting)

    def test_uphill_heavy_load_does_not_upshift_early(self):
        flat_v, flat = self.fresh(grade=0.0)
        hill_v, hill = self.fresh(grade=8.0)
        t_flat, t_hill = [], []
        drive(flat, flat_v, 25, 80.0, tick=lambda o, s: t_flat.append(s.gear))
        drive(hill, hill_v, 25, 80.0, tick=lambda o, s: t_hill.append(s.gear))
        self.assertLessEqual(np.mean(t_hill), np.mean(t_flat))

    def test_rpm_limit_is_respected_while_driving_with_the_controller(self):
        v, hc = self.fresh(mode="sport")
        peak = []
        drive(hc, v, 40, 100.0, tick=lambda o, s: peak.append(s.engine_rpm))
        self.assertLessEqual(max(peak), VCFG.engine.max_safe_rpm + 1)

    def test_runs_are_deterministic(self):
        def run():
            v, hc = self.fresh()
            log = []
            drive(hc, v, 15, lambda t: 40.0 + 20 * np.sin(t), tick=lambda o, s: log.append((s.gear, round(s.speed_mps, 9))))
            return log
        self.assertEqual(run(), run())

    def test_reset_clears_controller_state(self):
        v, hc = self.fresh()
        drive(hc, v, 10, 60.0)
        hc.reset()
        st = hc.safety.stats()
        self.assertEqual(st["accepted_upshifts"] + st["accepted_downshifts"], 0)
        self.assertEqual(len(hc.safety.history), 0)

    def test_per_step_cost_allows_real_time_at_60hz(self):
        import time
        v, hc = self.fresh()
        t0 = time.perf_counter()
        drive(hc, v, 5, 50.0)
        per_step = (time.perf_counter() - t0) / 300
        self.assertLess(per_step, 1 / 60 / 4)            # < 25 % of one 60 Hz frame


class HybridConfigTests(unittest.TestCase):
    def test_new_hybrid_settings_load_and_validate(self):
        self.assertEqual(HCFG.reversal_lockout_s, 3.0)
        raw = json.load(open(paths.HYBRID_CONFIG_PATH))
        for mutate in (lambda r: r["safety"].update(reversal_lockout_s=-1),
                       lambda r: r["safety"].update(history_size=0),
                       lambda r: r["estimator"].update(heuristic_rate_gain=2),
                       lambda r: r.pop("safety")):
            bad = copy.deepcopy(raw)
            mutate(bad)
            with self.assertRaises(ConfigError):
                parse_hybrid_config(bad)


if __name__ == "__main__":
    unittest.main()
