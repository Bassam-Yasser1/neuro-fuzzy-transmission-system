"""Tests for the Mamdani fuzzy controller (Track A, step 3)."""
import itertools
import unittest

import numpy as np

from src.fuzzy import (ELSE_RULE_ID, FuzzyController, ShiftRequest, build_rules, parse_rule,
                       trapezoid, triangle, validate_rules)
from src.fuzzy.rules import RULE_TEXTS
from src.utils.config import (FUZZY_INPUT_NAMES, FUZZY_OUTPUT_TERMS, load_fuzzy_config,
                              parse_fuzzy_config)
import copy
import json
from src.utils import paths


def args(demand=50, rpm=3200, load=50, grad=0, brake=0):
    return dict(driver_demand=demand, engine_rpm=rpm, engine_load=load,
                road_gradient=grad, brake_pressure=brake)

# unit testing for the fuzzy controler independently from the whole system

class MembershipTests(unittest.TestCase):
    def test_trapezoid_shape(self):
        self.assertEqual(float(trapezoid(0, 0, 10, 20, 30)), 0.0)
        self.assertAlmostEqual(float(trapezoid(5, 0, 10, 20, 30)), 0.5)
        self.assertEqual(float(trapezoid(15, 0, 10, 20, 30)), 1.0)
        self.assertAlmostEqual(float(trapezoid(25, 0, 10, 20, 30)), 0.5)
        self.assertEqual(float(trapezoid(30, 0, 10, 20, 30)), 0.0)

    def test_shoulders_are_one_at_the_range_edge(self):
        self.assertEqual(float(trapezoid(0, 0, 0, 20, 40)), 1.0)       # left shoulder
        self.assertEqual(float(trapezoid(100, 60, 80, 100, 100)), 1.0)  # right shoulder

    def test_triangle_peak(self):
        self.assertEqual(float(triangle(50, 25, 50, 75)), 1.0)
        self.assertAlmostEqual(float(triangle(37.5, 25, 50, 75)), 0.5)
        self.assertEqual(float(triangle(20, 25, 50, 75)), 0.0)

    def test_all_configured_terms_stay_within_0_1_over_their_ranges(self):
        c = FuzzyController()
        for name, var in c.config.inputs.items():
            for x in np.linspace(var.lower, var.upper, 501):
                for term, mu in c.fuzzify({n: (x if n == name else v.lower)
                                           for n, v in c.config.inputs.items()})[name].items():
                    self.assertTrue(0.0 <= mu <= 1.0, (name, term, x, mu))

    def test_every_input_value_belongs_to_at_least_one_term(self):
        c = FuzzyController()
        for name, var in c.config.inputs.items():
            for x in np.linspace(var.lower, var.upper, 1001):
                degrees = [mf.degree(x) for mf in c._mf[name].values()]
                self.assertGreater(max(degrees), 0.0, f"{name}={x} is not covered by any term")


class RuleBaseTests(unittest.TestCase):
    def test_rule_parsing(self):
        r = parse_rule("T", "IF demand is low AND brake is not high THEN upshift")
        self.assertEqual([(c.variable, c.term, c.negated) for c in r.conditions],
                         [("driver_demand", "low", False), ("brake_pressure", "high", True)])
        self.assertEqual(r.consequent, "upshift")

    def test_bad_rule_text_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_rule("T", "demand is low THEN upshift")
        with self.assertRaises(ValueError):
            parse_rule("T", "IF demand low THEN upshift")

    def test_validation_rejects_unknown_terms_and_consequents(self):
        cfg = load_fuzzy_config()
        with self.assertRaises(ValueError):
            validate_rules([parse_rule("T", "IF demand is huge THEN upshift")], cfg)
        with self.assertRaises(ValueError):
            validate_rules([parse_rule("T", "IF demand is low THEN reverse")], cfg)
        with self.assertRaises(ValueError):
            validate_rules([parse_rule("T", "IF colour is red THEN upshift")], cfg)

    def test_default_rule_base_is_valid_and_has_unique_ids(self):
        rules = build_rules()
        validate_rules(rules, load_fuzzy_config())
        self.assertEqual(len({r.rule_id for r in rules}), len(rules))

    def test_rule_base_has_all_three_consequents(self):
        self.assertEqual({r.consequent for r in build_rules()}, set(FUZZY_OUTPUT_TERMS))

    def test_nuh_marker_expands_to_two_rules(self):
        rules = build_rules([("X", "IF demand is low AND @NUH THEN upshift")])
        self.assertEqual([r.rule_id for r in rules], ["Xa", "Xb"])

    def test_rule_base_is_data_not_code(self):
        self.assertTrue(all(isinstance(t, tuple) and len(t) == 2 for t in RULE_TEXTS))


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.c = FuzzyController()

    def test_score_is_finite_and_in_range_over_a_grid(self):
        g = itertools.product((0, 25, 50, 75, 100), (800, 1800, 3200, 4500, 6000),
                              (0, 30, 60, 100), (-10, -3, 0, 5, 10), (0, 10, 40, 100))
        for d, r, l, gr, b in g:
            for mode in ("eco", "normal", "sport"):
                s = self.c.evaluate(d, r, l, gr, b, driving_mode=mode)
                self.assertTrue(np.isfinite(s) and -100.0 <= s <= 100.0, (d, r, l, gr, b, mode, s))

    def test_documented_ranges_are_accepted_and_out_of_range_is_clamped(self):
        self.assertEqual(self.c.evaluate(**args(0, 800, 0, -10, 0)),
                         self.c.evaluate(**args(-50, 0, -5, -45, -3)))
        self.assertEqual(self.c.evaluate(**args(100, 6000, 100, 10, 100)),
                         self.c.evaluate(**args(900, 9000, 400, 60, 500)))

    def test_non_finite_input_raises(self):
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.c.evaluate(**args(demand=bad))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            self.c.evaluate(**args(), driving_mode="race")
        with self.assertRaises(ValueError):
            FuzzyController(mode="race")

    def test_zero_area_returns_exact_zero_and_maintain(self):
        c = FuzzyController(rules=[])
        c._out_mu = {t: np.zeros_like(v) for t, v in c._out_mu.items()}  # force empty output set
        r = c.evaluate_detailed(**args())
        self.assertTrue(r.zero_area)
        self.assertEqual(r.score, 0.0)
        self.assertEqual(r.action, ShiftRequest.MAINTAIN)

    def test_with_no_rules_the_else_rule_gives_maintain(self):
        r = FuzzyController(rules=[]).evaluate_detailed(**args())
        self.assertEqual(r.firing[ELSE_RULE_ID], 1.0)
        self.assertAlmostEqual(r.score, 0.0, places=6)
        self.assertEqual(r.action, ShiftRequest.MAINTAIN)

    def test_pure_upshift_and_downshift_centroids_have_the_right_sign(self):
        up = FuzzyController(rules=build_rules([("T", "IF demand is low THEN upshift")]))
        down = FuzzyController(rules=build_rules([("T", "IF demand is low THEN downshift")]))
        self.assertGreater(up.evaluate(**args(0)), 40)
        self.assertLess(down.evaluate(**args(0)), -40)

    def test_centroid_matches_a_direct_computation(self):
        r = self.c.evaluate_detailed(**args(10, 3000, 15, 0, 0))
        x = np.linspace(-100, 100, 401)
        expected = float(np.sum(x * r.aggregated) / np.sum(r.aggregated))
        self.assertAlmostEqual(r.raw_score, expected, places=9)

    def test_classify_thresholds(self):
        c = self.c
        self.assertEqual(c.classify(20.0001), ShiftRequest.UPSHIFT)
        self.assertEqual(c.classify(20.0), ShiftRequest.MAINTAIN)
        self.assertEqual(c.classify(-20.0), ShiftRequest.MAINTAIN)
        self.assertEqual(c.classify(-20.0001), ShiftRequest.DOWNSHIFT)

    def test_result_exposes_diagnostics(self):
        r = self.c.evaluate_detailed(**args())
        self.assertEqual(set(r.memberships), set(FUZZY_INPUT_NAMES))
        self.assertTrue(all(0 <= v <= 1 for v in r.firing.values()))
        self.assertEqual(r.mode, "normal")


class RepresentativeBehaviourTests(unittest.TestCase):
    """Sensible shifting for the principles listed in the specification (section 8.5)."""

    def setUp(self):
        self.c = FuzzyController()

    def act(self, **kw):
        return self.c.evaluate_detailed(**args(**kw)).action

    def test_low_demand_high_rpm_upshifts(self):
        self.assertEqual(self.act(demand=5, rpm=5200, load=20), ShiftRequest.UPSHIFT)

    def test_low_demand_medium_rpm_light_load_upshifts(self):
        self.assertEqual(self.act(demand=10, rpm=3000, load=15), ShiftRequest.UPSHIFT)

    def test_medium_demand_medium_rpm_maintains(self):
        self.assertEqual(self.act(demand=50, rpm=3200, load=50), ShiftRequest.MAINTAIN)

    def test_high_demand_low_rpm_downshifts(self):
        self.assertEqual(self.act(demand=90, rpm=1500, load=70), ShiftRequest.DOWNSHIFT)

    def test_high_demand_medium_rpm_heavy_load_does_not_upshift(self):
        self.assertNotEqual(self.act(demand=90, rpm=3200, load=85), ShiftRequest.UPSHIFT)

    def test_high_rpm_near_limit_favours_upshift(self):
        self.assertEqual(self.act(demand=90, rpm=5800, load=80), ShiftRequest.UPSHIFT)

    def test_high_brake_suppresses_upshift_everywhere(self):
        for d, r, l, g in itertools.product(range(0, 101, 10), range(800, 6001, 400),
                                            range(0, 101, 20), (-10, -5, 0, 5, 10)):
            for mode in ("eco", "normal", "sport"):
                res = self.c.evaluate_detailed(d, r, l, g, 100, driving_mode=mode)
                self.assertNotEqual(res.action, ShiftRequest.UPSHIFT, (d, r, l, g, mode, res.score))

    def test_braking_at_medium_rpm_maintains(self):
        self.assertEqual(self.act(demand=0, rpm=3000, load=0, brake=80), ShiftRequest.MAINTAIN)
        self.assertEqual(self.act(demand=0, rpm=3000, load=0, brake=40), ShiftRequest.MAINTAIN)

    def test_any_real_braking_suppresses_upshift_everywhere(self):
        # From 20 % pedal "brake is low" is 0, so no upshift rule can fire at all.
        for d, r, l, g, b in itertools.product(range(0, 101, 25), range(800, 6001, 400),
                                               range(0, 101, 25), (-10, 0, 10), (20, 35, 50, 65)):
            for mode in ("eco", "normal", "sport"):
                res = self.c.evaluate_detailed(d, r, l, g, b, driving_mode=mode)
                self.assertNotEqual(res.action, ShiftRequest.UPSHIFT, (d, r, l, g, b, mode, res.score))

    def test_braking_at_low_rpm_requests_a_downshift(self):
        # Gradual downshift while braking (README design decision 1): medium or high brake
        # pressure with the engine at low revs asks for a lower gear ...
        for brake in (25, 35, 50, 65, 80, 100):
            for rpm in (800, 1000, 1400, 1600):
                self.assertEqual(self.act(demand=0, rpm=rpm, load=0, brake=brake), ShiftRequest.DOWNSHIFT,
                                 (brake, rpm))
        # ... in every driving mode (Eco's +15 bias must not cancel it).  Around 55-60 % pedal the
        # "medium" and "high" brake terms overlap only weakly, so Eco is borderline there; the test
        # uses clearly-medium and clearly-high pressures.
        for mode in ("eco", "normal", "sport"):
            for brake in (40, 80):
                r = self.c.evaluate_detailed(0, 1300, 0, 0, brake, driving_mode=mode)
                self.assertEqual(r.action, ShiftRequest.DOWNSHIFT, (mode, brake, r.score))

    def test_light_brake_or_no_brake_at_low_rpm_maintains(self):
        # Brake fully "low" (<= 5 %) or barely touched: no downshift from the braking rules.
        for brake in (0, 5, 10):
            for rpm in (800, 1000, 1400):
                self.assertEqual(self.act(demand=0, rpm=rpm, load=0, brake=brake), ShiftRequest.MAINTAIN,
                                 (brake, rpm))

    def test_braking_downshift_does_not_depend_on_gradient(self):
        # Downhill braking is treated like level braking: the rule base has no engine braking.
        for g in (-10, -5, 0, 5, 10):
            self.assertEqual(self.act(demand=0, rpm=1200, load=0, grad=g, brake=60), ShiftRequest.DOWNSHIFT)

    def test_uphill_heavy_load_inhibits_upshift_unless_rpm_is_high(self):
        for d, r in itertools.product(range(0, 101, 10), range(800, 4001, 200)):
            res = self.c.evaluate_detailed(d, r, 90, 8, 0)
            self.assertNotEqual(res.action, ShiftRequest.UPSHIFT, (d, r, res.score))

    def test_uphill_heavy_low_rpm_downshifts(self):
        self.assertEqual(self.act(demand=60, rpm=1300, load=90, grad=8), ShiftRequest.DOWNSHIFT)

    def test_downhill_alone_never_causes_a_downshift(self):
        """Downhill with a sensible demand/RPM/load/brake must not request a downshift."""
        for d, r, l, b in itertools.product(range(0, 101, 10), range(800, 6001, 200),
                                            range(0, 101, 20), (0, 5)):
            level = self.c.evaluate_detailed(d, r, l, 0, b).action
            down = self.c.evaluate_detailed(d, r, l, -10, b).action
            if down == ShiftRequest.DOWNSHIFT:
                self.assertEqual(level, ShiftRequest.DOWNSHIFT, (d, r, l, b))

    def test_idle_at_standstill_maintains(self):
        self.assertEqual(self.act(demand=0, rpm=800, load=0), ShiftRequest.MAINTAIN)

    def test_no_contradictory_flip_between_neighbouring_inputs(self):
        """A tiny input change must never swing the score by a large amount."""
        worst = 0.0
        for d, r, l, g, b in itertools.product(range(0, 101, 20), range(800, 6001, 400),
                                               range(0, 101, 25), (-10, 0, 10), (0, 40, 100)):
            s0 = self.c.evaluate(d, r, l, g, b)
            s1 = self.c.evaluate(min(d + 1, 100), min(r + 20, 6000), l, g, b)
            worst = max(worst, abs(s1 - s0))
        self.assertLess(worst, 15.0)


class DrivingModeTests(unittest.TestCase):
    def setUp(self):
        self.c = FuzzyController()

    def test_bias_ordering_eco_over_normal_over_sport(self):
        for case in [(10, 3000, 15, 0, 0), (50, 3200, 50, 0, 0), (90, 1500, 70, 0, 0)]:
            eco = self.c.evaluate(*case, driving_mode="eco")
            normal = self.c.evaluate(*case, driving_mode="normal")
            sport = self.c.evaluate(*case, driving_mode="sport")
            self.assertGreaterEqual(eco, normal)
            self.assertGreaterEqual(normal, sport)

    def test_bias_is_exactly_the_configured_offset(self):
        case = (50, 3200, 50, 0, 0)
        bias = self.c.config.mode_shift_bias
        base = self.c.evaluate(*case, driving_mode="normal")
        self.assertAlmostEqual(self.c.evaluate(*case, driving_mode="eco") - base, bias["eco"])
        self.assertAlmostEqual(self.c.evaluate(*case, driving_mode="sport") - base, bias["sport"])

    def test_all_modes_use_the_same_rule_pipeline(self):
        case = (10, 3000, 15, 0, 0)
        raws = {m: self.c.evaluate_detailed(*case, driving_mode=m).raw_score
                for m in ("eco", "normal", "sport")}
        self.assertEqual(len(set(raws.values())), 1)  # identical inference, only the bias differs

    def test_eco_upshifts_earlier_and_sport_later(self):
        # Pick an input where Normal is close to (but under) the upshift threshold.
        found = False
        for r in range(2000, 5000, 50):
            n = self.c.evaluate(30, r, 30, 0, 0, driving_mode="normal")
            if 12 < n <= 20:
                self.assertEqual(self.c.classify(self.c.evaluate(30, r, 30, 0, 0, driving_mode="eco")),
                                 ShiftRequest.UPSHIFT)
                self.assertEqual(self.c.classify(self.c.evaluate(30, r, 30, 0, 0, driving_mode="sport")),
                                 ShiftRequest.MAINTAIN)
                found = True
                break
        self.assertTrue(found, "no borderline operating point found for the mode comparison")

    def test_default_mode_can_be_switched(self):
        c = FuzzyController(mode="sport")
        self.assertEqual(c.mode, "sport")
        c.set_mode("eco")
        self.assertEqual(c.evaluate(50, 3200, 50, 0, 0), self.c.evaluate(50, 3200, 50, 0, 0, driving_mode="eco"))

    def test_mode_biases_come_from_config(self):
        with open(paths.FUZZY_CONFIG_PATH, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["driving_modes"]["eco"]["shift_score_bias"] = 15.0
        c = FuzzyController(config=parse_fuzzy_config(raw))
        base = c.evaluate(50, 3200, 50, 0, 0, driving_mode="normal")
        self.assertAlmostEqual(c.evaluate(50, 3200, 50, 0, 0, driving_mode="eco") - base, 15.0)


if __name__ == "__main__":
    unittest.main()
