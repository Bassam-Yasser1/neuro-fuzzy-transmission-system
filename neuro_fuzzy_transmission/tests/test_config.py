"""Tests for configuration loading and validation (Track A, step 1)."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from src.utils import paths
from src.utils.config import (
    AppConfig, ConfigError, FEATURE_NAMES, FUZZY_INPUT_NAMES,
    load_app_config, load_fuzzy_config, load_hybrid_config, load_vehicle_config,
    parse_fuzzy_config, parse_hybrid_config, parse_vehicle_config, save_app_config,
)


def _raw(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class VehicleConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_vehicle_config()
        self.raw = _raw(paths.VEHICLE_CONFIG_PATH)

    def test_fixed_spec_values_are_preserved(self):
        c = self.cfg
        self.assertEqual(c.vehicle.mass_kg, 1200.0)
        self.assertEqual(c.vehicle.wheel_radius_m, 0.29)
        self.assertEqual(c.vehicle.drivetrain_efficiency, 0.85)
        self.assertEqual(c.transmission.final_drive_ratio, 4.0)
        self.assertEqual(c.transmission.gear_ratios, (2.8, 1.8, 1.3, 0.95, 0.7))
        self.assertEqual(c.engine.idle_rpm, 800.0)
        self.assertEqual(c.engine.max_safe_rpm, 6000.0)
        self.assertEqual(c.simulation.physics_hz, 60)
        self.assertAlmostEqual(c.simulation.timestep_s, 1 / 60)

    def test_starting_defaults_are_within_spec_ranges(self):
        t = self.cfg.transmission
        self.assertTrue(1.0 <= t.min_time_between_shifts_s <= 1.5)
        self.assertTrue(0.3 <= t.shift_duration_s <= 0.5)
        self.assertEqual(self.cfg.brakes.torque_cut_brake_percent, 5.0)
        self.assertTrue(10 <= self.cfg.simulation.telemetry_rate_hz <= 20)

    def test_telemetry_samples_every_three_physics_steps(self):
        self.assertEqual(self.cfg.simulation.telemetry_every_n_steps, 3)

    def test_torque_curve_peaks_between_3000_and_3500_rpm(self):
        e = self.cfg.engine
        peak_rpm = e.torque_curve_rpm[e.torque_curve_nm.index(max(e.torque_curve_nm))]
        self.assertTrue(3000 <= peak_rpm <= 3500)

    def test_invalid_values_are_rejected(self):
        def mutate(fn):
            raw = copy.deepcopy(self.raw)
            fn(raw)
            return raw

        cases = {
            "three gears only": lambda r: r["transmission"].update(gear_ratios=[2.8, 1.5, 1.0]),
            "four gears": lambda r: r["transmission"].update(gear_ratios=[2.8, 1.55, 1.0, 0.7]),
            "six gears": lambda r: r["transmission"].update(gear_ratios=[3, 2, 1.5, 1.2, 1.0, 0.7]),
            "ratios not decreasing": lambda r: r["transmission"].update(gear_ratios=[2.8, 1.0, 1.55, 0.7]),
            "coast downshift rpm below idle": lambda r: r["transmission"].update(coast_downshift_max_rpm=500),
            "coast downshift rpm above max": lambda r: r["transmission"].update(coast_downshift_max_rpm=7000),
            "negative mass": lambda r: r["vehicle"].update(mass_kg=-5),
            "efficiency above 1": lambda r: r["vehicle"].update(drivetrain_efficiency=1.2),
            "idle above max rpm": lambda r: r["engine"].update(idle_rpm=7000),
            "torque rpm not increasing": lambda r: r["engine"].update(torque_curve_rpm=[800, 1000, 1000] + list(range(1500, 7000, 500))[:9]),
            "torque curve length mismatch": lambda r: r["engine"].update(torque_curve_nm=[100, 110]),
            "torque curve misses max rpm": lambda r: r["engine"].update(
                torque_curve_rpm=[800, 3000, 5000], torque_curve_nm=[80, 120, 100]),
            "telemetry not a divisor of physics": lambda r: r["simulation"].update(telemetry_rate_hz=25),
            "initial fuel above tank": lambda r: r["fuel"].update(initial_fuel_l=99),
            "brake cut over 100": lambda r: r["brakes"].update(torque_cut_brake_percent=150),
            "unknown key": lambda r: r["vehicle"].update(typo_key=1),
            "missing key": lambda r: r["vehicle"].pop("mass_kg"),
            "missing section": lambda r: r.pop("fuel"),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                with self.assertRaises(ConfigError):
                    parse_vehicle_config(mutate(fn))

    def test_missing_and_corrupt_files_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_vehicle_config(Path(tmp) / "nope.json")
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_vehicle_config(bad)


class FuzzyConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_fuzzy_config()
        self.raw = _raw(paths.FUZZY_CONFIG_PATH)

    def test_five_inputs_in_documented_order(self):
        self.assertEqual(tuple(self.cfg.inputs), FUZZY_INPUT_NAMES)

    def test_each_input_has_three_terms_with_expected_names(self):
        expected = {
            "driver_demand": {"low", "medium", "high"},
            "engine_rpm": {"low", "medium", "high"},
            "engine_load": {"light", "medium", "heavy"},
            "road_gradient": {"downhill", "level", "uphill"},
            "brake_pressure": {"low", "medium", "high"},
        }
        for name, terms in expected.items():
            self.assertEqual(set(self.cfg.inputs[name].terms), terms, name)

    def test_membership_definitions_match_spec_table(self):
        i = self.cfg.inputs
        self.assertEqual(i["driver_demand"].terms["low"].params, (0, 0, 20, 40))
        self.assertEqual(i["driver_demand"].terms["medium"].params, (25, 50, 75))
        self.assertEqual(i["engine_rpm"].terms["high"].params, (4000, 4800, 6000, 6000))
        self.assertEqual(i["road_gradient"].terms["level"].params, (-3, 0, 3))
        self.assertEqual(i["brake_pressure"].terms["medium"].params, (10, 35, 65))
        self.assertEqual(self.cfg.output.terms["downshift"].params, (-100, -100, -60, -15))
        self.assertEqual(self.cfg.output.terms["upshift"].params, (15, 60, 100, 100))
        self.assertEqual((self.cfg.output.lower, self.cfg.output.upper), (-100, 100))

    def test_input_ranges(self):
        r = {k: (v.lower, v.upper) for k, v in self.cfg.inputs.items()}
        self.assertEqual(r["engine_rpm"], (800, 6000))
        self.assertEqual(r["road_gradient"], (-10, 10))
        self.assertEqual(r["driver_demand"], (0, 100))

    def test_thresholds_and_mode_biases(self):
        self.assertEqual(self.cfg.upshift_above, 20)
        self.assertEqual(self.cfg.downshift_below, -20)
        b = self.cfg.mode_shift_bias
        self.assertEqual(b["normal"], 0)
        self.assertGreater(b["eco"], 0)      # Eco favours earlier upshifts
        self.assertLess(b["sport"], 0)       # Sport resists upshifts

    def test_invalid_values_are_rejected(self):
        def mutate(fn):
            raw = copy.deepcopy(self.raw)
            fn(raw)
            return raw

        cases = {
            "triangle with 4 params": lambda r: r["inputs"]["driver_demand"]["terms"]["medium"].update(params=[25, 50, 60, 75]),
            "decreasing params": lambda r: r["inputs"]["driver_demand"]["terms"]["medium"].update(params=[75, 50, 25]),
            "params outside range": lambda r: r["inputs"]["engine_rpm"]["terms"]["low"].update(params=[0, 800, 1400, 2300]),
            "unknown shape": lambda r: r["inputs"]["driver_demand"]["terms"]["low"].update(type="gaussian"),
            "missing input": lambda r: r["inputs"].pop("brake_pressure"),
            "missing output term": lambda r: r["output"]["terms"].pop("maintain"),
            "missing driving mode": lambda r: r["driving_modes"].pop("sport"),
            "thresholds reversed": lambda r: r["thresholds"].update(upshift_above=-30),
            "too few defuzz samples": lambda r: r["defuzzification"].update(samples=10),
            "zero width function": lambda r: r["inputs"]["driver_demand"]["terms"]["low"].update(params=[5, 5, 5, 5]),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                with self.assertRaises(ConfigError):
                    parse_fuzzy_config(mutate(fn))


class HybridConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_hybrid_config()
        self.raw = _raw(paths.HYBRID_CONFIG_PATH)

    def test_trained_neural_network_is_the_default_estimator(self):
        self.assertEqual(self.cfg.estimator_type, "neural_network")

    def test_style_section(self):
        self.assertGreater(self.cfg.style.score_bias_gain, 0)
        self.assertGreater(self.cfg.style.ema_time_constant_s, 0)
        for mutate in (lambda r: r["style"].update(score_bias_gain=-1),
                       lambda r: r["style"].update(ema_time_constant_s=0),
                       lambda r: r["style"].update(extra=1),
                       lambda r: r["style"].update(auto_mode_thresholds=[0.6, 0.4]),
                       lambda r: r["style"].update(auto_mode_thresholds=[0.4]),
                       lambda r: r["style"].update(auto_mode_hysteresis=0.5),
                       lambda r: r.pop("style")):
            bad = copy.deepcopy(self.raw)
            mutate(bad)
            with self.subTest(bad=bad.get("style")):
                with self.assertRaises(ConfigError):
                    parse_hybrid_config(bad)

    def test_feature_order_matches_spec(self):
        self.assertEqual(self.cfg.feature_names, FEATURE_NAMES)
        self.assertEqual(len(self.cfg.features), 6)

    def test_feature_bounds(self):
        b = dict(zip(self.cfg.feature_names, self.cfg.feature_bounds))
        self.assertEqual(b["throttle_percent"], (0, 100))
        self.assertEqual(b["throttle_rate_pct_per_s"], (-100, 100))
        self.assertEqual(b["road_gradient_deg"], (-10, 10))

    def test_invalid_values_are_rejected(self):
        swapped = copy.deepcopy(self.raw)
        swapped["features"][0], swapped["features"][1] = swapped["features"][1], swapped["features"][0]
        bad_type = copy.deepcopy(self.raw)
        bad_type["estimator"]["type"] = "magic"
        short = copy.deepcopy(self.raw)
        short["features"].pop()
        bad_clip = copy.deepcopy(self.raw)
        bad_clip["features"][0]["clip"] = [100, 0]
        for name, raw in {"swapped order": swapped, "bad estimator": bad_type,
                          "five features": short, "inverted clip": bad_clip}.items():
            with self.subTest(name):
                with self.assertRaises(ConfigError):
                    parse_hybrid_config(raw)


class AppConfigTests(unittest.TestCase):
    def test_shipped_settings_match_defaults(self):
        self.assertEqual(load_app_config(), AppConfig())

    def test_defaults_follow_spec(self):
        app = AppConfig().app
        self.assertEqual(app.session_default_minutes, 5)
        self.assertEqual((app.session_min_minutes, app.session_max_minutes), (1, 30))
        self.assertEqual(AppConfig().user.speed_unit, "kmh")

    def test_save_and_reload_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            cfg = AppConfig()
            cfg.user.audio_volume = 0.25
            cfg.user.audio_muted = True
            cfg.user.fullscreen = True
            cfg.user.speed_unit = "mph"
            save_app_config(cfg, path)
            self.assertEqual(load_app_config(path), cfg)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["settings.json"])  # no temp files left

    def test_missing_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_app_config(Path(tmp) / "absent.json"), AppConfig())

    def test_corrupt_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text("{{{ nope", encoding="utf-8")
            self.assertEqual(load_app_config(path), AppConfig())

    def test_invalid_user_section_keeps_valid_app_section(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({
                "user": {"audio_volume": 7.5},
                "app": {"session_default_minutes": 10},
            }), encoding="utf-8")
            cfg = load_app_config(path)
            self.assertEqual(cfg.user, AppConfig().user)        # invalid -> defaults
            self.assertEqual(cfg.app.session_default_minutes, 10)  # valid -> kept

    def test_missing_keys_are_filled_from_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"user": {"speed_unit": "mph"}}), encoding="utf-8")
            cfg = load_app_config(path)
            self.assertEqual(cfg.user.speed_unit, "mph")
            self.assertEqual(cfg.user.audio_volume, 0.7)

    def test_saving_invalid_settings_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig()
            cfg.user.speed_unit = "furlongs"
            with self.assertRaises(ConfigError):
                save_app_config(cfg, Path(tmp) / "settings.json")


if __name__ == "__main__":
    unittest.main()
