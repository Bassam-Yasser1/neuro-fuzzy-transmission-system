"""Tests for the engine model (torque curve, ignition, load, fuel)."""
import unittest

from src.simulation.engine import Engine, IgnitionState
from src.utils.config import load_vehicle_config


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_vehicle_config()
        self.engine = Engine(self.cfg.engine, self.cfg.fuel)

    def run_engine(self):
        self.engine.request_start()
        self.engine.update(self.cfg.engine.start_duration_s + 0.1)
        self.assertTrue(self.engine.is_running)

    # -- torque curve
    def test_torque_matches_table_points_and_interpolates(self):
        e, c = self.engine, self.cfg.engine
        for rpm, nm in zip(c.torque_curve_rpm, c.torque_curve_nm):
            self.assertAlmostEqual(e.max_torque_nm(rpm), nm)
        mid = (c.torque_curve_nm[2] + c.torque_curve_nm[3]) / 2
        self.assertAlmostEqual(e.max_torque_nm((c.torque_curve_rpm[2] + c.torque_curve_rpm[3]) / 2), mid)

    def test_torque_clamped_outside_table(self):
        self.assertEqual(self.engine.max_torque_nm(0), self.cfg.engine.torque_curve_nm[0])
        self.assertEqual(self.engine.max_torque_nm(99999), self.cfg.engine.torque_curve_nm[-1])

    def test_peak_torque(self):
        self.assertEqual(self.engine.peak_torque_nm, max(self.cfg.engine.torque_curve_nm))

    # -- ignition
    def test_starts_off_with_no_torque_or_fuel(self):
        e = self.engine
        self.assertEqual(e.state, IgnitionState.OFF)
        self.assertEqual(e.torque_nm(1.0, 3000), 0.0)
        self.assertEqual(e.fuel_flow_lph(3000, 100), 0.0)
        self.assertEqual(e.cranking_rpm(), 0.0)

    def test_start_sequence_off_starting_running(self):
        e = self.engine
        self.assertTrue(e.request_start())
        self.assertEqual(e.state, IgnitionState.STARTING)
        self.assertFalse(e.request_start())            # already starting
        self.assertEqual(e.torque_nm(1.0, 800), 0.0)   # no driving torque while starting
        e.update(self.cfg.engine.start_duration_s / 2)
        self.assertAlmostEqual(e.cranking_rpm(), self.cfg.engine.idle_rpm / 2)
        e.update(self.cfg.engine.start_duration_s)
        self.assertEqual(e.state, IgnitionState.RUNNING)

    def test_stop_returns_to_off_from_any_state(self):
        e = self.engine
        self.assertFalse(e.request_stop())             # already off
        e.request_start()
        self.assertTrue(e.request_stop())
        self.assertEqual(e.state, IgnitionState.OFF)
        self.run_engine()
        self.assertTrue(e.request_stop())
        self.assertEqual(e.state, IgnitionState.OFF)

    # -- torque / load
    def test_throttle_scales_torque_and_zero_throttle_gives_zero(self):
        self.run_engine()
        full = self.engine.torque_nm(1.0, 3000)
        self.assertAlmostEqual(self.engine.torque_nm(0.5, 3000), full / 2)
        self.assertEqual(self.engine.torque_nm(0.0, 3000), 0.0)   # no engine braking torque
        self.assertEqual(self.engine.torque_nm(2.0, 3000), full)  # clamped
        self.assertEqual(self.engine.torque_nm(-1.0, 3000), 0.0)

    def test_rev_limiter_cuts_torque_at_max_rpm(self):
        self.run_engine()
        self.assertGreater(self.engine.torque_nm(1.0, self.cfg.engine.max_safe_rpm - 1), 0.0)
        self.assertEqual(self.engine.torque_nm(1.0, self.cfg.engine.max_safe_rpm), 0.0)

    def test_load_is_torque_relative_to_peak(self):
        self.run_engine()
        peak_rpm = self.cfg.engine.torque_curve_rpm[self.cfg.engine.torque_curve_nm.index(self.engine.peak_torque_nm)]
        self.assertAlmostEqual(self.engine.load_pct(self.engine.torque_nm(1.0, peak_rpm)), 100.0)
        self.assertAlmostEqual(self.engine.load_pct(self.engine.torque_nm(0.5, peak_rpm)), 50.0)
        self.assertEqual(self.engine.load_pct(0.0), 0.0)
        # same throttle, lower RPM -> lower load (less torque available)
        self.assertLess(self.engine.load_pct(self.engine.torque_nm(1.0, 1000)),
                        self.engine.load_pct(self.engine.torque_nm(1.0, peak_rpm)))

    # -- fuel
    def test_idle_fuel_flow(self):
        self.run_engine()
        self.assertAlmostEqual(self.engine.fuel_flow_lph(self.cfg.engine.idle_rpm, 0.0),
                               self.cfg.fuel.idle_fuel_flow_lph)

    def test_fuel_flow_increases_with_load_and_rpm(self):
        self.run_engine()
        f = self.engine.fuel_flow_lph
        self.assertGreater(f(3000, 100), f(3000, 20))
        self.assertGreater(f(3000, 0), f(1000, 0))
        self.assertGreater(f(3000, 20), 0)

    def test_fuel_flow_never_negative(self):
        self.run_engine()
        self.assertGreaterEqual(self.engine.fuel_flow_lph(800, -50.0), 0.0)
        self.assertGreaterEqual(self.engine.fuel_flow_lph(0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
