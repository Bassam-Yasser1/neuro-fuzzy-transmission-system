"""Tests for the transmission model (ratios, shift timing, bounds)."""
import unittest

from src.simulation.transmission import Transmission, wheel_rpm
from src.utils.config import load_vehicle_config


class TransmissionTests(unittest.TestCase):
    def setUp(self):
        self.p = load_vehicle_config().transmission
        self.t = Transmission(self.p)

    def finish_shift(self):
        self.t.update(self.p.shift_duration_s + 0.01)

    def test_starts_in_first_gear_not_shifting(self):
        self.assertEqual(self.t.gear, 1)
        self.assertFalse(self.t.shifting)
        self.assertEqual(self.t.shift_count, 0)

    def test_ratios_match_spec(self):
        self.assertEqual([self.t.gear_ratio(g) for g in (1, 2, 3, 4, 5)], [2.8, 1.8, 1.3, 0.95, 0.7])
        self.assertAlmostEqual(self.t.total_ratio(1), 2.8 * 4.0)

    def test_invalid_gear_numbers_raise(self):
        for bad in (0, 6, -1, 2.5, "2", None, True):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    self.t.request_shift(bad)
        with self.assertRaises(ValueError):
            self.t.gear_ratio(0)

    def test_shift_takes_configured_duration(self):
        self.assertTrue(self.t.request_shift(2))
        self.assertTrue(self.t.shifting)
        self.assertEqual(self.t.gear, 1)               # old gear until the shift completes
        self.assertEqual(self.t.pending_gear, 2)
        self.t.update(self.p.shift_duration_s * 0.5)
        self.assertTrue(self.t.shifting)
        self.assertAlmostEqual(self.t.shift_progress, 0.5)
        self.t.update(self.p.shift_duration_s * 0.5 + 1e-9)
        self.assertFalse(self.t.shifting)
        self.assertEqual(self.t.gear, 2)

    def test_ratio_blends_during_shift(self):
        self.t.request_shift(2)
        self.t.update(self.p.shift_duration_s / 2)
        expected = (self.t.total_ratio(1) + self.t.total_ratio(2)) / 2
        self.assertAlmostEqual(self.t.effective_total_ratio(), expected)

    def test_torque_is_cut_while_shifting(self):
        self.assertEqual(self.t.torque_factor, 1.0)
        self.t.request_shift(2)
        self.assertEqual(self.t.torque_factor, self.p.shift_torque_factor)
        self.finish_shift()
        self.assertEqual(self.t.torque_factor, 1.0)

    def test_requests_ignored_while_shifting(self):
        self.t.request_shift(2)
        self.assertFalse(self.t.request_shift(3, bypass_cooldown=True))
        self.assertEqual(self.t.pending_gear, 2)
        self.assertEqual(self.t.shift_count, 1)

    def test_minimum_time_between_shifts(self):
        self.assertTrue(self.t.request_shift(2))
        self.finish_shift()
        self.assertFalse(self.t.request_shift(3))      # cooldown not elapsed
        self.t.update(self.p.min_time_between_shifts_s)
        self.assertTrue(self.t.request_shift(3))

    def test_cooldown_can_be_bypassed_for_standstill_reset(self):
        self.t.request_shift(2)
        self.finish_shift()
        self.assertTrue(self.t.request_shift(1, bypass_cooldown=True))

    def test_shift_to_same_gear_is_refused(self):
        self.assertFalse(self.t.request_shift(1))
        self.assertEqual(self.t.shift_count, 0)

    def test_direct_multi_gear_jump_allowed(self):
        self.t.request_shift(4)
        self.finish_shift()
        self.t.update(5.0)
        self.assertEqual(self.t.gear, 4)
        self.assertTrue(self.t.request_shift(1, bypass_cooldown=True))
        self.finish_shift()
        self.assertEqual(self.t.gear, 1)

    def test_counts_upshifts_and_downshifts(self):
        for target in (2, 3, 2):
            self.t.update(5.0)
            self.assertTrue(self.t.request_shift(target))
            self.finish_shift()
        self.assertEqual((self.t.shift_count, self.t.upshift_count, self.t.downshift_count), (3, 2, 1))

    def test_zero_duration_shift_is_instant(self):
        from dataclasses import replace
        t = Transmission(replace(self.p, shift_duration_s=0.0))
        self.assertTrue(t.request_shift(2))
        self.assertEqual(t.gear, 2)
        self.assertFalse(t.shifting)

    def test_wheel_rpm_formula(self):
        self.assertAlmostEqual(wheel_rpm(0.0, 0.29), 0.0)
        # 100 km/h on a 0.29 m wheel is about 914.7 wheel RPM
        self.assertAlmostEqual(wheel_rpm(100 / 3.6, 0.29), 914.7, delta=0.2)


if __name__ == "__main__":
    unittest.main()
