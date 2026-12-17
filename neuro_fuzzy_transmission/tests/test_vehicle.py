"""Tests for the vehicle physics (acceptance criteria in spec section 13.3)."""
import dataclasses
import math
import unittest

from src.simulation import ConstantGradientRoad, IgnitionState, Road, Vehicle
from src.utils.config import load_vehicle_config

CFG = load_vehicle_config()
DT = CFG.simulation.timestep_s
M, G = CFG.vehicle.mass_kg, CFG.environment.gravity_m_s2


def make(gradient=0.0, running=False, speed_kmh=0.0, gear=1, road=None):
    v = Vehicle(CFG, road if road is not None else ConstantGradientRoad(gradient))
    v.reset(initial_speed_kmh=speed_kmh, gear=gear, engine_running=running)
    return v


def run(v, seconds, throttle=0.0, brake=0.0):
    state = v.state
    for _ in range(round(seconds / DT)):
        state = v.step(throttle, brake)
    return state


class InitialStateTests(unittest.TestCase):
    def test_default_start_is_stationary_first_gear_ignition_off(self):
        s = make().state
        self.assertEqual(s.speed_mps, 0.0)
        self.assertEqual(s.gear, 1)
        self.assertEqual(s.ignition, IgnitionState.OFF)
        self.assertEqual(s.engine_rpm, 0.0)
        self.assertEqual(s.fuel_used_l, 0.0)
        self.assertEqual(s.fuel_level_l, CFG.fuel.initial_fuel_l)

    def test_reset_restores_initial_state(self):
        v = make(running=True)
        run(v, 3, throttle=100)
        v.request_shift(2)
        v.reset()
        s = v.state
        self.assertEqual((s.speed_mps, s.distance_m, s.gear, s.time_s), (0.0, 0.0, 1, 0.0))
        self.assertEqual(s.ignition, IgnitionState.OFF)
        self.assertEqual(v.transmission.shift_count, 0)


class IgnitionTests(unittest.TestCase):
    def test_ignition_off_prevents_engine_powered_movement(self):
        v = make()
        s = run(v, 5, throttle=100)
        self.assertEqual((s.speed_mps, s.distance_m, s.engine_rpm, s.engine_torque_nm), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(s.fuel_flow_lph, 0.0)

    def test_no_driving_torque_while_starting_then_car_can_drive(self):
        v = make()
        v.start_engine()
        s = v.step(100, 0)
        self.assertEqual(s.ignition, IgnitionState.STARTING)
        self.assertEqual(s.engine_torque_nm, 0.0)
        self.assertEqual(s.speed_mps, 0.0)
        s = run(v, CFG.engine.start_duration_s + 0.2, throttle=100)
        self.assertEqual(s.ignition, IgnitionState.RUNNING)
        s = run(v, 2, throttle=100)
        self.assertGreater(s.speed_mps, 1.0)

    def test_engine_idles_at_idle_rpm_when_running_and_stationary(self):
        s = run(make(running=True), 2)
        self.assertEqual(s.engine_rpm, CFG.engine.idle_rpm)
        self.assertEqual(s.speed_mps, 0.0)

    def test_engine_off_while_moving_gives_zero_rpm_torque_and_fuel(self):
        v = make(running=True, speed_kmh=60, gear=3)
        run(v, 1, throttle=50)
        v.stop_engine()
        s = run(v, 1, throttle=100)
        self.assertEqual((s.engine_rpm, s.engine_torque_nm, s.fuel_flow_lph), (0.0, 0.0, 0.0))
        self.assertGreater(s.speed_mps, 0.0)   # car keeps coasting


class DrivingForceTests(unittest.TestCase):
    def test_throttle_produces_traction_and_acceleration(self):
        v = make(running=True)
        s = run(v, 2, throttle=100)
        self.assertGreater(s.f_traction_n, 0.0)
        self.assertGreater(s.speed_mps, 3.0)
        self.assertGreater(s.distance_m, 0.0)

    def test_more_throttle_gives_more_acceleration(self):
        low = run(make(running=True), 2, throttle=30).speed_mps
        high = run(make(running=True), 2, throttle=90).speed_mps
        self.assertGreater(high, low)

    def test_brake_reduces_speed_more_than_coasting(self):
        coast = run(make(running=True, speed_kmh=80, gear=4), 1).speed_mps
        braked = run(make(running=True, speed_kmh=80, gear=4), 1, brake=100).speed_mps
        self.assertLess(braked, coast)
        decel = (80 / 3.6 - braked)
        self.assertTrue(6.0 < decel < 9.5, decel)   # ~ max brake force / mass

    def test_brake_never_reverses_the_car(self):
        v = make(running=True, speed_kmh=10)
        for _ in range(300):
            s = v.step(0, 100)
            self.assertGreaterEqual(s.speed_mps, 0.0)
            self.assertLessEqual(s.f_brake_n, CFG.brakes.max_brake_force_n + 1e-9)
        self.assertEqual(s.speed_mps, 0.0)

    def test_braking_force_scales_with_pressure(self):
        s50 = make(running=True, speed_kmh=80, gear=4).step(0, 50)
        s100 = make(running=True, speed_kmh=80, gear=4).step(0, 100)
        self.assertAlmostEqual(s100.f_brake_n, 2 * s50.f_brake_n, places=6)

    def test_pedal_conflict_brake_suppresses_throttle_above_threshold(self):
        cut = CFG.brakes.torque_cut_brake_percent
        below = make(running=True, speed_kmh=20, gear=2).step(100, cut)
        above = make(running=True, speed_kmh=20, gear=2).step(100, cut + 0.1)
        self.assertGreater(below.f_traction_n, 0.0)
        self.assertEqual(above.f_traction_n, 0.0)
        self.assertEqual(above.throttle_effective_pct, 0.0)
        self.assertEqual(above.throttle_request_pct, 100.0)
        self.assertGreater(above.f_brake_n, 0.0)

    def test_inputs_are_clamped_and_validated(self):
        s = make(running=True).step(250, -20)
        self.assertEqual((s.throttle_request_pct, s.brake_pct), (100.0, 0.0))
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                make(running=True).step(bad, 0)
            with self.assertRaises(ValueError):
                make(running=True).step(0, bad)
        with self.assertRaises(ValueError):
            make(running=True).step(0, 0, dt=0)


class ResistanceTests(unittest.TestCase):
    def test_no_engine_braking_only_drag_and_rolling_decelerate(self):
        v0 = 20.0
        v = make(running=True, speed_kmh=v0 * 3.6, gear=3)
        s = v.step(0, 0)
        self.assertEqual(s.engine_torque_nm, 0.0)
        self.assertEqual(s.f_traction_n, 0.0)
        self.assertEqual(s.f_brake_n, 0.0)
        aero = 0.5 * CFG.environment.air_density_kg_m3 * CFG.vehicle.drag_coefficient * CFG.vehicle.frontal_area_m2 * v0 ** 2
        roll = CFG.vehicle.rolling_resistance_coeff * M * G
        self.assertAlmostEqual(s.accel_mps2, -(aero + roll) / M, places=6)

    def test_coasting_speed_decays_slowly_and_monotonically(self):
        v = make(running=True, speed_kmh=100, gear=4)
        speeds = []
        for _ in range(600):
            speeds.append(v.step(0, 0).speed_mps)
        self.assertTrue(all(a >= b for a, b in zip(speeds, speeds[1:])))
        self.assertGreater(speeds[-1], 15.0)   # only ~0.3 m/s^2 of resistance in 10 s

    def test_aero_drag_grows_with_speed_squared(self):
        s1 = make(running=True, speed_kmh=50, gear=4).step(0, 0)
        s2 = make(running=True, speed_kmh=100, gear=5).step(0, 0)
        self.assertAlmostEqual(s2.f_aero_n / s1.f_aero_n, 4.0, places=6)

    def test_rolling_resistance_follows_cos_of_grade(self):
        flat = make(speed_kmh=30).step(0, 0).f_rolling_n
        steep = make(gradient=8, speed_kmh=30).step(0, 0).f_rolling_n
        self.assertAlmostEqual(steep / flat, math.cos(math.radians(8)), places=9)


class GradientTests(unittest.TestCase):
    def test_grade_force_is_m_g_sin_theta(self):
        for deg in (-8, -3, 0, 4, 9):
            with self.subTest(deg):
                s = make(gradient=deg, speed_kmh=30).step(0, 0)
                self.assertAlmostEqual(s.f_grade_n, M * G * math.sin(math.radians(deg)), places=6)
                self.assertEqual(s.road_gradient_deg, deg)

    def test_uphill_slows_downhill_speeds_up_at_same_throttle(self):
        def speed_after(deg):
            return run(make(gradient=deg, running=True, speed_kmh=50, gear=3), 3, throttle=40).speed_mps
        self.assertLess(speed_after(6), speed_after(0))
        self.assertGreater(speed_after(-6), speed_after(0))

    def test_downhill_accelerates_without_any_engine_braking(self):
        v = make(gradient=-6, running=True, speed_kmh=50, gear=3)
        s = run(v, 2)           # throttle and brake released
        self.assertGreater(s.speed_mps, 50 / 3.6)
        self.assertEqual(s.engine_torque_nm, 0.0)

    def test_stopped_car_does_not_roll_backwards_uphill(self):
        v = make(gradient=6, running=True)
        for _ in range(300):
            s = v.step(0, 0)
            self.assertEqual(s.speed_mps, 0.0)
            self.assertEqual(s.distance_m, 0.0)

    def test_stopped_car_rolls_on_steep_downhill_unless_braked(self):
        self.assertGreater(run(make(gradient=-5), 2).speed_mps, 0.5)
        self.assertEqual(run(make(gradient=-5), 2, brake=100).speed_mps, 0.0)

    def test_state_reports_road_gradient_at_current_distance(self):
        road = Road("mountain", 3)
        v = make(running=True, road=road)
        v.step(100, 0)
        for _ in range(900):
            before = v.state.distance_m
            s = v.step(60, 0)
            self.assertEqual(s.road_gradient_deg, road.gradient_deg_at(before))


class RpmTests(unittest.TestCase):
    def test_rpm_is_wheel_coupled_when_above_lockup_speed(self):
        # 100 km/h in 5th: ~914.7 wheel RPM * 0.7 * 4.0 = ~2561 RPM
        s = make(running=True, speed_kmh=100, gear=5).step(0, 0)
        self.assertAlmostEqual(s.engine_rpm, 2561, delta=3)

    def test_rpm_never_below_idle_while_running(self):
        for kmh in (0, 5, 20, 40):
            self.assertGreaterEqual(make(running=True, speed_kmh=kmh, gear=4).step(0, 0).engine_rpm,
                                    CFG.engine.idle_rpm)

    def test_converter_lets_engine_rev_above_coupled_speed_at_launch(self):
        s = make(running=True).step(100, 0)
        self.assertAlmostEqual(s.engine_rpm, CFG.transmission.converter_stall_rpm, delta=1)
        self.assertGreater(s.f_traction_n, 3000)

    def test_converter_slip_fades_out_by_lockup_speed(self):
        s = make(running=True, speed_kmh=CFG.transmission.converter_lockup_speed_kmh + 1).step(100, 0)
        coupled = make(running=True, speed_kmh=CFG.transmission.converter_lockup_speed_kmh + 1).projected_engine_rpm(1)
        self.assertAlmostEqual(s.engine_rpm, max(coupled, CFG.engine.idle_rpm), delta=2)

    def test_rev_limiter_holds_rpm_near_limit(self):
        v = make(running=True)
        peak_rpm = 0.0
        peak_speed = 0.0
        for _ in range(60 * 30):
            s = v.step(100, 0)
            peak_rpm = max(peak_rpm, s.engine_rpm)
            peak_speed = max(peak_speed, s.speed_kmh)
        self.assertLessEqual(peak_rpm, CFG.engine.max_safe_rpm + 150)
        self.assertLess(peak_speed, 65.0)   # 1st gear tops out near 58 km/h at 6000 RPM

    def test_projected_rpm_for_each_gear(self):
        v = make(running=True, speed_kmh=100, gear=3)
        self.assertAlmostEqual(v.projected_engine_rpm(4), 3476, delta=4)
        self.assertAlmostEqual(v.projected_engine_rpm(5), 2561, delta=3)
        self.assertGreater(v.projected_engine_rpm(2), v.projected_engine_rpm(3))
        with self.assertRaises(ValueError):
            v.projected_engine_rpm(6)

    def test_projected_rpm_at_standstill_is_zero(self):
        self.assertEqual(make(running=True).projected_engine_rpm(1), 0.0)


class ShiftIntegrationTests(unittest.TestCase):
    def test_shift_cuts_torque_then_lowers_rpm(self):
        v = make(running=True, speed_kmh=60, gear=2)
        before = v.step(60, 0)
        self.assertTrue(v.request_shift(3))
        during = v.step(60, 0)
        self.assertTrue(during.shifting)
        self.assertEqual(during.f_traction_n, 0.0)
        self.assertEqual(during.gear, 2)
        after = run(v, CFG.transmission.shift_duration_s + 0.1, throttle=60)
        self.assertFalse(after.shifting)
        self.assertEqual(after.gear, 3)
        self.assertLess(after.engine_rpm, before.engine_rpm)
        self.assertGreater(after.f_traction_n, 0.0)

    def test_zero_to_100_with_scripted_shifts_is_plausible(self):
        v = make(running=True)
        t = None
        for _ in range(60 * 40):
            s = v.step(100, 0)
            if s.engine_rpm > 5500 and s.gear < 5 and not s.shifting:
                v.request_shift(s.gear + 1)
            if s.speed_kmh >= 100:
                t = s.time_s
                break
        self.assertIsNotNone(t, "never reached 100 km/h")
        self.assertTrue(8.0 < t < 20.0, f"0-100 km/h took {t:.1f} s")


class FuelAndDistanceTests(unittest.TestCase):
    def test_idle_fuel_use_matches_idle_flow(self):
        s = run(make(running=True), 60)
        self.assertAlmostEqual(s.fuel_used_l, CFG.fuel.idle_fuel_flow_lph / 3600.0 * 60, places=6)
        self.assertEqual(s.distance_m, 0.0)

    def test_fuel_and_distance_are_monotonic_and_non_negative(self):
        v = make(running=True)
        prev_fuel = prev_dist = 0.0
        for i in range(60 * 60):
            throttle = 80 if (i // 300) % 2 == 0 else 0
            brake = 40 if (i // 300) % 4 == 3 else 0
            s = v.step(throttle, brake)
            if s.engine_rpm > 5200 and s.gear < 5 and not s.shifting:
                v.request_shift(s.gear + 1)
            self.assertGreaterEqual(s.fuel_used_l, prev_fuel)
            self.assertGreaterEqual(s.distance_m, prev_dist)
            self.assertGreaterEqual(s.fuel_flow_lph, 0.0)
            self.assertGreaterEqual(s.fuel_level_l, 0.0)
            self.assertGreaterEqual(s.speed_mps, 0.0)
            prev_fuel, prev_dist = s.fuel_used_l, s.distance_m
        self.assertGreater(prev_dist, 100.0)

    def test_distance_is_integral_of_speed(self):
        v = make(running=True)
        distance = 0.0
        prev_speed = 0.0
        for i in range(600):
            s = v.step(70 if i < 400 else 0, 0)
            distance += prev_speed * DT
            prev_speed = s.speed_mps
            self.assertAlmostEqual(s.distance_m, distance, places=9)

    def test_fuel_level_decreases_by_fuel_used(self):
        s = run(make(running=True), 120, throttle=30)
        self.assertAlmostEqual(s.fuel_level_l, CFG.fuel.initial_fuel_l - s.fuel_used_l, places=9)

    def test_consumption_in_plausible_range_at_steady_cruise(self):
        v = make(running=True, speed_kmh=100, gear=4)
        for _ in range(60 * 60):          # hold ~100 km/h with a crude throttle controller
            s = v.state
            v.step(min(100.0, max(0.0, 20 + 8 * (100 - s.speed_kmh))), 0)
        s = v.state
        l_per_100km = s.fuel_used_l / (s.distance_m / 1000.0) * 100.0
        self.assertTrue(3.0 < l_per_100km < 12.0, l_per_100km)


class LoadTests(unittest.TestCase):
    def test_load_is_zero_without_throttle_and_grows_with_it(self):
        v = make(running=True, speed_kmh=60, gear=3)
        self.assertEqual(v.step(0, 0).engine_load_pct, 0.0)
        low = make(running=True, speed_kmh=60, gear=3).step(30, 0).engine_load_pct
        high = make(running=True, speed_kmh=60, gear=3).step(90, 0).engine_load_pct
        self.assertTrue(0.0 < low < high <= 100.0)


class GeneralTests(unittest.TestCase):
    def test_simulation_is_deterministic(self):
        def trace():
            v = make(running=True, road=Road("mountain", 9))
            return [dataclasses.astuple(v.step(40 + (i % 50), 0)) for i in range(1200)]
        self.assertEqual(trace(), trace())

    def test_state_snapshots_are_immutable(self):
        s = make().state
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.speed_mps = 5.0

    def test_unit_helpers(self):
        s = make(speed_kmh=36).state
        self.assertAlmostEqual(s.speed_mps, 10.0)
        self.assertAlmostEqual(s.speed_kmh, 36.0)
        self.assertAlmostEqual(run(make(running=True, speed_kmh=36), 1).distance_km * 1000,
                               run(make(running=True, speed_kmh=36), 1).distance_m)

    def test_all_state_values_finite_over_long_mixed_run(self):
        v = make(running=True, road=Road("mountain", 1))
        for i in range(60 * 120):
            s = v.step((i * 7) % 101, (i * 3) % 11 * 9 if i % 400 > 300 else 0)
            if s.engine_rpm > 5400 and s.gear < 5 and not s.shifting:
                v.request_shift(s.gear + 1)
            if s.engine_rpm < 1300 and s.gear > 1 and not s.shifting and s.speed_kmh > 5:
                v.request_shift(s.gear - 1)
            for value in dataclasses.astuple(s):
                if isinstance(value, float):
                    self.assertTrue(math.isfinite(value))


if __name__ == "__main__":
    unittest.main()
