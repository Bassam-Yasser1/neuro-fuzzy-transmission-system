"""Tests for the road gradient profiles."""
import unittest

from src.simulation.road import MAX_GRADIENT_DEG, ConstantGradientRoad, Road


def sample(road, upto_m=30000.0, step_m=5.0):
    return [road.gradient_deg_at(i * step_m) for i in range(int(upto_m / step_m))]


class RoadTests(unittest.TestCase):
    def test_unknown_road_rejected(self):
        with self.assertRaises(ValueError):
            Road("desert")

    def test_same_seed_is_deterministic(self):
        for name in ("city", "highway", "mountain"):
            with self.subTest(name):
                self.assertEqual(sample(Road(name, 7)), sample(Road(name, 7)))

    def test_different_seeds_differ(self):
        self.assertNotEqual(sample(Road("mountain", 1)), sample(Road("mountain", 2)))

    def test_query_order_does_not_change_profile(self):
        forward = Road("mountain", 3)
        backward = Road("mountain", 3)
        ds = [0.0, 12.5, 800.0, 5000.0, 20000.0]
        a = [forward.gradient_deg_at(d) for d in ds]
        b = [backward.gradient_deg_at(d) for d in reversed(ds)][::-1]
        self.assertEqual(a, b)

    def test_gradient_always_within_supported_range(self):
        for name in ("city", "highway", "mountain"):
            g = sample(Road(name, 11))
            self.assertLessEqual(max(g), MAX_GRADIENT_DEG)
            self.assertGreaterEqual(min(g), -MAX_GRADIENT_DEG)

    def test_every_road_starts_on_level_ground(self):
        for name in ("city", "highway", "mountain"):
            road = Road(name, 5)
            for d in range(0, 250, 10):
                self.assertEqual(road.gradient_deg_at(d), 0.0, f"{name} at {d} m")

    def test_negative_distance_is_treated_as_start(self):
        self.assertEqual(Road("city", 1).gradient_deg_at(-50.0), 0.0)

    def test_gradient_is_continuous(self):
        # blended boundaries: no jump larger than 0.5 degrees between points 1 m apart
        for name in ("city", "highway", "mountain"):
            road = Road(name, 4)
            g = [road.gradient_deg_at(float(d)) for d in range(0, 20000)]
            self.assertLess(max(abs(a - b) for a, b in zip(g, g[1:])), 0.5, name)

    def test_every_road_keeps_switching_between_up_level_and_down(self):
        for name in ("city", "highway", "mountain"):
            road = Road(name, 2)
            kinds = []
            for d in range(0, 10000, 5):
                g = road.gradient_deg_at(float(d))
                k = "up" if g > 0.5 else "down" if g < -0.5 else "level"
                if not kinds or kinds[-1] != k:
                    kinds.append(k)
            self.assertIn("up", kinds, name)
            self.assertIn("down", kinds, name)
            self.assertGreater(len(kinds), 12, name)               # many changes within 10 km

    def test_mountain_has_uphill_and_downhill_sections(self):
        g = sample(Road("mountain", 2))
        self.assertGreater(max(g), 3.0)
        self.assertLess(min(g), -3.0)
        steep = sum(1 for x in g if abs(x) > 2.0) / len(g)
        self.assertGreater(steep, 0.4)

    def test_mountain_is_steeper_than_city_and_highway(self):
        def mean_abs(name):
            g = sample(Road(name, 2), upto_m=40000.0)
            return sum(abs(x) for x in g) / len(g)
        self.assertGreater(mean_abs("mountain"), 2 * mean_abs("city"))
        self.assertGreater(mean_abs("mountain"), 2 * mean_abs("highway"))

    def test_constant_gradient_road(self):
        road = ConstantGradientRoad(4.0)
        self.assertEqual(road.gradient_deg_at(0), 4.0)
        self.assertEqual(road.gradient_deg_at(99999), 4.0)
        with self.assertRaises(ValueError):
            ConstantGradientRoad(15.0)


if __name__ == "__main__":
    unittest.main()
