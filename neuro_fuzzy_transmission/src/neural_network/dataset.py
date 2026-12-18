"""Synthetic driving dataset: scripted Calm / Normal / Aggressive drivers in the real simulation.

Driver Behaviour Generator
--------------------------
Each episode drives the full vehicle simulation (vehicle + Neuro-Fuzzy controller with the
placeholder heuristic estimator) with a :class:`ScriptedDriver`.  The driver has a hidden
*intent* - the desired acceleration intensity ``D`` (0..100 %) - which follows a random sequence
of segments (accelerate / cruise / coast / brake / stop).  The observable pedals are produced
from the intent:

    throttle_target = D * (1 + 0.04 * max(gradient, 0)) + jitter     (more pedal needed uphill)
    throttle       -> follows throttle_target with a first-order lag (tau_pedal) and a rate limit

so the throttle lags, overshoots the label on hills and carries noise: the label is *not* a
copy of the throttle and the network has to infer intent from the throttle rate, speed,
acceleration and gradient as well.

Labels per sample:  ``demand`` = D (0 while braking),  ``style`` = 0 / 0.5 / 1 for the
Calm / Normal / Aggressive generator.  These driver classes exist only in the training data.

Everything is deterministic for a given seed.  Episodes are generated in parallel processes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.hybrid.controller import HybridController
from src.hybrid.estimators import HeuristicDemandEstimator
from src.hybrid.features import FeatureExtractor
from src.simulation.road import Road
from src.simulation.vehicle import Vehicle
from src.utils.config import DRIVING_MODES, ROADS, load_hybrid_config, load_vehicle_config

DRIVER_CLASSES = ("calm", "normal", "aggressive")
STYLE_VALUE = {"calm": 0.0, "normal": 0.5, "aggressive": 1.0}


@dataclass(frozen=True)
class DriverParams:
    accel_demand: Tuple[float, float]     # intent while accelerating
    cruise_demand: Tuple[float, float]    # intent while cruising
    accel_hold_s: Tuple[float, float]
    cruise_hold_s: Tuple[float, float]
    coast_hold_s: Tuple[float, float]
    brake_pct: Tuple[float, float]
    brake_hold_s: Tuple[float, float]
    tau_intent_s: float                   # how quickly the intent itself changes
    tau_pedal_s: float                    # foot lag
    pedal_rate_pct_s: float               # max pedal speed
    vmax_kmh: Tuple[float, float]         # speed above which the driver backs off
    segment_weights: Tuple[float, float, float, float]   # accelerate, cruise, coast, brake
    jitter_pct: float


DRIVERS: Dict[str, DriverParams] = {
    "calm": DriverParams((22, 50), (10, 30), (4, 9), (6, 14), (2, 5), (10, 30), (3, 7),
                         1.2, 0.7, 35.0, (55, 95), (0.30, 0.40, 0.15, 0.15), 1.5),
    "normal": DriverParams((40, 78), (16, 42), (3, 8), (4, 10), (1.5, 4), (22, 55), (2, 5),
                           0.6, 0.35, 80.0, (75, 125), (0.35, 0.35, 0.12, 0.18), 2.5),
    "aggressive": DriverParams((70, 100), (25, 58), (2, 6), (3, 7), (1, 3), (45, 92), (1.2, 3.5),
                               0.22, 0.12, 220.0, (100, 170), (0.45, 0.25, 0.08, 0.22), 4.0),
}


class ScriptedDriver:
    """Hidden-intent driver; ``step(state, dt)`` returns (throttle %, brake %, demand label %)."""

    def __init__(self, cls: str, rng: np.random.Generator, params: Optional[DriverParams] = None) -> None:
        self.p = params or DRIVERS[cls]
        self.rng = rng
        self.intent = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self._jit = 0.0
        self.vmax = rng.uniform(*self.p.vmax_kmh)
        self._new_segment("accelerate")

    def _u(self, lo_hi: Sequence[float]) -> float:
        return float(self.rng.uniform(*lo_hi))

    def _new_segment(self, kind: Optional[str] = None, speed_kmh: float = 0.0) -> None:
        p = self.p
        if kind is None:
            if speed_kmh > self.vmax:
                kind = "brake" if self.rng.random() < 0.5 else "coast"
            elif speed_kmh < 5.0:
                kind = "accelerate"
            else:
                kind = str(self.rng.choice(["accelerate", "cruise", "coast", "brake"], p=np.asarray(p.segment_weights) / sum(p.segment_weights)))
        self.kind = kind
        self.brake_target = 0.0
        if kind == "accelerate":
            self.target, self.left = self._u(p.accel_demand), self._u(p.accel_hold_s)
        elif kind == "cruise":
            self.target, self.left = self._u(p.cruise_demand), self._u(p.cruise_hold_s)
        elif kind == "coast":
            self.target, self.left = 0.0, self._u(p.coast_hold_s)
        elif kind == "brake":
            self.target, self.left = 0.0, self._u(p.brake_hold_s)
            self.brake_target = self._u(p.brake_pct)
        else:  # stop: hold the brake at standstill
            self.target, self.left = 0.0, float(self.rng.uniform(0.8, 3.0))
            self.brake_target = 15.0

    def _follow(self, value: float, target: float, dt: float) -> float:
        p = self.p
        rate = (target - value) / p.tau_pedal_s
        rate = max(-p.pedal_rate_pct_s, min(p.pedal_rate_pct_s, rate))
        return min(100.0, max(0.0, value + rate * dt))

    def step(self, speed_kmh: float, gradient_deg: float, dt: float) -> Tuple[float, float, float]:
        self.left -= dt
        if self.kind == "brake" and speed_kmh < 1.0:
            self._new_segment("stop")
        elif self.left <= 0.0:
            self._new_segment(None, speed_kmh)
        elif self.kind in ("accelerate", "cruise") and speed_kmh > self.vmax + 10.0:
            self._new_segment("brake" if self.rng.random() < 0.6 else "coast")
        p = self.p
        self.intent += (self.target - self.intent) * min(1.0, dt / p.tau_intent_s)
        if self.brake_target > 0:
            self.intent = 0.0                         # braking: no acceleration demand
        self._jit = 0.97 * self._jit + 0.03 * float(self.rng.standard_normal()) * 6.0
        thr_target = 0.0
        if self.intent > 0.5:
            thr_target = self.intent * (1.0 + 0.04 * max(gradient_deg, 0.0)) + p.jitter_pct * self._jit
        self.throttle = self._follow(self.throttle, min(100.0, max(0.0, thr_target)), dt)
        self.brake = self._follow(self.brake, self.brake_target, dt)
        return self.throttle, self.brake, float(self.intent)


def run_episode(args: Tuple[int, str, int, float, int]) -> Dict[str, np.ndarray]:
    """One episode -> recorded samples.  ``args = (episode_id, class, seed, duration_s, record_every)``."""
    episode_id, cls, seed, duration_s, record_every = args
    rng = np.random.default_rng(seed)
    vcfg = load_vehicle_config()
    hcfg = load_hybrid_config()
    road = Road(str(rng.choice(ROADS)), int(rng.integers(0, 1_000_000)))
    vehicle = Vehicle(vcfg, road)
    vehicle.reset(engine_running=True)
    mode = str(rng.choice(DRIVING_MODES))
    ctrl = HybridController(vcfg, hcfg, estimator=HeuristicDemandEstimator(hcfg.heuristic_rate_gain), mode=mode)
    extractor = FeatureExtractor(hcfg)
    driver = ScriptedDriver(cls, rng)
    dt = vehicle.dt
    steps = int(round(duration_s / dt))
    X, D = [], []
    for k in range(steps):
        s = vehicle.state
        thr, brk, demand = driver.step(s.speed_kmh, s.road_gradient_deg, dt)
        feats = extractor.extract(s, thr, brk, dt)
        if k % record_every == 0:
            X.append(feats)
            D.append(demand)
        ctrl.control(vehicle, thr, brk)
        vehicle.step(thr, brk)
    n = len(X)
    return {"X": np.asarray(X), "demand": np.asarray(D), "style": np.full(n, STYLE_VALUE[cls]),
            "episode": np.full(n, episode_id), "cls": np.full(n, DRIVER_CLASSES.index(cls)),
            "road": np.full(n, ROADS.index(road.name) if hasattr(road, "name") else -1),
            "mode": np.full(n, DRIVING_MODES.index(mode))}


def generate(episodes_per_class: int, duration_s: float, record_every: int, seed: int = 0,
             processes: Optional[int] = None, progress=None) -> Dict[str, np.ndarray]:
    """Generate all episodes (parallel) and concatenate them into one dataset dict."""
    seeds = np.random.SeedSequence(seed).generate_state(episodes_per_class * len(DRIVER_CLASSES))
    jobs = []
    for c, cls in enumerate(DRIVER_CLASSES):
        for e in range(episodes_per_class):
            eid = c * episodes_per_class + e
            jobs.append((eid, cls, int(seeds[eid]), float(duration_s), int(record_every)))
    parts: List[Dict[str, np.ndarray]] = []
    if processes == 1:
        for i, j in enumerate(jobs):
            parts.append(run_episode(j))
            if progress:
                progress(i + 1, len(jobs))
    else:
        with Pool(processes) as pool:
            for i, part in enumerate(pool.imap(run_episode, jobs, chunksize=4)):
                parts.append(part)
                if progress:
                    progress(i + 1, len(jobs))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def split_episodes(episode: np.ndarray, cls: np.ndarray, fractions=(0.7, 0.15, 0.15),
                   seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Episode-based split, stratified by driver class -> boolean masks (train, val, test)."""
    rng = np.random.default_rng(seed)
    train, val, test = (np.zeros(len(episode), bool) for _ in range(3))
    for c in np.unique(cls):
        eps = np.unique(episode[cls == c])
        rng.shuffle(eps)
        n_tr = int(math.floor(fractions[0] * len(eps)))
        n_va = int(math.floor(fractions[1] * len(eps)))
        train |= np.isin(episode, eps[:n_tr])
        val |= np.isin(episode, eps[n_tr:n_tr + n_va])
        test |= np.isin(episode, eps[n_tr + n_va:])
    return train, val, test
