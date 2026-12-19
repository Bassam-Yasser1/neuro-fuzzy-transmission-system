"""Create the demo driver profiles ``aggressive``, ``normal`` and ``calm`` by playing the game automatically.

Every profile plays 10 one-minute games in Adaptive mode (default) through the same code as a human player:
ignition, accelerator / brake pedals, 60 Hz session, results, then fine-tuning of the profile's own network
before the next game starts.  Each game draws new driver numbers (pedal depth, foot speed, braking, hold
times, top speed) inside the range of that driving style, and the road changes from game to game.

    python scripts/train_demo_profiles.py                 # refuses to touch profiles that already exist
    python scripts/train_demo_profiles.py --replace       # deletes and re-trains these three profiles only
    python scripts/train_demo_profiles.py --data-dir tmp  # trial run that leaves the game's data alone

Close the game first: a running game keeps its own copy of the profile list and would overwrite the result.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.application import App  # noqa: E402
from src.app.profiles import ProfileStore  # noqa: E402
from src.app.session import DrivingSession, SessionSetup  # noqa: E402
from src.neural_network.dataset import DRIVERS, DriverParams, ScriptedDriver  # noqa: E402
from src.neural_network.labels import BRAKE, BRAKE_ON_PCT, THROTTLE  # noqa: E402
from src.simulation.engine import IgnitionState  # noqa: E402
from src.utils.config import AUTO_MODE, ROADS  # noqa: E402

# test personalization
# creates 3 demo profiles with different behaviors
# runs the game without gui (headless = true)

STYLES: Dict[str, DriverParams] = {
    # Harsher than the aggressive driver of the base dataset: near-full stabs and hard, short braking.
    "aggressive": replace(DRIVERS["aggressive"], accel_demand=(85, 100), cruise_demand=(50, 80),
                          brake_pct=(65, 100), tau_intent_s=0.08, tau_pedal_s=0.05, pedal_rate_pct_s=600.0),
    "normal": DRIVERS["normal"],
    "calm": DRIVERS["calm"],
}


def vary(p: DriverParams, rng: np.random.Generator) -> DriverParams:
    """This game's driver: the same style with different numbers."""
    def scaled(lo_hi: Tuple[float, float], spread: float, top: float = float("inf")) -> Tuple[float, float]:
        k = float(rng.uniform(1 - spread, 1 + spread))
        return min(top, lo_hi[0] * k), min(top, lo_hi[1] * k)

    return replace(
        p, accel_demand=scaled(p.accel_demand, 0.12, 100.0), cruise_demand=scaled(p.cruise_demand, 0.15, 100.0),
        brake_pct=scaled(p.brake_pct, 0.15, 100.0), accel_hold_s=scaled(p.accel_hold_s, 0.25),
        cruise_hold_s=scaled(p.cruise_hold_s, 0.25), coast_hold_s=scaled(p.coast_hold_s, 0.25),
        brake_hold_s=scaled(p.brake_hold_s, 0.2), vmax_kmh=scaled(p.vmax_kmh, 0.1),
        tau_pedal_s=p.tau_pedal_s * float(rng.uniform(0.8, 1.25)),
        pedal_rate_pct_s=p.pedal_rate_pct_s * float(rng.uniform(0.8, 1.25)))


def play(app: App, style: str, road: str, minutes: int, rng: np.random.Generator) -> DrivingSession:
    """Play one whole game, from switching the ignition on until the timer ends."""
    setup = SessionSetup(road, AUTO_MODE, minutes, seed=int(rng.integers(1, 1_000_000)))
    s = DrivingSession(setup, app.vehicle_cfg, app.hybrid_cfg, estimator=app.session_estimator(setup.mode))
    driver = ScriptedDriver(style, rng, vary(STYLES[style], rng))
    s.ignition_on()
    while not s.ended:
        if s.state.ignition is IgnitionState.RUNNING:
            throttle, brake, _ = driver.step(s.state.speed_kmh, s.state.road_gradient_deg, s.dt)
            for pedal, value in ((s.accelerator, throttle), (s.brake, brake)):
                if value > 0.5:
                    pedal.press(value)
                else:
                    pedal.release()
        s.step()
    return s


def describe(s: DrivingSession) -> str:
    F = s.drive_features()
    thr, brk = F[:, THROTTLE], F[:, BRAKE]
    on, braking = thr[thr > 5.0], brk[brk > BRAKE_ON_PCT]
    return (f"{s.elapsed_s:5.1f}s  gas avg {on.mean() if len(on) else 0:3.0f}% max {thr.max():3.0f}%  "
            f"brake avg {braking.mean() if len(braking) else 0:3.0f}%  "
            f"top {max(F[:, 2]):3.0f} km/h  {s.metrics['distance_km']:.2f} km")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the aggressive / normal / calm demo profiles by auto-play")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--minutes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--replace", action="store_true", help="delete and re-train these profiles if they exist")
    ap.add_argument("--data-dir", type=Path, default=None, help="store the profiles here instead of data/")
    args = ap.parse_args()
    if args.games < 1 or args.minutes < 1:
        ap.error("--games and --minutes must be at least 1")

    d = args.data_dir
    app = App(headless=True, audio=False, profiles=ProfileStore.load(d / "profiles.json") if d else None,
              profile_models_dir=d / "profiles" if d else None)
    ok = True
    try:
        if not app.learning.available:
            print("No trained base network (or learning is disabled): run scripts/train_nn.py first.")
            return 1
        existing = [p for p in app.profiles.profiles if p.name.casefold() in STYLES]
        if existing and not args.replace:
            print("Already exists:", ", ".join(p.name for p in existing), "- use --replace to re-train.")
            return 1
        for p in existing:
            app.delete_profile(p.id)

        for k, style in enumerate(STYLES):
            profile = app.create_profile(style)
            rng = np.random.default_rng([args.seed, k])
            print(f"\n=== {style} ===")
            for game in range(args.games):
                road = ROADS[game % len(ROADS)]
                s = play(app, style, road, args.minutes, rng)
                app.record_session(s)                           # statistics + queue the fine-tuning
                while app.learning.busy(profile.id):
                    time.sleep(0.02)
                app.poll_learning()
                trained = app.learning_status.get(profile.id) == "updated"
                ok &= trained
                result = (f"score {100 * profile.learning.style:3.0f} -> {app.mode_for_style(profile.learning.style)}"
                          if trained else app.learning_status.get(profile.id))
                print(f"  game {game + 1:2d} {road:8s} {describe(s)}  {result}", flush=True)
        app.select_profile(next(p.id for p in app.profiles.profiles if p.name == "normal"))
        print("\nSummary")
        for p in app.profiles.profiles:
            if p.name in STYLES:
                print(f"  {p.name:10s} games {p.stats.sessions}, trained {p.learning.sessions}, "
                      f"score {100 * (p.learning.style or 0):.0f} -> {app.mode_for_style(p.learning.style)}")
    finally:
        app.shutdown()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
