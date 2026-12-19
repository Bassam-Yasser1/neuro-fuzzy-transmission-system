"""Show how the Eco/Normal/Sport shift-score bias changes the upshift points (tuning aid, step A.5).

    python scripts/tune_modes.py                 # current config/fuzzy_controller.json biases
    python scripts/tune_modes.py --bias 8 15 20  # try symmetric +/-bias values

Prints, for constant-throttle accelerations from rest, the speed of the 1->2 and 2->3 upshift per mode.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.tuning import probe_modes, upshift_speed  # noqa: E402
from src.utils.config import load_fuzzy_config  # noqa: E402

# test the effect of the mode bias on the decisions

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bias", nargs="*", type=float, help="symmetric magnitudes to try (eco=+b, sport=-b)")
    ap.add_argument("--throttles", nargs="+", type=float, default=[15, 25, 40, 70, 100])
    ap.add_argument("--duration", type=float, default=70.0)
    args = ap.parse_args()

    cur = load_fuzzy_config().mode_shift_bias
    sets = [{"eco": b, "normal": 0.0, "sport": -b} for b in args.bias] if args.bias else [dict(cur)]
    for bias in sets:
        print(f"\nbias eco={bias['eco']:+.1f} normal={bias['normal']:+.1f} sport={bias['sport']:+.1f}")
        print(f"{'throttle':>8s} | {'1->2 km/h eco/normal/sport':>27s} | {'2->3 km/h eco/normal/sport':>27s} | shifts")
        for thr in args.throttles:
            r = probe_modes(bias, thr, args.duration)
            cell = lambda g: " / ".join(f"{upshift_speed(r[m]['shifts'], g) or '-':>5}" for m in ("eco", "normal", "sport"))
            n = [len(r[m]["shifts"]) for m in ("eco", "normal", "sport")]
            print(f"{thr:7.0f}% | {cell(1):>27s} | {cell(2):>27s} | {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
