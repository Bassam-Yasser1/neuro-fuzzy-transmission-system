"""Run the six automated evaluation scenarios (offline, no mouse input).

    python scripts/run_automated_evaluation.py                    # all scenarios, 3 modes, seed 0
    python scripts/run_automated_evaluation.py --seeds 0 1 2 3 4  # repeat runs (jittered throttle)
    python scripts/run_automated_evaluation.py --scenarios uphill_climb --modes sport --no-plots

Outputs go to outputs/evaluation/<heuristic_dev | neural_network>/ (see src/evaluation/runner.py).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import MODES, SCENARIOS, run_evaluation  # noqa: E402

# uses the previous files to make evaluations on the system

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), help="default: all six")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--noise", type=float, default=1.0, help="seeded throttle jitter amplitude in %% (0 = none)")
    ap.add_argument("--out", type=Path, default=None, help="output directory")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    res = run_evaluation(out_dir=args.out, scenarios=args.scenarios, modes=args.modes, seeds=args.seeds,
                         noise_pct=args.noise, make_plots=not args.no_plots,
                         progress=lambda m: print("running", m))
    meta = res["metadata"]
    print(f"\nWrote {len(res['rows'])} runs to {res['out_dir']}")
    if meta["development_only"]:
        print("\n*** " + meta["warning"] + " ***")
    print(f"\n{'scenario':26s} {'mode':7s} {'seed':>4s} {'shifts':>6s} {'hunt':>4s} {'rej':>3s} {'L/100km':>8s} {'resp(s)':>8s}")
    for r in res["rows"]:
        l100 = r["l_per_100km"]
        rt = r["response_time_s"]
        print(f"{r['scenario']:26s} {r['mode']:7s} {r['seed']:4d} {r['total_shifts']:6d} "
              f"{r['shift_hunting_events']:4d} {r['rejected_shift_requests']:3d} "
              f"{l100 if isinstance(l100, str) else format(l100, '8.2f'):>8s} "
              f"{rt if isinstance(rt, str) else format(rt, '8.2f'):>8s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
