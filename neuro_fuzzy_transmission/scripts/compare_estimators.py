"""Compare the trained neural network with the heuristic demand estimator in the fixed modes.

    python scripts/compare_estimators.py                     # 6 scenarios x Eco/Normal/Sport x seeds 0-4
    python scripts/compare_estimators.py --seeds 0 1 --scenarios steady_cruise

Every scenario x mode x seed is run twice with src.evaluation.runner.run_scenario: once with the trained
network (create_estimator(load_hybrid_config())) and once with HeuristicDemandEstimator. Only the demand
estimator differs; the fuzzy controller, safety layer and vehicle are identical. Means are reported per
scenario x mode and overall.

Outputs: outputs/evaluation/estimator_comparison.json and .csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.runner import MODES, run_scenario  # noqa: E402
from src.evaluation.scenarios import SCENARIOS  # noqa: E402
from src.hybrid.estimators import HeuristicDemandEstimator, create_estimator  # noqa: E402
from src.utils import paths  # noqa: E402
from src.utils.config import load_hybrid_config, load_vehicle_config  # noqa: E402

# compare the nn output with the heuristic
# tells us the effect of nn on the system

METRICS = ("l_per_100km", "total_shifts", "shift_hunting_events", "rejected_shift_requests",
           "response_time_s", "time_in_range_pct")
ESTIMATORS = ("neural_network", "heuristic")


def _mean(values: List[Any]) -> Any:
    nums = [float(v) for v in values if isinstance(v, (int, float))]
    return float(np.mean(nums)) if nums else None


def _fmt(v: Any, width: int = 8) -> str:
    return f"{'N/A':>{width}s}" if v is None else f"{v:{width}.2f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", type=Path, default=paths.OUTPUTS_DIR / "evaluation")
    args = ap.parse_args()

    cfg = load_hybrid_config()
    vcfg = load_vehicle_config()
    estimators = {"neural_network": create_estimator(cfg),
                  "heuristic": HeuristicDemandEstimator(cfg.heuristic_rate_gain)}

    runs: List[Dict[str, Any]] = []
    for name in args.scenarios:
        for mode in args.modes:
            for seed in args.seeds:
                for est_name, est in estimators.items():
                    print(f"running {name} | {mode} | seed {seed} | {est_name}", flush=True)
                    m = run_scenario(SCENARIOS[name], mode, seed, vehicle_cfg=vcfg, estimator=est)["metrics"]
                    runs.append({"scenario": name, "mode": mode, "seed": seed, "estimator": est_name,
                                 **{k: m.get(k) for k in METRICS}})

    def group_means(sel: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {e: {k: _mean([r[k] for r in sel if r["estimator"] == e]) for k in METRICS} for e in ESTIMATORS}

    per_case = []
    for name in args.scenarios:
        for mode in args.modes:
            sel = [r for r in runs if r["scenario"] == name and r["mode"] == mode]
            per_case.append({"scenario": name, "mode": mode, "n_seeds": len(args.seeds), **group_means(sel)})
    overall = group_means(runs)

    result = {
        "description": "Mean metrics per scenario x mode over seeds: trained NN vs heuristic demand estimator "
                       "(fixed modes, style bias off). response_time_s is averaged over runs that have one.",
        "scenarios": args.scenarios, "modes": args.modes, "seeds": args.seeds,
        "heuristic_rate_gain": cfg.heuristic_rate_gain, "metrics": list(METRICS),
        "per_scenario_mode": per_case, "overall": overall, "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "estimator_comparison.json"
    csv_path = args.out / "estimator_comparison.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "mode", "estimator", *[f"{k}_mean" for k in METRICS]])
        for row in per_case:
            for e in ESTIMATORS:
                w.writerow([row["scenario"], row["mode"], e,
                            *["N/A" if row[e][k] is None else row[e][k] for k in METRICS]])
        for e in ESTIMATORS:
            w.writerow(["ALL", "ALL", e, *["N/A" if overall[e][k] is None else overall[e][k] for k in METRICS]])

    heads = ("L/100km", "shifts", "hunting", "rejected", "resp(s)", "inRPM%")
    print(f"\n{'scenario':24s} {'mode':6s} {'est':4s} " + " ".join(f"{h:>8s}" for h in heads))
    for row in per_case + [{"scenario": "OVERALL", "mode": "", **overall}]:
        for e in ESTIMATORS:
            print(f"{row['scenario']:24s} {row['mode']:6s} {'NN' if e == 'neural_network' else 'heur':4s} "
                  + " ".join(_fmt(row[e][k]) for k in METRICS))
    print(f"\nWrote {json_path}\nWrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
