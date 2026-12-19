"""Automated evaluation runner: scenarios x driving modes x seeds -> CSV, JSON and plots.

Output layout (``outputs/evaluation/<label>/``; label = ``heuristic_dev`` or ``neural_network``)::

    run_metadata.json        global metadata (estimator, seeds, settings, config file hashes ...)
    summary.csv / .json      one row per run (scenario, mode, seed, all metrics)
    summary_stats.csv        mean / std over seeds per scenario x mode (only if > 1 seed)
    telemetry/<run>.csv      raw telemetry at the logging rate (20 Hz)
    runs/<run>.json          per-run metadata, metrics, accepted shifts, rejected requests
    plots/<scenario>_<mode>.png     speed / RPM / gear / demand + shift score
    plots/<scenario>_modes.png      Eco vs Normal vs Sport overlay (seed = first seed)

Nothing here is hardcoded: every number comes from running the simulation.  While the placeholder
heuristic estimator is configured, the outputs are labelled ``DEVELOPMENT ONLY`` everywhere.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.evaluation.metrics import EvalSettings, compute_metrics, response_time
from src.evaluation.scenarios import SCENARIOS, Scenario
from src.evaluation.session import run_session
from src.evaluation.telemetry import SessionRecorder, SessionResult
from src.hybrid.controller import HybridController
from src.hybrid.estimators import DemandEstimator
from src.simulation import ConstantGradientRoad, Vehicle
from src.utils import paths
from src.utils.config import (NUM_GEARS, VehicleConfig, load_fuzzy_config, load_hybrid_config,
                              load_vehicle_config)

MODES = ("eco", "normal", "sport")
DEV_WARNING = ("DEVELOPMENT ONLY: produced with the placeholder heuristic demand estimator. "
               "Do not report these numbers as Neuro-Fuzzy results.")

#   evaluating the whole system by making simulation on different scenarios
#   evaluate whether the nn gives proper outputs

def run_name(scenario: str, mode: str, seed: int) -> str:
    return f"{scenario}_{mode}_seed{seed}"


def run_scenario(scenario: Scenario, mode: str, seed: int = 0, *, vehicle_cfg: Optional[VehicleConfig] = None,
                 estimator: Optional[DemandEstimator] = None, noise_pct: float = 1.0,
                 settings: EvalSettings = EvalSettings()) -> Dict[str, Any]:
    """Run one scenario; returns ``{"result", "metrics", "meta"}``."""
    cfg = vehicle_cfg or load_vehicle_config()
    hybrid_cfg = load_hybrid_config()
    vehicle = Vehicle(cfg, ConstantGradientRoad(scenario.gradient_deg))
    controller = HybridController(cfg, hybrid_cfg, estimator=estimator, mode=mode,
                                  use_style=(mode == "auto"))
    estimator_type = hybrid_cfg.estimator_type if estimator is None else type(estimator).__name__
    meta = {
        "scenario": scenario.name, "title": scenario.title, "description": scenario.description,
        "tests": scenario.tests, "mode": mode, "seed": seed, "throttle_noise_pct": noise_pct,
        "duration_s": scenario.duration_s, "gradient_deg": scenario.gradient_deg,
        "initial_speed_kmh": scenario.initial_speed_kmh, "initial_gear": scenario.initial_gear,
        "scenario_parameters": scenario.parameters, "estimator": estimator_type,
        "development_only": estimator_type == "heuristic" or estimator_type == "HeuristicDemandEstimator",
        "physics_hz": cfg.simulation.physics_hz, "telemetry_rate_hz": cfg.simulation.telemetry_rate_hz,
    }
    recorder = SessionRecorder(cfg, near_limit_fraction=settings.near_limit_fraction, meta=meta)

#   result of the simulation
    result = run_session(vehicle, controller, scenario.make_driver(seed, noise_pct), scenario.duration_s,
                         recorder, initial_speed_kmh=scenario.initial_speed_kmh,
                         initial_gear=scenario.initial_gear, engine_running=True)
    metrics = compute_metrics(result, settings, cfg.simulation.min_distance_for_consumption_km)
    exp = scenario.expectation
    if exp is not None:
        rt = response_time(result.shift_events, exp.change_time_s, exp.direction, exp.max_wait_s)
        metrics["response_time_s"] = rt
        metrics["response_expectation"] = exp.description
        metrics["response_met"] = rt is not None
    else:
        metrics["response_time_s"] = None
        metrics["response_met"] = None
    return {"result": result, "metrics": metrics, "meta": meta}


# --------------------------------------------------------------------------- export
def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def write_telemetry_csv(result: SessionResult, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(result.columns)
        for row in result.samples:
            w.writerow([f"{v:.6g}" for v in row])


def _flat(metrics: Dict[str, Any]) -> Dict[str, Any]:
    flat = {}
    for k, v in metrics.items():
        if isinstance(v, dict):
            flat[k] = json.dumps(v, sort_keys=True)
        elif v is None:
            flat[k] = "N/A"
        else:
            flat[k] = v
    return flat


def _write_summary_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


_NUMERIC_STATS = ("fuel_used_l", "l_per_100km", "avg_speed_kmh", "distance_km", "avg_rpm", "total_shifts",
                  "upshifts", "downshifts", "direction_reversals", "shift_hunting_events",
                  "rejected_shift_requests", "time_near_rpm_limit_s", "time_in_range_pct", "response_time_s")


def _stats_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["scenario"], r["mode"]), []).append(r)
    out = []
    for (scenario, mode), rs in groups.items():
        row: Dict[str, Any] = {"scenario": scenario, "mode": mode, "n_seeds": len(rs)}
        for key in _NUMERIC_STATS:
            vals = [r[key] for r in rs if isinstance(r.get(key), (int, float))]
            row[f"{key}_mean"] = float(np.mean(vals)) if vals else "N/A"
            row[f"{key}_std"] = float(np.std(vals)) if vals else "N/A"
        out.append(row)
    return out


# --------------------------------------------------------------------------- plots
def _plot_run(result: SessionResult, meta: Dict[str, Any], path: Path, up: float, down: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = result.column("time_s")
    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    axes[0].plot(t, result.column("speed_kmh"), color="tab:blue")
    axes[0].set_ylabel("speed (km/h)")
    axes[1].plot(t, result.column("engine_rpm"), color="tab:red")
    axes[1].set_ylabel("engine RPM")
    axes[2].step(t, result.column("gear"), where="post", color="tab:green")
    axes[2].set_ylabel("gear")
    axes[2].set_yticks(list(range(1, NUM_GEARS + 1)))
    axes[3].plot(t, result.column("throttle_pct"), label="throttle", color="tab:orange")
    axes[3].plot(t, result.column("brake_pct"), label="brake", color="tab:gray")
    axes[3].plot(t, result.column("demand_pct"), label="demand estimate", color="tab:purple")
    axes[3].set_ylabel("%")
    axes[3].legend(loc="upper right", fontsize=8)
    axes[4].plot(t, result.column("shift_score"), color="black")
    axes[4].axhline(up, color="tab:green", linestyle="--", linewidth=1)
    axes[4].axhline(down, color="tab:red", linestyle="--", linewidth=1)
    axes[4].set_ylabel("fuzzy shift score")
    axes[4].set_xlabel("time (s)")
    for ev in result.shift_events:
        for ax in axes:
            ax.axvline(ev.time_s, color="gray", alpha=0.25, linewidth=0.8)
    for ax in axes:
        ax.grid(alpha=0.3)
    title = f"{meta['title']} - {meta['mode'].capitalize()} (seed {meta['seed']})"
    if meta.get("development_only"):
        title += "\n[DEVELOPMENT ONLY - heuristic estimator]"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_modes(results: Dict[str, SessionResult], meta: Dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"eco": "tab:green", "normal": "tab:blue", "sport": "tab:red"}
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for mode, res in results.items():
        t = res.column("time_s")
        axes[0].plot(t, res.column("speed_kmh"), label=mode, color=colors[mode])
        axes[1].plot(t, res.column("engine_rpm"), label=mode, color=colors[mode])
        axes[2].step(t, res.column("gear"), where="post", label=mode, color=colors[mode])
    axes[0].set_ylabel("speed (km/h)")
    axes[1].set_ylabel("engine RPM")
    axes[2].set_ylabel("gear")
    axes[2].set_yticks(list(range(1, NUM_GEARS + 1)))
    axes[2].set_xlabel("time (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    title = f"{meta['title']}: Eco vs Normal vs Sport"
    if meta.get("development_only"):
        title += "\n[DEVELOPMENT ONLY - heuristic estimator]"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- full run
def run_evaluation(out_dir: Optional[Path] = None, scenarios: Optional[Sequence[str]] = None,
                   modes: Sequence[str] = MODES, seeds: Sequence[int] = (0,), noise_pct: float = 1.0,
                   estimator: Optional[DemandEstimator] = None, make_plots: bool = True,
                   settings: EvalSettings = EvalSettings(), progress=None) -> Dict[str, Any]:
    cfg = load_vehicle_config()
    hybrid_cfg = load_hybrid_config()
    fuzzy_cfg = load_fuzzy_config()
    estimator_type = hybrid_cfg.estimator_type if estimator is None else type(estimator).__name__
    dev_only = estimator_type in ("heuristic", "HeuristicDemandEstimator")
    label = "heuristic_dev" if dev_only else "neural_network"
    out = Path(out_dir) if out_dir else paths.OUTPUTS_DIR / "evaluation" / label
    for sub in ("telemetry", "runs", "plots"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    names = list(scenarios) if scenarios else list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        raise ValueError(f"unknown scenario(s) {unknown}; available: {list(SCENARIOS)}")

    rows: List[Dict[str, Any]] = []
    first_seed_results: Dict[str, Dict[str, SessionResult]] = {}
    for name in names:
        sc = SCENARIOS[name]
        for seed in seeds:
            for mode in modes:
                if progress:
                    progress(f"{name} | {mode} | seed {seed}")
                run = run_scenario(sc, mode, seed, vehicle_cfg=cfg, estimator=estimator,
                                   noise_pct=noise_pct, settings=settings)
                res, metrics, meta = run["result"], run["metrics"], run["meta"]
                rn = run_name(name, mode, seed)
                write_telemetry_csv(res, out / "telemetry" / f"{rn}.csv")
                with open(out / "runs" / f"{rn}.json", "w", encoding="utf-8") as fh:
                    json.dump({"meta": meta, "metrics": metrics,
                               "accepted_shifts": [e.as_dict() for e in res.shift_events],
                               "rejected_requests": res.rejected_events,
                               "safety_stats": res.safety_stats, "counters": res.counters},
                              fh, indent=2, default=float)
                rows.append({"scenario": name, "mode": mode, "seed": seed, "estimator": estimator_type,
                             "development_only": dev_only, **_flat(metrics)})
                if make_plots:
                    _plot_run(res, meta, out / "plots" / f"{rn}.png",
                              fuzzy_cfg.upshift_above, fuzzy_cfg.downshift_below)
                if seed == seeds[0]:
                    first_seed_results.setdefault(name, {})[mode] = res
        if make_plots and len(modes) > 1:
            meta0 = {"title": sc.title, "development_only": dev_only}
            _plot_modes(first_seed_results[name], meta0, out / "plots" / f"{name}_modes.png")

    _write_summary_csv(rows, out / "summary.csv")
    with open(out / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, default=float)
    if len(seeds) > 1:
        _write_summary_csv(_stats_rows(rows), out / "summary_stats.csv")

    metadata = {
        "label": label, "estimator": estimator_type, "development_only": dev_only,
        "warning": DEV_WARNING if dev_only else None,
        "scenarios": names, "modes": list(modes), "seeds": list(seeds), "throttle_noise_pct": noise_pct,
        "eval_settings": asdict(settings),
        "mode_shift_score_bias": dict(fuzzy_cfg.mode_shift_bias),
        "shift_thresholds": [fuzzy_cfg.downshift_below, fuzzy_cfg.upshift_above],
        "config_hashes": {p.name: _file_hash(p) for p in (paths.VEHICLE_CONFIG_PATH, paths.FUZZY_CONFIG_PATH,
                                                         paths.HYBRID_CONFIG_PATH)},
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "telemetry_columns_note": "ignition: 0 OFF, 1 STARTING, 2 RUNNING; shift_request: -1 down, 0 maintain, +1 up",
    }
    with open(out / "run_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    return {"out_dir": out, "rows": rows, "metadata": metadata}
