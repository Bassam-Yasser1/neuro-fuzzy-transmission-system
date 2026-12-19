"""Evaluate the trained base network on the held-out test episodes, and demonstrate per-profile learning.

    python scripts/evaluate_nn.py [--no-plots] [--demo-sessions N]

1. Test-split metrics (MAE / MSE / RMSE / R^2) for the demand output, compared with the placeholder
   heuristic, and for the style output (incl. per-episode driver-class accuracy).
2. Personalisation demo: two fresh profiles are fine-tuned exactly as in the game (hindsight demand +
   calibrated style labels, replay buffer, L2 pull to the base model) - one on Calm test episodes,
   one on Aggressive test episodes - and then drive the same scripted evaluation scenarios.  The
   report shows how the two profiles' cars shift differently for identical pedal inputs (Adaptive mode).

Writes ``outputs/neural_network/evaluation.json`` and plots.
"""
import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from scripts.train_nn import load_dataset  # noqa: E402
from src.evaluation.runner import run_scenario  # noqa: E402
from src.evaluation.scenarios import SCENARIOS  # noqa: E402
from src.hybrid.estimators import HeuristicDemandEstimator, NeuralDemandEstimator, resolve_model_path  # noqa: E402
from src.neural_network.dataset import DRIVER_CLASSES, STYLE_VALUE, split_episodes  # noqa: E402
from src.neural_network.model import NeuralNetwork  # noqa: E402
from src.neural_network.personalization import fine_tune_profile, load_profile_model, prepare_session  # noqa: E402
from src.neural_network.trainer import regression_metrics  # noqa: E402
from src.utils import paths  # noqa: E402
from src.utils.config import load_hybrid_config, load_nn_config  # noqa: E402

DEMO_SCENARIOS = ("gentle_acceleration", "aggressive_acceleration", "steady_cruise", "uphill_climb")

# evaluate the base nn, and evaluate the personalization 

# loads the trained model from demand_nn.json
# loads the dataset from driving_dataset.npz
def test_metrics(model, data, te):
#   loads the data
    X = data["X"][te]

#   start predicting
    pred = model.predict(X)

#   prediction
    heur = HeuristicDemandEstimator(load_hybrid_config().heuristic_rate_gain)
    hpred = np.array([heur.predict(x) for x in X])

    out = {"samples": int(te.sum()),
           "demand": regression_metrics(pred[:, 0], data["demand"][te]),
           "demand_heuristic_baseline": regression_metrics(hpred, data["demand"][te]),
           "demand_throttle_copy_baseline": regression_metrics(X[:, 0], data["demand"][te]),
           "style": regression_metrics(pred[:, 1], data["style"][te])}
    # episode splitting
    # Per-episode style: mean output over the episode, nearest class value.
    classes = np.array([STYLE_VALUE[c] for c in DRIVER_CLASSES])
    eps = np.unique(data["episode"][te])
    correct, per_class = 0, {c: [] for c in DRIVER_CLASSES}

    for e in eps:
        m = data["episode"] == e
        mean_style = float(np.mean(model.predict(data["X"][m])[:, 1]))  # mean of the style score over the session 
        cls = DRIVER_CLASSES[int(data["cls"][m][0])]
        per_class[cls].append(mean_style)
        correct += DRIVER_CLASSES[int(np.argmin(np.abs(classes - mean_style)))] == cls
    # evaluating the estimation
    out["style_episode_accuracy"] = correct / len(eps)  # compare the predicted style score to the actual score of the user 
    out["style_episode_mean_by_class"] = {c: float(np.mean(v)) for c, v in per_class.items()}
    return out, pred

#   evaluates whether the personalization affects the behavior of the car

def personalization_demo(base, data, te, dt, n_sessions, log=print):
    pcfg = dataclasses.replace(load_nn_config().personalization, sample_every_n_steps=1)
    cal = base.metadata["style_calibration"]
    report = {"sessions_per_profile": n_sessions, "profiles": {}, "scenarios": {}}
    estimators = {"base model": NeuralDemandEstimator(base)}
    with tempfile.TemporaryDirectory() as root:
        for cls in ("calm", "aggressive"):
            pid = f"demo{cls}"
            eps = np.unique(data["episode"][te & (data["cls"] == DRIVER_CLASSES.index(cls))])[:n_sessions]
            styles = []
            for e in eps:
                prof = load_profile_model(pid, base, Path(root))
                fallback = prof.metadata.get("learned_style") or 0.5
                s = prepare_session(data["X"][data["episode"] == e], dt, cal, fallback, pcfg)
                if s is None:
                    continue
                r = fine_tune_profile(pid, base, s, pcfg, Path(root))
                styles.append(r.learned_style)
            model = load_profile_model(pid, base, Path(root))
            estimators[f"{cls} driver's profile"] = NeuralDemandEstimator(model)
            report["profiles"][cls] = {"learned_style_after_each_session": styles}
            log(f"  {cls:10s} profile learned style per session: {[round(x, 3) for x in styles]}")
    for name in DEMO_SCENARIOS:
        sc = SCENARIOS[name]
        row = {}
        for label, est in estimators.items():
            run = run_scenario(sc, "auto", 0, estimator=est)        # Adaptive, as in the game
            ups = [e.engine_rpm for e in run["result"].shift_events if e.direction > 0 and e.reason == "accepted"]
            m = run["metrics"]
            row[label] = {"avg_rpm": m.get("avg_rpm"), "upshifts": m.get("upshifts"), "downshifts": m.get("downshifts"),
                          "mean_upshift_rpm": float(np.mean(ups)) if ups else None,
                          "fuel_l_per_100km": m.get("l_per_100km")}
        report["scenarios"][name] = row
        log(f"  {name}:")
        for label, r in row.items():
            up = f"{r['mean_upshift_rpm']:.0f}" if r["mean_upshift_rpm"] else "-"
            log(f"     {label:26s} avg rpm {r['avg_rpm']:6.0f}   upshift rpm {up:>5s}   "
                f"shifts {r['upshifts']} up / {r['downshifts']} down")
    return report


def plots(out_dir, model, data, te, pred, hist_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero(te), size=min(4000, int(te.sum())), replace=False)
    pos = np.searchsorted(np.flatnonzero(te), idx)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(data["demand"][idx], pred[pos, 0], s=3, alpha=0.3)
    axes[0].plot([0, 100], [0, 100], "k--", lw=1)
    axes[0].set_xlabel("true demand (%)"), axes[0].set_ylabel("predicted demand (%)"), axes[0].set_title("Demand (test)")
    for c, name in enumerate(DRIVER_CLASSES):
        m = data["cls"][idx] == c
        axes[1].hist(pred[pos[m], 1], bins=40, alpha=0.5, label=name, range=(0, 1))
    axes[1].set_xlabel("predicted style (0 calm .. 1 aggressive)"), axes[1].set_title("Style output by driver class (test)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "test_predictions.png", dpi=120)
    plt.close(fig)
    # Example time series from one test episode per class.
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, (c, name) in zip(axes, enumerate(DRIVER_CLASSES)):
        e = np.unique(data["episode"][te & (data["cls"] == c)])[0]
        m = data["episode"] == e
        t = np.arange(m.sum()) * 0.1
        p = model.predict(data["X"][m])
        ax.plot(t, data["X"][m][:, 0], color="grey", lw=1, label="throttle")
        ax.plot(t, data["demand"][m], color="k", lw=1.5, label="true demand")
        ax.plot(t, p[:, 0], color="tab:blue", lw=1.2, label="NN demand")
        ax2 = ax.twinx()
        ax2.plot(t, p[:, 1], color="tab:red", lw=1, alpha=0.7)
        ax2.set_ylim(0, 1), ax2.set_ylabel("NN style", color="tab:red")
        ax.set_ylabel("%"), ax.set_title(f"{name} test episode")
        ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_dir / "test_episodes.png", dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=paths.DATASET_PATH)
    ap.add_argument("--model", type=Path, default=resolve_model_path(load_hybrid_config()))
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--demo-sessions", type=int, default=5)
    args = ap.parse_args()
    if not args.model.exists() or not args.dataset.exists():
        print("Model or dataset missing: run scripts/generate_dataset.py and scripts/train_nn.py first.")
        return 1
    model = NeuralNetwork.load(args.model)
    data, ds_meta = load_dataset(args.dataset)
    cfg = load_nn_config()
    dt = float(ds_meta.get("sample_dt_s", cfg.dataset.record_every_n_steps / 60.0))
    _, _, te = split_episodes(data["episode"], data["cls"], cfg.dataset.split, cfg.dataset.seed)

    print("Test-split metrics")
    metrics, pred = test_metrics(model, data, te)
    for k in ("demand", "demand_heuristic_baseline", "demand_throttle_copy_baseline", "style"):
        print(f"  {k:32s}", {m: round(v, 3) for m, v in metrics[k].items()})
    print(f"  style episode accuracy: {metrics['style_episode_accuracy']:.3f}   mean style by class:",
          {c: round(v, 3) for c, v in metrics["style_episode_mean_by_class"].items()})

    print(f"\nPer-profile learning demo ({args.demo_sessions} sessions per profile)")
    demo = personalization_demo(model, data, te, dt, args.demo_sessions)

    out_dir = paths.NN_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"model": str(args.model), "test": metrics, "personalization_demo": demo,
              "training": model.metadata.get("training")}
    (out_dir / "evaluation.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    if not args.no_plots:
        plots(out_dir, model, data, te, pred, out_dir / "training_history.json")
    print(f"\nWrote {out_dir / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
