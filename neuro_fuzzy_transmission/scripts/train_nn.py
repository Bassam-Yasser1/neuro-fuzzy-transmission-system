"""Train the shared base network (custom NumPy MLP) on the synthetic dataset.

    python scripts/train_nn.py [--epochs N]

Reads ``data/generated/driving_dataset.npz`` (scripts/generate_dataset.py), splits it by episode
(70/15/15, stratified by driver class), standardises the inputs with training-split statistics,
trains the two outputs (demand, style) with mini-batch gradient descent and early stopping, fits
the style-index calibration used for per-profile learning, and saves the model to the path in
``config/hybrid.json`` (``estimator.model_path``).  Loss history and a loss plot go to
``outputs/neural_network/``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.hybrid.estimators import resolve_model_path  # noqa: E402
from src.neural_network.dataset import DRIVER_CLASSES, split_episodes  # noqa: E402
from src.neural_network.labels import fit_style_calibration, style_index_raw  # noqa: E402
from src.neural_network.model import NeuralNetwork  # noqa: E402
from src.neural_network.trainer import TrainConfig, regression_metrics, to_unit_targets, train  # noqa: E402
from src.utils import paths  # noqa: E402
from src.utils.config import load_hybrid_config, load_nn_config  # noqa: E402

# train the base nn

def load_dataset(path: Path):
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return data, meta


def style_calibration(data, mask, dt: float) -> dict:
    raws = {}
    for c, name in enumerate(DRIVER_CLASSES):
        parts = []
        for e in np.unique(data["episode"][mask & (data["cls"] == c)]):
            m = data["episode"] == e
            raw, valid = style_index_raw(data["X"][m], dt)
            parts.append(raw[valid])
        raws[name] = np.concatenate(parts)
    return fit_style_calibration(raws)


def main() -> int:
    cfg = load_nn_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, default=paths.DATASET_PATH)
    ap.add_argument("--epochs", type=int, default=cfg.training.epochs)
    ap.add_argument("--out", type=Path, default=resolve_model_path(load_hybrid_config()))
    args = ap.parse_args()
    if not args.dataset.exists():
        print(f"Dataset not found: {args.dataset}\nRun scripts/generate_dataset.py first.")
        return 1

    data, ds_meta = load_dataset(args.dataset)
    dt = float(ds_meta.get("sample_dt_s", cfg.dataset.record_every_n_steps / 60.0))
    tr, va, te = split_episodes(data["episode"], data["cls"], cfg.dataset.split, cfg.dataset.seed)
    X, Y = data["X"], np.column_stack([data["demand"], data["style"]])
    print(f"samples: train {tr.sum()}  val {va.sum()}  test {te.sum()}  "
          f"(episodes {len(np.unique(data['episode'][tr]))}/{len(np.unique(data['episode'][va]))}/"
          f"{len(np.unique(data['episode'][te]))})")

    a, t = cfg.architecture, cfg.training
    model = NeuralNetwork(a.layer_sizes, a.hidden_activation, a.output_activation, seed=t.seed)
    model.fit_normalization(X[tr])
    tc = TrainConfig(epochs=args.epochs, batch_size=t.batch_size, learning_rate=t.learning_rate,
                     momentum=t.momentum, patience=t.patience, seed=t.seed, output_weights=t.output_weights)
    t0 = time.perf_counter()
    hist = train(model, X[tr], to_unit_targets(model, Y[tr]), X[va], to_unit_targets(model, Y[va]), tc, log_every=5,
                 log=lambda msg: print(msg, flush=True))
    train_time = time.perf_counter() - t0
    print(f"best epoch {hist.best_epoch}, early stop: {hist.stopped_early}, {train_time:.0f} s")

    pred = model.predict(X[va])
    val_metrics = {"demand": regression_metrics(pred[:, 0], Y[va, 0]), "style": regression_metrics(pred[:, 1], Y[va, 1])}
    calibration = style_calibration(data, tr, dt)
    print("validation demand:", {k: round(v, 3) for k, v in val_metrics["demand"].items()})
    print("validation style: ", {k: round(v, 3) for k, v in val_metrics["style"].items()})
    print("style calibration (raw index medians calm/normal/aggressive):", [round(x, 4) for x in calibration["raw"]])

    model.metadata = {
        "kind": "base", "trained_on": "synthetic Calm/Normal/Aggressive scripted-driver episodes",
        "style_calibration": calibration, "sample_dt_s": dt,
        "training": {**tc.__dict__, "output_weights": list(tc.output_weights), "best_epoch": hist.best_epoch,
                     "stopped_early": hist.stopped_early, "epochs_run": len(hist.train_loss),
                     "train_time_s": round(train_time, 1)},
        "split": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "seed": cfg.dataset.seed},
        "validation_metrics": val_metrics,
    }
    model.save(args.out)
    print(f"Saved model to {args.out}")

    out_dir = paths.NN_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "training_history.json").write_text(json.dumps(hist.as_dict(), indent=1) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(hist.train_loss, label="train")
        ax.plot(hist.val_loss, label="validation")
        ax.axvline(hist.best_epoch, color="grey", ls=":", label=f"best epoch {hist.best_epoch}")
        ax.set_xlabel("epoch"), ax.set_ylabel("MSE (unit targets, demand + style)"), ax.set_yscale("log")
        ax.set_title("Base network training"), ax.legend(), fig.tight_layout()
        fig.savefig(out_dir / "loss_curve.png", dpi=120)
        plt.close(fig)
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
