"""Generate the synthetic driving dataset (Calm / Normal / Aggressive scripted drivers).

    python scripts/generate_dataset.py [--episodes-per-class N] [--duration S] [--processes P]

Writes ``data/generated/driving_dataset.npz`` (features, demand + style labels, episode / class /
road / mode ids) and ``driving_dataset.json`` (metadata).  Deterministic for a fixed seed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.neural_network.dataset import DRIVER_CLASSES, generate  # noqa: E402
from src.utils import paths  # noqa: E402
from src.utils.config import FEATURE_NAMES, load_nn_config  # noqa: E402


def main() -> int:
    cfg = load_nn_config().dataset
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-per-class", type=int, default=cfg.episodes_per_class)
    ap.add_argument("--duration", type=float, default=cfg.episode_duration_s)
    ap.add_argument("--seed", type=int, default=cfg.seed)
    ap.add_argument("--processes", type=int, default=None, help="worker processes (default: all cores)")
    ap.add_argument("--out", type=Path, default=paths.DATASET_PATH)
    args = ap.parse_args()

    t0 = time.perf_counter()
    total = args.episodes_per_class * len(DRIVER_CLASSES)

    def progress(done, n):
        if done % max(1, n // 20) == 0 or done == n:
            print(f"  {done}/{n} episodes  ({time.perf_counter() - t0:.0f} s)", flush=True)

    print(f"Generating {total} episodes of {args.duration:.0f} s ...", flush=True)
    data = generate(args.episodes_per_class, args.duration, cfg.record_every_n_steps, args.seed,
                    args.processes, progress)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    meta = {
        "feature_names": list(FEATURE_NAMES), "driver_classes": list(DRIVER_CLASSES),
        "episodes_per_class": args.episodes_per_class, "episode_duration_s": args.duration,
        "record_every_n_steps": cfg.record_every_n_steps, "sample_dt_s": cfg.record_every_n_steps / 60.0,
        "seed": args.seed, "rows": int(len(data["X"])),
        "rows_per_class": {c: int(np.sum(data["cls"] == i)) for i, c in enumerate(DRIVER_CLASSES)},
        "generation_time_s": round(time.perf_counter() - t0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {meta['rows']} samples to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
