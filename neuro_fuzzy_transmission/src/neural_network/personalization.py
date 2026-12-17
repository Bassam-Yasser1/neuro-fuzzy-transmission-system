"""Per-profile learning: every driver profile has its own copy of the network, fine-tuned on that
driver's sessions so that each profile's car reacts to *its* driver.

Flow (between sessions, never during driving)::

    session ends -> per-step features (60 Hz) -> labels (hindsight demand, calibrated style index)
                 -> subsample -> append to the profile's replay buffer (last N sessions)
                 -> fine-tune the profile model (start: profile model, or the base model the first
                    time) with an L2 pull towards the base weights
                 -> save data/profiles/<profile id>/model.json + replay.npz
                 -> learned style = mean style output on the replay buffer (shown in the UI and used
                    as the starting style of the next session)

The heavy work runs in a background thread (:class:`LearningWorker`) so the results screen stays
responsive; the main thread polls for finished jobs and updates the profile store itself.
"""
from __future__ import annotations

import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.neural_network.labels import driving_labels
from src.neural_network.model import NeuralNetwork
from src.neural_network.trainer import TrainConfig, to_unit_targets, train
from src.utils import paths
from src.utils.config import NNPersonalization
from src.utils.log import get_logger

log = get_logger(__name__)

MODEL_FILE = "model.json"
REPLAY_FILE = "replay.npz"


def profile_dir(profile_id: str, root: Optional[Path] = None) -> Path:
    if not profile_id or any(c in profile_id for c in "/\\.:"):
        raise ValueError(f"invalid profile id {profile_id!r}")
    return Path(root or paths.PROFILE_MODELS_DIR) / profile_id


def load_profile_model(profile_id: str, base: Optional[NeuralNetwork], root: Optional[Path] = None) -> Optional[NeuralNetwork]:
    """The profile's personalised model, or a fresh copy of the base model (None without either)."""
    path = profile_dir(profile_id, root) / MODEL_FILE
    if path.exists():
        try:
            m = NeuralNetwork.load(path)
            if base is None or m.layer_sizes == base.layer_sizes:
                return m
            log.warning("Profile model %s does not match the base architecture; starting from the base model.", path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Ignoring unreadable profile model %s (%s).", path, exc)
    if base is None:
        return None
    m = base.copy()
    m.metadata = {**base.metadata, "profile_id": profile_id, "learned_style": None, "trained_sessions": 0}
    return m


def delete_profile_data(profile_id: str, root: Optional[Path] = None) -> None:
    try:
        shutil.rmtree(profile_dir(profile_id, root), ignore_errors=True)
    except ValueError:
        pass


@dataclass
class SessionSamples:
    """One session's training samples (already subsampled)."""

    X: np.ndarray          # (n, 6) features
    demand: np.ndarray     # (n,) 0..100
    style: np.ndarray      # (n,) 0..1
    active_s: float        # seconds of active driving in the session


def prepare_session(F: np.ndarray, dt: float, calibration: Dict, fallback_style: float,
                    cfg: NNPersonalization) -> Optional[SessionSamples]:
    """Label a recorded drive; None if it has less than ``cfg.min_active_s`` of active driving."""
    F = np.asarray(F, float)
    if F.ndim != 2 or F.shape[1] != 6 or len(F) == 0:
        return None
    demand, style, active = driving_labels(F, dt, calibration, fallback_style,
                                           cfg.demand_horizon_s, cfg.style_window_s)
    active_s = float(np.sum(active)) * dt
    if active_s < cfg.min_active_s:
        return None
    keep = np.zeros(len(F), bool)
    keep[::cfg.sample_every_n_steps] = True
    keep &= active                                  # idling at a standstill teaches nothing
    return SessionSamples(F[keep], demand[keep], style[keep], active_s)


@dataclass
class LearningResult:
    profile_id: str
    trained: bool
    learned_style: Optional[float] = None
    trained_sessions: int = 0
    replay_samples: int = 0
    session_style: Optional[float] = None     # mean style label of this session
    loss_before: Optional[float] = None
    loss_after: Optional[float] = None
    message: str = ""
    finished: str = ""


def _load_replay(path: Path) -> Dict[str, np.ndarray]:
    try:
        with np.load(path) as z:
            d = {k: z[k] for k in ("X", "demand", "style", "session")}
        if d["X"].ndim == 2 and d["X"].shape[1] == 6:
            return d
    except (OSError, ValueError, KeyError):
        pass
    return {"X": np.zeros((0, 6)), "demand": np.zeros(0), "style": np.zeros(0), "session": np.zeros(0, int)}


def fine_tune_profile(profile_id: str, base: NeuralNetwork, samples: SessionSamples, cfg: NNPersonalization,
                      root: Optional[Path] = None, seed: int = 0) -> LearningResult:
    """Append ``samples`` to the profile's replay buffer, fine-tune and save.  Thread-safe per profile
    as long as one profile is not trained twice concurrently (the worker serialises jobs)."""
    pdir = profile_dir(profile_id, root)
    model = load_profile_model(profile_id, base, root)
    sessions = int(model.metadata.get("trained_sessions", 0) or 0) + 1

    replay = _load_replay(pdir / REPLAY_FILE)
    replay = {
        "X": np.concatenate([replay["X"], samples.X]),
        "demand": np.concatenate([replay["demand"], samples.demand]),
        "style": np.concatenate([replay["style"], samples.style]),
        "session": np.concatenate([replay["session"], np.full(len(samples.X), sessions)]),
    }
    keep = replay["session"] > sessions - cfg.replay_max_sessions
    if keep.sum() > cfg.replay_max_samples:                     # drop the oldest samples
        idx = np.flatnonzero(keep)[-cfg.replay_max_samples:]
        keep = np.zeros_like(keep)
        keep[idx] = True
    replay = {k: v[keep] for k, v in replay.items()}

    X = replay["X"]
    Yu = to_unit_targets(model, np.column_stack([replay["demand"], replay["style"]]))
    loss_before = float(np.mean((model.forward(model.normalize(X)) - Yu) ** 2))
    tc = TrainConfig(epochs=cfg.epochs, batch_size=cfg.batch_size, learning_rate=cfg.learning_rate,
                     momentum=cfg.momentum, patience=0, seed=seed + sessions, anchor_lambda=cfg.anchor_lambda)
    train(model, X, Yu, cfg=tc, anchor_params=base.get_params())
    out = model.forward(model.normalize(X))
    loss_after = float(np.mean((out - Yu) ** 2))
    learned_style = float(np.mean(out[:, 1]))

    model.metadata.update({
        "profile_id": profile_id, "learned_style": round(learned_style, 4), "trained_sessions": sessions,
        "replay_samples": int(len(X)), "last_trained": datetime.now().isoformat(timespec="seconds"),
        "fine_tune": {"loss_before": loss_before, "loss_after": loss_after, "epochs": cfg.epochs},
    })
    pdir.mkdir(parents=True, exist_ok=True)
    model.save(pdir / MODEL_FILE)
    tmp = pdir / ("replay.tmp.npz")
    np.savez_compressed(tmp, **replay)
    tmp.replace(pdir / REPLAY_FILE)
    return LearningResult(profile_id, True, learned_style, sessions, int(len(X)), float(np.mean(samples.style)),
                          loss_before, loss_after, "trained", model.metadata["last_trained"])


class LearningWorker:
    """Runs fine-tuning jobs one at a time in a background thread."""

    def __init__(self, base: Optional[NeuralNetwork], cfg: NNPersonalization, root: Optional[Path] = None) -> None:
        self.base = base
        self.cfg = cfg
        self.root = root
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="profile-learning")
        self._jobs: List[Future] = []
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.cfg.enabled and self.base is not None and "style_calibration" in self.base.metadata

    def busy(self, profile_id: Optional[str] = None) -> bool:
        with self._lock:
            return any(not f.done() and (profile_id is None or getattr(f, "profile_id", None) == profile_id)
                       for f in self._jobs)

    def submit(self, profile_id: str, features: np.ndarray, dt: float, fallback_style: float) -> Optional[Future]:
        """Queue a session for learning; returns None (nothing queued) if learning is unavailable."""
        if not self.available:
            return None
        cal = self.base.metadata["style_calibration"]
        F = np.array(features, dtype=float, copy=True)

        def job() -> LearningResult:
            samples = prepare_session(F, dt, cal, fallback_style, self.cfg)
            if samples is None:
                return LearningResult(profile_id, False, message="not enough active driving to learn from")
            return fine_tune_profile(profile_id, self.base, samples, self.cfg, self.root)

        fut = self._pool.submit(job)
        fut.profile_id = profile_id
        with self._lock:
            self._jobs.append(fut)
        return fut

    def poll(self) -> List[LearningResult]:
        """Finished jobs since the last poll (errors are logged and reported as untrained)."""
        done: List[LearningResult] = []
        with self._lock:
            pending = []
            for f in self._jobs:
                if not f.done():
                    pending.append(f)
                    continue
                try:
                    done.append(f.result())
                except Exception as exc:          # never let learning crash the game
                    log.warning("Profile learning failed: %s", exc)
                    done.append(LearningResult(getattr(f, "profile_id", ""), False, message=f"failed: {exc}"))
            self._jobs = pending
        return done

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
