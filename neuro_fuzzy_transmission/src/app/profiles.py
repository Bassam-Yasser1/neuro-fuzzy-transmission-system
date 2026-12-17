"""Driver profiles: several named users of the application, each with its own last pre-drive setup
and lifetime driving statistics.

Profiles live in ``data/profiles.json`` (user data, not configuration).  Like the app settings the
store is *forgiving*: a missing or corrupt file starts with no profiles, and invalid entries are
skipped with a warning.  Writes are atomic (temp file + rename).  This module does not import pygame.
"""
from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.app.session import SessionSetup
from src.utils import paths
from src.utils.config import AUTO_MODE, ROADS, SESSION_MODES
from src.utils.log import get_logger

log = get_logger(__name__)

MAX_NAME_LENGTH = 20
MAX_PROFILES = 8


class ProfileError(ValueError):
    """A profile operation was rejected (bad name, duplicate, limit reached, unknown id)."""


def clean_name(name: Any) -> str:
    """Collapse whitespace; raise :class:`ProfileError` if the name is unusable."""
    if not isinstance(name, str):
        raise ProfileError("Name must be text")
    name = " ".join(name.split())
    if not name:
        raise ProfileError("Enter a name")
    if len(name) > MAX_NAME_LENGTH:
        raise ProfileError(f"Name must be at most {MAX_NAME_LENGTH} characters")
    if not name.isprintable():
        raise ProfileError("Name contains unsupported characters")
    return name


@dataclass
class ProfileStats:
    sessions: int = 0
    distance_km: float = 0.0
    fuel_l: float = 0.0
    drive_time_s: float = 0.0


@dataclass
class ProfileLearning:
    """Summary of the profile's personal neural network (the model itself lives in
    ``data/profiles/<id>/model.json``)."""

    style: Optional[float] = None      # learned driving style 0 calm .. 1 aggressive (None: not trained yet)
    sessions: int = 0                  # sessions the network has been fine-tuned on
    samples: int = 0                   # samples in the replay buffer
    last_trained: str = ""


@dataclass
class Profile:
    id: str
    name: str
    created: str
    road: str = "city"
    mode: str = AUTO_MODE
    duration_min: int = 5
    stats: ProfileStats = field(default_factory=ProfileStats)
    learning: ProfileLearning = field(default_factory=ProfileLearning)

    def setup(self, seed: int = 0) -> SessionSetup:
        return SessionSetup(self.road, self.mode, self.duration_min, seed=seed)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Profile":
        stats = {k: v for k, v in dict(d.get("stats") or {}).items() if k in ProfileStats.__dataclass_fields__}
        learning = {k: v for k, v in dict(d.get("learning") or {}).items()
                    if k in ProfileLearning.__dataclass_fields__}
        p = cls(id=str(d["id"]), name=clean_name(d["name"]), created=str(d.get("created", "")),
                road=d.get("road", "city"), mode=d.get("mode", AUTO_MODE),
                duration_min=d.get("duration_min", 5), stats=ProfileStats(**stats),
                learning=ProfileLearning(**learning))
        st = p.learning.style
        if st is not None and not (isinstance(st, (int, float)) and not isinstance(st, bool) and 0 <= st <= 1):
            p.learning.style = None
        if p.road not in ROADS:
            p.road = "city"
        if p.mode not in SESSION_MODES:
            p.mode = AUTO_MODE
        if not isinstance(p.duration_min, int) or isinstance(p.duration_min, bool):
            p.duration_min = 5
        return p


class ProfileStore:
    """All profiles plus which one is active; every mutating call persists immediately."""

    def __init__(self, path: Optional[os.PathLike] = None) -> None:
        self.path = Path(path) if path else paths.PROFILES_PATH
        self.profiles: List[Profile] = []
        self.active_id: Optional[str] = None

    # ------------------------------------------------------------------ persistence
    @classmethod
    def load(cls, path: Optional[os.PathLike] = None) -> "ProfileStore":
        store = cls(path)
        try:
            raw = json.loads(store.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return store
        except (OSError, ValueError) as exc:
            log.warning("Could not read %s (%s); starting with no profiles.", store.path, exc)
            return store
        if not isinstance(raw, dict):
            log.warning("Ignoring malformed %s; starting with no profiles.", store.path)
            return store
        seen = set()
        for entry in raw.get("profiles") or []:
            try:
                p = Profile.from_dict(entry)
            except (ProfileError, KeyError, TypeError, AttributeError) as exc:
                log.warning("Skipping invalid profile entry %r (%s).", entry, exc)
                continue
            if p.id in seen or p.name.casefold() in {q.name.casefold() for q in store.profiles}:
                continue
            seen.add(p.id)
            store.profiles.append(p)
        store.profiles = store.profiles[:MAX_PROFILES]
        active = raw.get("active")
        store.active_id = active if store.get(active) else None
        return store

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"active": self.active_id, "profiles": [asdict(p) for p in self.profiles]}
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    # ------------------------------------------------------------------ queries
    def get(self, profile_id: Optional[str]) -> Optional[Profile]:
        return next((p for p in self.profiles if p.id == profile_id), None)

    @property
    def active(self) -> Optional[Profile]:
        return self.get(self.active_id)

    def _check_unique(self, name: str, ignore_id: Optional[str] = None) -> None:
        if any(p.name.casefold() == name.casefold() and p.id != ignore_id for p in self.profiles):
            raise ProfileError(f"A profile named {name!r} already exists")

    def _require(self, profile_id: str) -> Profile:
        p = self.get(profile_id)
        if p is None:
            raise ProfileError("Unknown profile")
        return p

    # ------------------------------------------------------------------ mutations
    def create(self, name: str, defaults: Optional[SessionSetup] = None) -> Profile:
        """Create a profile, make it active and save."""
        name = clean_name(name)
        if len(self.profiles) >= MAX_PROFILES:
            raise ProfileError(f"At most {MAX_PROFILES} profiles; delete one first")
        self._check_unique(name)
        d = defaults or SessionSetup()
        p = Profile(id=uuid.uuid4().hex[:12], name=name, created=datetime.now().isoformat(timespec="seconds"),
                    road=d.road, mode=d.mode, duration_min=d.duration_min)
        self.profiles.append(p)
        self.active_id = p.id
        self.save()
        return p

    def rename(self, profile_id: str, name: str) -> Profile:
        p = self._require(profile_id)
        name = clean_name(name)
        self._check_unique(name, ignore_id=p.id)
        p.name = name
        self.save()
        return p

    def delete(self, profile_id: str) -> None:
        p = self._require(profile_id)
        self.profiles.remove(p)
        if self.active_id == profile_id:
            self.active_id = self.profiles[0].id if self.profiles else None
        self.save()

    def select(self, profile_id: str) -> Profile:
        p = self._require(profile_id)
        self.active_id = p.id
        self.save()
        return p

    def remember_setup(self, setup: SessionSetup) -> None:
        """Store the active profile's latest pre-drive choices (no-op without an active profile)."""
        p = self.active
        if p is None:
            return
        p.road, p.mode, p.duration_min = setup.road, setup.mode, setup.duration_min
        self.save()

    def record_learning(self, profile_id: str, style: Optional[float], sessions: int, samples: int,
                        last_trained: str) -> bool:
        """Store the outcome of a fine-tuning run; False if the profile no longer exists."""
        p = self.get(profile_id)
        if p is None:
            return False
        p.learning = ProfileLearning(None if style is None else round(float(style), 4), int(sessions),
                                     int(samples), str(last_trained))
        self.save()
        return True

    def record_session(self, metrics: Optional[Dict[str, Any]]) -> None:
        """Add a finished session's results to the active profile's lifetime statistics."""
        p = self.active
        if p is None or not metrics:
            return
        s = p.stats
        s.sessions += 1
        s.distance_km = round(s.distance_km + float(metrics.get("distance_km", 0.0) or 0.0), 4)
        s.fuel_l = round(s.fuel_l + float(metrics.get("fuel_used_l", 0.0) or 0.0), 4)
        s.drive_time_s = round(s.drive_time_s + float(metrics.get("elapsed_s", 0.0) or 0.0), 2)
        self.save()
