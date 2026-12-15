"""Engine audio: RPM-dependent loops with throttle/load-dependent intensity, a start sound,
global volume/mute and pause.  Never blocks the application: if the mixer cannot be opened the
manager is simply inactive.

Assets (optional, ``assets/audio/``): ``engine_<rpm>.wav|ogg`` loops recorded at a known RPM and
``start.wav|ogg``.  Several loops at different RPMs give the best result (they are cross-faded by
RPM).  **No recordings are bundled** - without them a generic four-cylinder sound is synthesised
with NumPy (firing-frequency harmonics + exhaust pulses + filtered noise), one seamless loop per RPM
band.  Pitch follows RPM by cross-fading neighbouring bands; intensity follows throttle and load.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pygame

from src.simulation.engine import IgnitionState
from src.simulation.vehicle import VehicleState
from src.utils import paths
from src.utils.config import UserSettings
from src.utils.log import get_logger

log = get_logger(__name__)

SYNTH_BANDS_RPM: Tuple[float, ...] = (800, 1100, 1500, 2000, 2600, 3300, 4100, 5000, 6000, 7000)
_ASSET_RE = re.compile(r"^engine_(\d+)\.(wav|ogg)$", re.IGNORECASE)


def synthesize_engine_loop(rpm: float, sample_rate: int = 44100, channels: int = 2, seconds: float = 1.0,
                           seed: int = 0) -> np.ndarray:
    """Seamless int16 loop of a generic 4-cylinder engine at ``rpm`` (shape (n, channels) or (n,))."""
    firing_hz = rpm / 60.0 * 2.0                          # 4 cylinders, 4-stroke: 2 firings per revolution
    cycles = max(2, int(round(firing_hz * seconds)))
    cycles += cycles % 2                                   # even -> the half-order component also loops
    n = int(round(cycles / firing_hz * sample_rate))
    k = np.arange(n)
    phase = 2.0 * np.pi * cycles * k / n                   # exactly `cycles` periods -> seamless loop
    wave = np.zeros(n)
    for h, amp in ((0.5, 0.35), (1, 1.0), (2, 0.55), (3, 0.35), (4, 0.22), (5, 0.14), (6, 0.09)):
        wave += amp * np.sin(h * phase + 0.7 * h)
    wave += 0.9 * np.cos(phase) ** 8                        # sharp exhaust pulses
    rng = np.random.default_rng(seed + int(rpm))
    noise = rng.standard_normal(n)
    kernel = np.ones(24) / 24.0                            # crude low-pass
    noise = np.convolve(noise, kernel, mode="same")
    fade = int(min(n // 4, sample_rate * 0.01))
    window = np.ones(n)
    window[:fade] = np.linspace(0.0, 1.0, fade)
    window[-fade:] = np.linspace(1.0, 0.0, fade)
    wave += 0.35 * noise * window
    wave /= max(1e-9, np.max(np.abs(wave)))
    pcm = (wave * 0.8 * 32767.0).astype(np.int16)
    if channels == 1:
        return pcm
    return np.repeat(pcm[:, None], channels, axis=1)


class AudioManager:
    def __init__(self, settings: UserSettings, assets_dir: Optional[Path] = None, enabled: bool = True) -> None:
        self.settings = settings
        self.assets_dir = Path(assets_dir) if assets_dir else paths.ASSETS_DIR / "audio"
        self.available = False
        self.synthesized = True
        self.missing_assets: List[str] = []
        self._loops: List[Tuple[float, pygame.mixer.Sound]] = []
        self._channels: List[pygame.mixer.Channel] = []
        self._start_sound: Optional[pygame.mixer.Sound] = None
        self._prev_ignition: Optional[IgnitionState] = None
        self._engine_playing = False
        self._paused = False
        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self._load()
            self.available = True
        except Exception as exc:  # pygame.error or a broken asset: keep the app running without sound
            log.warning("Audio disabled: %s", exc)
            self.available = False

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        freq, fmt, channels = pygame.mixer.get_init()
        loops: List[Tuple[float, pygame.mixer.Sound]] = []
        if self.assets_dir.is_dir():
            for f in sorted(self.assets_dir.iterdir()):
                m = _ASSET_RE.match(f.name)
                if m:
                    loops.append((float(m.group(1)), pygame.mixer.Sound(str(f))))
            for name in ("start.wav", "start.ogg"):
                p = self.assets_dir / name
                if p.is_file():
                    self._start_sound = pygame.mixer.Sound(str(p))
                    break
        if loops:
            self.synthesized = False
            loops.sort(key=lambda x: x[0])
        else:
            self.missing_assets.append("engine_<rpm>.wav loops (synthesised fallback in use)")
            for rpm in SYNTH_BANDS_RPM:
                arr = synthesize_engine_loop(rpm, sample_rate=freq, channels=channels)
                loops.append((rpm, pygame.sndarray.make_sound(arr)))
        if self._start_sound is None:
            self.missing_assets.append("start.wav (synthesised starter in use)")
            self._start_sound = pygame.sndarray.make_sound(self._synth_starter(freq, channels))
        self._loops = loops
        pygame.mixer.set_num_channels(len(loops) + 4)
        self._channels = [pygame.mixer.Channel(i) for i in range(len(loops))]
        self._start_channel = pygame.mixer.Channel(len(loops))

    @staticmethod
    def _synth_starter(sample_rate: int, channels: int) -> np.ndarray:
        """Cranking sound: a slow, rising burst of pulses (about 0.9 s)."""
        n = int(sample_rate * 0.9)
        t = np.arange(n) / sample_rate
        f = 8.0 + 26.0 * t / t[-1]                        # cranking frequency rises
        phase = 2 * np.pi * np.cumsum(f) / sample_rate
        wave = np.cos(phase) ** 6 * np.sin(2 * np.pi * 110 * t) + 0.3 * np.sin(2 * np.pi * 55 * t)
        rng = np.random.default_rng(1)
        wave += 0.25 * np.convolve(rng.standard_normal(n), np.ones(16) / 16, mode="same")
        env = np.minimum(1.0, t / 0.05) * np.minimum(1.0, (t[-1] - t) / 0.15)
        wave = wave * env
        wave /= max(1e-9, np.max(np.abs(wave)))
        pcm = (wave * 0.7 * 32767).astype(np.int16)
        return pcm if channels == 1 else np.repeat(pcm[:, None], channels, axis=1)

    # ------------------------------------------------------------------ settings
    @property
    def master_volume(self) -> float:
        return 0.0 if self.settings.audio_muted else float(self.settings.audio_volume)

    def apply_settings(self) -> None:
        """Called after the user changes volume/mute (the next ``update`` picks it up as well)."""
        if self.available and not self._engine_playing:
            for ch in self._channels:
                ch.set_volume(0.0)

    # ------------------------------------------------------------------ playback
    def _start_loops(self) -> None:
        for (rpm, snd), ch in zip(self._loops, self._channels):
            ch.play(snd, loops=-1)
            ch.set_volume(0.0)
        self._engine_playing = True

    def stop_engine(self) -> None:
        if not self.available:
            return
        for ch in self._channels:
            ch.stop()
        self._engine_playing = False

    def pause(self) -> None:
        if self.available and not self._paused:
            pygame.mixer.pause()
            self._paused = True

    def resume(self) -> None:
        if self.available and self._paused:
            pygame.mixer.unpause()
            self._paused = False

    def band_weights(self, rpm: float) -> List[float]:
        """Linear cross-fade weights of the loops for ``rpm`` (sum to 1)."""
        rpms = [r for r, _ in self._loops]
        w = [0.0] * len(rpms)
        if not rpms:
            return w
        if rpm <= rpms[0]:
            w[0] = 1.0
        elif rpm >= rpms[-1]:
            w[-1] = 1.0
        else:
            for i in range(len(rpms) - 1):
                if rpms[i] <= rpm <= rpms[i + 1]:
                    t = (rpm - rpms[i]) / (rpms[i + 1] - rpms[i])
                    w[i], w[i + 1] = 1.0 - t, t
                    break
        return w

    def update(self, state: VehicleState) -> None:
        if not self.available:
            return
        ign = state.ignition
        if ign is IgnitionState.STARTING and self._prev_ignition is not IgnitionState.STARTING:
            self._start_channel.play(self._start_sound)
            self._start_channel.set_volume(self.master_volume)
        self._prev_ignition = ign
        if ign is IgnitionState.RUNNING:
            if not self._engine_playing:
                self._start_loops()
            throttle = state.throttle_effective_pct / 100.0
            load = state.engine_load_pct / 100.0
            intensity = 0.30 + 0.45 * throttle + 0.25 * load
            vol = self.master_volume * intensity
            for w, ch in zip(self.band_weights(state.engine_rpm), self._channels):
                ch.set_volume(vol * w)
        elif self._engine_playing:
            self.stop_engine()

    def shutdown(self) -> None:
        if self.available:
            self.stop_engine()
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass
            self.available = False
