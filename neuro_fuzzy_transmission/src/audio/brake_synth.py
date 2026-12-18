"""Tyre sound of hard braking, mixed on top of whichever engine sound is in use.

Normal braking is silent, as in a real car.  Only a hard press at speed brings the tyres close to
their grip limit, which is heard as

* **scrub** - broadband rubber-on-asphalt noise, the main part of the sound;
* **squeal** - a quieter, unsteady tone per front tyre (stick-slip of the tread blocks).  Its pitch
  wanders and is roughened by noise, so it never sounds like a whistle or a beep;
* **ABS** - the grip is released and caught again about 11 times per second, slightly irregularly.

A sudden stab of the pedal adds a short "bite" that settles into a lower sustained level; squeezing
the pedal gradually does not.  Everything fades out as the car slows to walking pace.

Block based like the engine synths: all state carries over between blocks.
"""
from __future__ import annotations

import numpy as np

from src.audio.engine_synth import _bandpass, _fft_filter, _noise_loop, _one_pole

BRAKE_ONSET_PCT = 55.0      # below this pedal position the tyres are silent
BRAKE_FULL_PCT = 95.0       # full tyre sound
FADE_LOW_KMH = 6.0          # silent below this speed ...
FADE_HIGH_KMH = 35.0        # ... full level above this one
LEVEL = 0.11                # overall loudness relative to full scale (deliberately restrained)
ABS_HZ = 11.0


def _smoothstep(x: float, low: float, high: float) -> float:
    t = min(1.0, max(0.0, (x - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def tyre_slip(brake_pct: float, speed_mps: float) -> float:
    """How hard the tyres are working under braking, 0 (silent) .. 1."""
    return (_smoothstep(brake_pct, BRAKE_ONSET_PCT, BRAKE_FULL_PCT)
            * _smoothstep(speed_mps * 3.6, FADE_LOW_KMH, FADE_HIGH_KMH))


class BrakeSynth:
    def __init__(self, sample_rate: int = 44100, seed: int = 40) -> None:
        self.sr = sr = int(sample_rate)
        self._scrub = _noise_loop(sr, 2.9, _bandpass(300.0, 2000.0, 1.8), seed)
        self._wander = _noise_loop(sr, 4.1, _bandpass(0.5, 5.0, 2.0), seed + 1)      # slow pitch / level drift
        rough = np.random.default_rng(seed + 2).standard_normal(int(sr * 3.3))
        rough = _fft_filter(rough, sr, _bandpass(25.0, 160.0, 2.0))
        self._rough = (rough / np.sqrt(np.mean(rough ** 2))).astype(np.float32)      # fast pitch jitter
        self.reset()

    def reset(self) -> None:
        self._slip = 0.0
        self._bite = 0.0
        self._volume = 0.0
        self._speed = 0.0
        self._pos = 0
        self._phase = [0.0, 0.0]
        self._abs_phase = 0.0

    def _loop(self, table: np.ndarray, n: int, offset_s: float = 0.0) -> np.ndarray:
        return table[(np.arange(n) + self._pos + int(offset_s * self.sr)) % len(table)]

    def render(self, n: int, brake_pct: float, speed_mps: float, volume: float = 1.0) -> np.ndarray:
        """The next ``n`` stereo float32 samples (zeros unless braking hard at speed)."""
        dt = n / self.sr
        target = tyre_slip(brake_pct, speed_mps)
        s0, b0, v0, g0 = self._slip, self._bite, self._speed, self._volume
        self._speed = float(speed_mps)
        if s0 < 1e-3 and target < 1e-3:
            self._slip = self._bite = 0.0
            self._volume = float(volume)
            return np.zeros((n, 2), np.float32)

        t = np.arange(1, n + 1) / self.sr
        # tyre slip builds up quickly and releases a little slower
        tau = 0.045 if target > s0 else 0.09
        slip = target + (s0 - target) * np.exp(-t / tau)
        self._slip = float(slip[-1])
        # the faster the slip rises, the stronger the initial bite
        self._bite = max(b0 * float(np.exp(-dt / 0.30)), max(0.0, target - s0 - 0.15))
        bite = np.linspace(b0, self._bite, n)
        self._volume = _one_pole(g0, float(np.clip(volume, 0.0, 1.0)), dt, 0.05)
        speed = np.linspace(v0, speed_mps, n)

        # ABS: irregular partial release of the grip, not a full on/off gate
        abs_f = ABS_HZ * (1.0 + 0.18 * self._loop(self._wander, n, 1.3))
        abs_ph = self._abs_phase + 2 * np.pi * np.cumsum(abs_f) / self.sr
        self._abs_phase = float(abs_ph[-1] % (2 * np.pi))
        grip = 1.0 - 0.38 * slip * (0.5 - 0.5 * np.cos(abs_ph))

        channels = []
        for i, (base, offset) in enumerate(((810.0, 0.0), (905.0, 2.0))):       # two front tyres
            drift = self._loop(self._wander, n, offset)
            f = (base + 5.0 * speed) * (1.0 + 0.035 * drift + 0.045 * self._loop(self._rough, n, offset))
            ph = self._phase[i] + 2 * np.pi * np.cumsum(f) / self.sr
            self._phase[i] = float(ph[-1] % (2 * np.pi))
            tone = np.sin(ph) + 0.35 * np.sin(2 * ph + 0.6) + 0.14 * np.sin(3 * ph + 1.1)
            # the squeal needs more slip than the scrub and comes and goes
            squeal = 0.50 * slip ** 2 * np.clip(0.75 + 0.35 * drift, 0.15, 1.3) * tone
            channels.append(squeal + 0.80 * self._loop(self._scrub, n, offset))
        self._pos += n

        env = LEVEL * slip * (0.75 + 0.55 * bite) * grip * np.linspace(g0, self._volume, n)
        a, b = channels
        out = np.stack([0.8 * a + 0.45 * b, 0.45 * a + 0.8 * b], axis=1) * env[:, None]
        return out.astype(np.float32)
