"""Real-time V8 engine sound: simulated combustion pulses played through real exhaust responses.

Short recorded loops hum, because every repetition is identical.  Here nothing loops:

* **Source.** Each of the eight cylinders releases one exhaust-flow pulse per 720 deg of crank rotation
  (firing rate ``rpm / 15`` Hz).  The two banks fire in the uneven cross-plane order, which gives the V8
  growl; every single combustion differs slightly in strength and timing, and the flow is turbulent.
* **Exhaust.** The pulses are convolved with impulse responses of exhaust systems
  (``assets/audio/exhaust/``, see its LICENSE): an open one on throttle, a muffled one off throttle.
* **Car.** Intake roar, blow-off valve and turbo whistle, gear whine, tyre/wind noise, overrun crackle,
  ignition cut + bang + driveline thump on gear shifts, rev limiter, starter, flare and spin-down.

Same interface as :class:`~src.audio.engine_synth.EngineSynth`; all state carries over between blocks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.audio.engine_synth import EngineInput, EngineSynth, _bandpass, _fft_filter, _noise_loop, _one_pole

CYLINDERS = 8
BANK = (0, 1, 0, 0, 1, 0, 1, 1)                                    # cross-plane firing order, by bank
CYLINDER_GAIN = (1.00, 0.91, 1.07, 0.95, 1.04, 0.93, 1.02, 0.97)
HEADER_DELAY_S = (0.0, 0.0011, 0.0005, 0.0016, 0.0002, 0.0013, 0.0008, 0.0004)
KERNEL_S = 0.11
EXHAUST_FILES = ("open.wav", "muffled.wav")


def has_exhaust_responses(directory: Path) -> bool:
    return all((Path(directory) / name).is_file() for name in EXHAUST_FILES)


def _unit_energy(x: np.ndarray) -> np.ndarray:
    return x / max(1e-9, float(np.sqrt(np.sum(x ** 2))))


def _exhaust_kernel(path: Path, sr: int, body: float) -> np.ndarray:
    from src.audio.engine_samples import _read_wav
    x = _read_wav(path, sr)[:, 0].astype(np.float64)[: int(sr * KERNEL_S)]
    fade = len(x) // 4
    x[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))

    def eq(f):                              # tail pipe radiates the flow's rate of change; keep some body
        radiate = np.sqrt(body + (f / 420.0) ** 2) / np.sqrt(1.0 + (f / 1500.0) ** 2)
        radiate = radiate * (1.0 + 2.5 * body / (1.0 + (f / 130.0) ** 4))      # low end of the muffler box
        return radiate * _bandpass(38.0, 9500.0, 2.0)(f)
    return _unit_energy(_fft_filter(x, sr, eq))


def _intake_kernel(sr: int) -> np.ndarray:
    """Air box and runner resonances (Hz, decay s, gain)."""
    t = np.arange(int(sr * 0.08)) / sr
    modes = ((95, 0.016, 0.8), (190, 0.013, 1.0), (340, 0.010, 0.9), (610, 0.007, 0.6), (980, 0.005, 0.4),
             (1700, 0.003, 0.22))
    x = sum(g * np.exp(-t / d) * np.sin(2 * np.pi * f * t) for f, d, g in modes)
    return _unit_energy(_fft_filter(x, sr, _bandpass(70.0, 6000.0, 2.0)))      # also removes the mean flow


# flow shapes as lookup tables (cheap enough for the audio thread)
_TABLE = 1 << 15
_Z_MAX = 14.0
_z = np.linspace(0.0, _Z_MAX, _TABLE)
_u = np.arange(_TABLE) / _TABLE
BLOW_TABLE = np.minimum(1.0, 2.2 * _z) * np.exp(-0.8 * np.maximum(0.0, _z - 0.45))                                             # blow-down
PUSH_TABLE = np.where(_u < 0.27, np.sin(np.pi * _u / 0.27) ** 2, 0.0)          # piston pushes the rest out
SUCTION_TABLE = np.where(_u < 0.30, np.sin(np.pi * _u / 0.30) ** 2 * (1.0 - _u / 0.30), 0.0)

_CYL_INDEX = np.arange(CYLINDERS, dtype=np.int32)[:, None]
_CYL_OFFSET = 2.0 - np.arange(CYLINDERS)[:, None] / CYLINDERS
_CYL_DELAY = np.array(HEADER_DELAY_S)[:, None]
_CYL_GAIN = np.array(CYLINDER_GAIN, np.float32)[:, None]
_BANK_MIX = np.array([[b == k for b in BANK] for k in (0, 1)], np.float32)
_STEREO = np.array([[1.0, 0.62], [0.62, 1.0]], np.float32)


class _Convolver:
    """Streaming convolution (overlap-save) of several inputs at once, for arbitrary block sizes.

    Everything is done in single batched NumPy calls: the audio thread competes with the game loop for
    the interpreter lock, so many small calls would make it fall behind.
    """

    def __init__(self, kernels: List[np.ndarray]) -> None:
        self.hist_len = max(len(k) for k in kernels) - 1
        self.kernels = np.zeros((len(kernels), self.hist_len + 1), np.float32)
        for row, k in zip(self.kernels, kernels):
            row[: len(k)] = k
        self._spectra: Dict[int, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self.hist = np.zeros((len(self.kernels), self.hist_len), np.float32)

    def process(self, x: np.ndarray) -> np.ndarray:
        """``x``: (inputs, n).  Inputs (0,1) -> bank A, (2,3) -> bank B, 4 -> intake; returns (3, n)."""
        n = x.shape[1]
        nfft = 1 << int(np.ceil(np.log2(self.hist_len + n)))
        if nfft not in self._spectra:
            self._spectra[nfft] = np.fft.rfft(self.kernels, nfft, axis=1)
        seg = np.concatenate((self.hist, x), axis=1)
        self.hist = seg[:, -self.hist_len:]
        spec = np.fft.rfft(seg, nfft, axis=1) * self._spectra[nfft]
        out = np.fft.irfft(np.add.reduceat(spec, (0, 2, 4), axis=0), nfft, axis=1)
        return out[:, self.hist_len:self.hist_len + n]


class V8Engine:
    """Stateful block renderer; see the module docstring."""

    def __init__(self, exhaust_dir: Path, sample_rate: int = 44100, seed: int = 0) -> None:
        self.sr = sr = int(sample_rate)
        self._seed = seed
        opened, muffled = (_exhaust_kernel(Path(exhaust_dir) / name, sr, body)
                           for name, body in zip(EXHAUST_FILES, (0.10, 0.80)))
        self._pipes = _Convolver([opened, muffled, opened, muffled, _intake_kernel(sr)])
        rng = np.random.default_rng(seed + 10)
        self._rand = rng.standard_normal((2, 8192)).clip(-2.5, 2.5).astype(np.float32)          # per-combustion variation
        self._turb = _noise_loop(sr, 3.1, _bandpass(150.0, 1800.0, 1.0), seed + 1)
        self._air = _noise_loop(sr, 3.7, _bandpass(250.0, 3200.0, 1.5), seed + 2)
        self._road = _noise_loop(sr, 4.3, _bandpass(40.0, 650.0, 1.0), seed + 3)
        self._hiss = _noise_loop(sr, 2.9, _bandpass(1500.0, 7000.0, 1.5), seed + 4)
        self._starter = EngineSynth(sr, sport=False)                        # cranking sound only
        self.reset()

    def reset(self) -> None:
        """Silence immediately and forget all engine state."""
        self._rng = np.random.default_rng(self._seed)
        self._rpm = self._throttle = self._drive = self._speed = self._fuel = 0.0
        self._flare = self._hunt = self._boost = self._bov = self._out_gain = 0.0
        self._level = 1.0                        # loudness curve at the end of the last block
        self._cycle = 0.0                        # engine cycles (1.0 = 720 deg)
        self._clock = 0                          # samples rendered, for the noise beds
        self._whistle_ph = self._gear_ph = 0.0
        self._lift_timer = 99.0
        self._prev_mode = "off"
        self._prev_shift = False
        self._pending = np.zeros((3, 1 << 14), np.float32)         # scheduled one-shots: bank A, bank B, dry thump
        self._pipes.reset()
        self._starter.reset()

    @property
    def audible_rpm(self) -> float:
        return self._rpm

    # ------------------------------------------------------------------ one-shots
    def _schedule(self, row: int, start: int, x: np.ndarray) -> None:
        need = start + len(x)
        if need > self._pending.shape[1]:
            self._pending = np.pad(self._pending, ((0, 0), (0, need - self._pending.shape[1])))
        self._pending[row, start:need] += x

    def _bang(self, start: int, strength: float) -> None:
        """Unburnt fuel igniting in the exhaust: a steep pressure wave with a noisy tail."""
        t = np.arange(int(self.sr * 0.03)) / self.sr
        tau = self._rng.uniform(0.0008, 0.0022)
        x = (t / tau) * np.exp(1.0 - t / tau)
        x += 0.5 * self._rng.standard_normal(len(t)) * np.exp(-t / 0.005) * (1.0 - np.exp(-t / 0.0004))
        bank = int(self._rng.integers(2))
        self._schedule(bank, start, strength * x)
        self._schedule(1 - bank, start, 0.5 * strength * x)

    def _thump(self, strength: float) -> None:
        """Driveline taking up the load of the next gear."""
        t = np.arange(int(self.sr * 0.16)) / self.sr
        x = np.sin(2 * np.pi * (48.0 * t + 0.9 * (1.0 - np.exp(-t / 0.02)))) * np.exp(-t / 0.035)
        self._schedule(2, 0, strength * x * np.minimum(1.0, t / 0.003))

    def _noise(self, loop: np.ndarray, n: int, offset: float = 0.0) -> np.ndarray:
        start = (self._clock + int(offset * len(loop))) % len(loop)
        part = loop[start:start + n]
        return part if len(part) == n else np.resize(np.concatenate((part, loop)), n)

    # ------------------------------------------------------------------ rendering
    def render(self, n: int, p: EngineInput) -> np.ndarray:
        """Next ``n`` samples as float32 array of shape (n, 2), within -1..1."""
        sr, dt, mode, rng = self.sr, n / self.sr, p.mode, self._rng

        steps = np.arange(n)

        def ramp(a, b):
            return (a + (b - a) / n * steps).astype(np.float32)

        # --- smoothed controls
        if mode == "run" and self._prev_mode == "crank":
            self._flare = 0.7 * p.idle_rpm
        self._prev_mode = mode
        running = mode == "run"
        self._flare = _one_pole(self._flare, 0.0, dt, 0.40)
        self._hunt += (rng.standard_normal() * 0.35 - self._hunt * 0.6) * min(1.0, dt * 8.0)
        if running:
            target, tau = p.rpm + self._flare + (25.0 * self._hunt if p.rpm < 1.15 * p.idle_rpm else 0.0), 0.030
        elif mode == "crank":
            target, tau = 0.3 * p.idle_rpm, 0.15
        else:
            target, tau = 0.0, 0.30
        rpm0 = self._rpm
        rpm1 = max(0.0, _one_pole(rpm0, target, dt, tau))
        if mode == "off" and rpm1 < 40.0:
            rpm1 = 0.0
        self._rpm = rpm1
        norm = rpm1 / max(1.0, p.max_rpm)

        shift_start = running and p.shifting and not self._prev_shift
        shift_end = running and self._prev_shift and not p.shifting
        self._prev_shift = bool(p.shifting)
        thr0, drive0, fuel0 = self._throttle, self._drive, self._fuel
        self._throttle = _one_pole(thr0, p.throttle if running else 0.0, dt, 0.045)
        drive_t = float(np.clip(0.6 * p.throttle + 0.4 * p.load, 0.0, 1.0)) if running else 0.0
        if p.shifting:
            drive_t *= 0.12                                        # ignition cut while the gear changes
        self._drive = _one_pole(drive0, drive_t, dt, 0.022 if p.shifting else 0.05)
        self._speed = _one_pole(self._speed, p.speed_mps, dt, 0.2)
        self._fuel = _one_pole(fuel0, 1.0 if running else 0.0, dt, 0.03)
        overrun = running and p.throttle < 0.05 and rpm1 > p.idle_rpm + 500.0
        self._lift_timer = 0.0 if p.throttle >= 0.05 or not running else self._lift_timer + dt

        drive, fuel = ramp(drive0, self._drive), ramp(fuel0, self._fuel)
        rpm = ramp(rpm0, rpm1)
        if running and rpm1 >= p.max_rpm - 60.0 and p.throttle > 0.2:   # rev limiter: 14 Hz spark cut
            gate = np.sin(2 * np.pi * 14.0 * (self._clock + np.arange(n)) / sr)
            fuel = fuel * (0.6 + 0.4 * np.tanh(6.0 * gate))

        # --- one-shots: shift bang, driveline thump, overrun crackle
        if shift_start and drive0 > 0.35:
            for k in range(int(rng.integers(1, 4))):
                self._bang(int(sr * (0.03 + 0.05 * k + 0.02 * rng.random())), (0.7 + 0.8 * rng.random()) * drive0)
        if shift_end:
            self._thump(0.10 + 0.22 * drive_t)
        if overrun and rpm1 > 2200.0 and self._lift_timer < 1.8:
            rate = 16.0 * min(1.0, (rpm1 - 2200.0) / 1800.0) * (1.0 - self._lift_timer / 1.8)
            for _ in range(int(rng.poisson(rate * dt))):
                self._bang(int(rng.integers(n)), 0.25 + 0.9 * rng.random() ** 2)
        if self._pending.shape[1] < n:
            self._schedule(0, 0, np.zeros(n))
        shots = self._pending[:, :n].copy()
        self._pending[:, :-n] = self._pending[:, n:]
        self._pending[:, -n:] = 0.0

        # --- exhaust and intake flow of every cylinder
        cps = rpm / 120.0                                          # engine cycles per second
        cyc = self._cycle + np.cumsum(cps) / sr
        self._cycle = float(cyc[-1]) % 8192.0
        width = 0.005 + 0.00028 * cps                              # blow-down time constant, in cycles
        rough = (0.07 + 0.16 * np.exp(-((rpm1 - p.idle_rpm) / 500.0) ** 2) * (1.0 - self._drive)
                 + (0.14 if overrun else 0.0))
        throttle = ramp(thr0, self._throttle)
        sources = np.zeros((5, n), np.float32)
        banks = shots[:2].copy()
        if max(rpm0, rpm1) > 1.0:
            pos = cyc[None, :] + (_CYL_OFFSET - _CYL_DELAY * cps[None, :])
            idx = pos.astype(np.int32)
            ev = (idx * CYLINDERS + _CYL_INDEX) & (self._rand.shape[1] - 1)
            u = (pos - idx).astype(np.float32)
            u_ign = np.maximum(0.0, u - 0.0035 - 0.0007 * np.take(self._rand[1], ev))       # ignition scatter
            strength = _CYL_GAIN * (1.0 + rough * np.take(self._rand[0], ev))
            blow = np.take(BLOW_TABLE, (u_ign * ((_TABLE - 1) / (_Z_MAX * width))).astype(np.int32), mode="clip")
            stroke = (u * _TABLE).astype(np.int32)
            blow_gain = 0.06 + fuel * (0.36 + 0.68 * drive)
            flow = strength * (blow_gain * blow + 0.10 * np.take(PUSH_TABLE, stroke, mode="clip"))
            suction = (strength * np.take(SUCTION_TABLE, stroke, mode="clip")).sum(axis=0)
            turb = np.stack((self._noise(self._turb, n), self._noise(self._turb, n, 0.5)))
            banks += (_BANK_MIX @ flow) * (1.0 + (0.05 + 0.05 * drive) * turb)               # rides on the flow
            sources[4] = suction * throttle * fuel * (1.0 + 0.5 * self._noise(self._air, n, 0.3))
        open_mix = np.clip(0.28 + 0.9 * drive, 0.0, 1.0)
        sources[0:4:2] = banks * open_mix
        sources[1:4:2] = banks * (1.0 - open_mix)
        wet = self._pipes.process(sources)

        # designed loudness curve, then exhaust/cabin overload: rasp under load
        level0, d = self._level, self._drive
        self._level = (1.10 - 0.10 * d) * (0.55 / (norm + 0.12)) ** (0.8 - 0.4 * d)
        stereo = (EXHAUST_GAIN * ramp(level0, self._level) * (_STEREO @ wet[:2])
                  + INTAKE_GAIN * (0.5 + 0.7 * rpm / max(1.0, p.max_rpm)) * wet[2])
        stereo = np.tanh((1.0 + 1.8 * drive) * stereo) * (1.0 - 0.42 * drive) + shots[2]
        left, right = stereo

        # --- turbo whistle, blow-off valve, gear whine, road and wind
        spool = self._fuel * self._throttle * float(np.clip((rpm1 - 1800.0) / 2500.0, 0.0, 1.0))
        if (shift_start or (thr0 - p.throttle > 0.25 and running)) and self._boost > 0.35 and self._bov < 0.15:
            self._bov = self._boost
        boost0 = self._boost
        self._boost = _one_pole(boost0, 0.0 if self._bov > 0.15 else spool, dt, 0.5 if spool > boost0 else 0.12)
        t = np.arange(1, n + 1)
        boost = ramp(boost0, self._boost)
        ph = self._whistle_ph + 2 * np.pi * np.cumsum(2400.0 + 4600.0 * boost) / sr
        self._whistle_ph = float(ph[-1] % (2 * np.pi))
        valve = self._bov * np.exp(-t / (0.16 * sr))
        self._bov = float(valve[-1]) if valve[-1] > 1e-3 else 0.0
        flutter = 1.0 + 0.45 * np.sin(2 * np.pi * 27.0 * (self._clock + t) / sr)
        gear_ph = self._gear_ph + 2 * np.pi * 59.0 * self._speed * t / sr
        self._gear_ph = float(gear_ph[-1] % (2 * np.pi))
        whine = (0.003 + 0.009 * self._drive) * min(1.0, self._speed / 12.0) * (np.sin(gear_ph)
                                                                             + 0.4 * np.sin(2 * gear_ph))
        road = 0.010 * min(1.0, self._speed / 4.0) + 0.050 * min(1.0, (self._speed / 45.0) ** 2)
        centre = 0.006 * boost ** 1.5 * np.sin(ph) + whine
        left = left + centre + road * self._noise(self._road, n) + (
            0.020 * boost + 0.15 * valve * flutter) * self._noise(self._hiss, n)
        right = right + centre + road * self._noise(self._road, n, 0.5) + (
            0.020 * boost + 0.15 * valve * flutter) * self._noise(self._hiss, n, 0.5)
        self._clock += n

        out = np.stack([left, right], axis=1)
        if mode == "crank" or self._starter.audible_rpm > 1.0:
            out += self._starter.render(n, EngineInput(mode="crank" if mode == "crank" else "off",
                                                       idle_rpm=p.idle_rpm, max_rpm=p.max_rpm))
        if not running:                                            # let the spin-down end in true silence
            out *= ramp(min(1.0, rpm0 / 150.0), min(1.0, rpm1 / 150.0))[:, None]
        g0 = self._out_gain
        self._out_gain = _one_pole(g0, float(np.clip(p.volume, 0.0, 1.0)), dt, 0.05)
        return np.tanh(out * ramp(g0, self._out_gain)[:, None]).astype(np.float32)


EXHAUST_GAIN = 0.34
INTAKE_GAIN = 0.09

__all__: Tuple[str, ...] = ("V8Engine", "has_exhaust_responses")
