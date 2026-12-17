"""Real-time procedural engine sound for a generic inline four-cylinder petrol engine.

The sound is built the way a real engine makes it, so it follows RPM, throttle and load continuously
instead of cross-fading static loops:

* **Combustion events.** A crank-angle accumulator is integrated sample by sample from the (smoothed)
  RPM; every 180 deg of crank rotation one cylinder fires (4-stroke, 4 cylinders: ``rpm / 30`` Hz).
  Each event overlap-adds an *exhaust pulse grain*: a pressure pulse filtered by the fixed resonances
  of the exhaust system (pipe modes, muffler chambers, a reflection from the tail pipe).  Pitch
  therefore glides exactly with RPM while the timbre (formants) stays put, as in a real car.
* **Throttle / load.** Pulse strength and sharpness follow the throttle and engine load: a hard,
  bright, raspy bark under load; a soft, hollow burble on overrun (throttle closed, engine dragged by
  the wheels).  Per-cylinder imbalance and cycle-to-cycle jitter give the "lumpy" half-order beat.
* **Intake roar, valve train, tyre/wind noise** are band-limited noise beds modulated by the firing
  phase (intake, valves) or by vehicle speed (road).
* **Sport tuning (``sport=True``, the default).** A tuned turbo four: saturated, raspy exhaust under
  load, a phase-locked firing-order "body" tone, turbo spool whistle and whoosh that build with boost,
  a blow-off-valve hiss when the throttle snaps shut on boost, and exhaust crackles/pops on overrun.
* **Engine states.** Starter motor + compression strokes while cranking, an RPM flare when the engine
  catches, slight idle hunting, rev-limiter fuel cuts, a torque dip during gear shifts and a spin-down
  with decaying compression puffs after the ignition is switched off.

Pure NumPy and block based: :meth:`EngineSynth.render` returns the next ``n`` stereo float32
samples; all state (crank phase, filters tails, smoothed controls) carries over between blocks so
the output is continuous whatever the block size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

CYLINDERS = 4
CYLINDER_GAIN = (1.00, 0.90, 1.06, 0.95)        # slight imbalance -> half-order "lump"
CRANK_RPM = 240.0                                # starter-motor cranking speed


@dataclass(frozen=True)
class EngineInput:
    """What the synth needs to know about the vehicle (set from the simulation thread)."""

    mode: str = "off"            # "off" | "crank" | "run"
    rpm: float = 0.0
    throttle: float = 0.0        # 0..1 (effective throttle)
    load: float = 0.0            # 0..1 (torque / peak torque)
    speed_mps: float = 0.0
    shifting: bool = False
    idle_rpm: float = 800.0
    max_rpm: float = 6000.0
    volume: float = 1.0          # master volume 0..1


# ---------------------------------------------------------------------------------- DSP helpers
def _fft_filter(x: np.ndarray, sr: int, gain_fn) -> np.ndarray:
    """Zero-phase filtering of ``x`` with a magnitude response ``gain_fn(freq_hz)``."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return np.fft.irfft(spec * gain_fn(f), len(x))


def _bandpass(lo: float, hi: float, order: float = 2.0):
    def g(f):
        f = np.maximum(f, 1e-3)
        return 1.0 / np.sqrt(1.0 + (lo / f) ** (2 * order)) / np.sqrt(1.0 + (f / hi) ** (2 * order))
    return g


def _noise_loop(sr: int, seconds: float, gain_fn, seed: int) -> np.ndarray:
    """Seamless (circular) band-limited noise, unit RMS."""
    n = int(sr * seconds)
    x = _fft_filter(np.random.default_rng(seed).standard_normal(n), sr, gain_fn)  # circular -> loops
    return (x / max(1e-9, np.sqrt(np.mean(x ** 2)))).astype(np.float32)


def _exhaust_grain(sr: int, pulse_ms: float, brightness: float, seed: int) -> np.ndarray:
    """Response of the exhaust system to one combustion pressure pulse (unit peak)."""
    length = int(sr * 0.10)
    t = np.arange(length) / sr
    w = pulse_ms / 1000.0
    pulse = (t / w) * np.exp(1.0 - t / w)                       # sharp rise, exponential blow-down
    pulse -= 0.45 * (t / (3.5 * w)) * np.exp(1.0 - t / (3.5 * w))   # following rarefaction
    rng = np.random.default_rng(seed)
    # exhaust-system modes: (Hz, decay s, gain); upper modes are suppressed for soft pulses
    modes = ((62, 0.016, 1.00), (118, 0.014, 0.80), (205, 0.012, 0.62), (330, 0.010, 0.45),
             (520, 0.008, 0.34), (840, 0.006, 0.26), (1350, 0.0045, 0.17), (2200, 0.0030, 0.11),
             (3500, 0.0020, 0.07))
    ir = np.zeros(length)
    for f, decay, g in modes:
        g *= np.exp(-f / (350.0 + 2600.0 * brightness))
        ir += g * np.exp(-t / decay) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    nfft = 2 * length
    y = np.fft.irfft(np.fft.rfft(pulse, nfft) * np.fft.rfft(ir, nfft), nfft)[:length]
    y /= max(1e-9, np.max(np.abs(y)))
    y += (0.25 + 0.55 * brightness) * pulse / max(1e-9, np.max(np.abs(pulse)))  # direct "crack"
    # tail-pipe reflection (open end: inverted) and a second round trip
    d = int(sr * 0.0085)
    y[d:] -= 0.42 * y[:-d].copy()
    y[2 * d:] += 0.16 * y[:-2 * d].copy()
    # remove sub-audio rumble, fade out the end
    y = _fft_filter(y, sr, _bandpass(28.0, 9000.0, 1.5))
    fade = int(length * 0.35)
    y[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
    return (y / max(1e-9, np.max(np.abs(y)))).astype(np.float32)


def _loudness_table(grain: np.ndarray, sr: int, firing_hz: np.ndarray) -> np.ndarray:
    """RMS of an endless train of ``grain`` fired at each rate in ``firing_hz`` (Parseval).

    x(t) = sum_n g(t - n/f)  ->  power = f^2 * sum_k |G(k f)|^2  (G: continuous Fourier transform),
    blended with the aperiodic estimate f * integral |G|^2 df.
    """
    nfft = 1 << 18
    mag2 = np.abs(np.fft.rfft(grain, nfft) / sr) ** 2
    df = sr / nfft
    # pulses are never perfectly periodic (jitter, imbalance): blend in the energy-per-pulse estimate so
    # a firing rate whose harmonics fall into exhaust notches does not get an exaggerated boost
    aperiodic = 2.0 * mag2.sum() * df
    out = np.empty(len(firing_hz))
    for i, f in enumerate(firing_hz):
        k = np.arange(1, int((sr / 2) // f))
        bins = np.rint(k * f / df).astype(int)
        periodic = f * f * 2.0 * mag2[bins].sum()
        out[i] = np.sqrt(0.93 * periodic + 0.07 * aperiodic * f)
    return out


def _one_pole(current: float, target: float, dt: float, tau: float) -> float:
    return target + (current - target) * float(np.exp(-dt / max(1e-6, tau)))


# ---------------------------------------------------------------------------------- the synth
class EngineSynth:
    """Stateful block renderer; see the module docstring."""

    def __init__(self, sample_rate: int = 44100, seed: int = 0, sport: bool = True) -> None:
        self.sr = int(sample_rate)
        self.sport = bool(sport)
        sr = self.sr
        self._rng = np.random.default_rng(seed)
        self._grain_soft = _exhaust_grain(sr, pulse_ms=3.2, brightness=0.15, seed=seed + 1)
        self._grain_hard = _exhaust_grain(sr, pulse_ms=1.1, brightness=1.0, seed=seed + 1)
        self._grain_len = len(self._grain_hard)
        # per-firing-rate gain so that loudness follows a designed curve instead of exhaust booms
        self._comp_hz = np.geomspace(3.0, 260.0, 96)
        self._comp_soft = 1.0 / _loudness_table(self._grain_soft, sr, self._comp_hz)
        self._comp_hard = 1.0 / _loudness_table(self._grain_hard, sr, self._comp_hz)
        self._intake = _noise_loop(sr, 3.0, _bandpass(220.0, 2600.0, 1.5), seed + 2)
        self._mech = _noise_loop(sr, 3.0, _bandpass(2500.0, 9000.0, 2.0), seed + 3)
        self._road = _noise_loop(sr, 3.0, _bandpass(40.0, 700.0, 1.0), seed + 4)
        self._hiss = _noise_loop(sr, 3.0, _bandpass(1800.0, 7000.0, 1.5), seed + 5)
        # overrun pop: very sharp pulse through the exhaust plus a short broadband crack
        pop = _exhaust_grain(sr, pulse_ms=0.5, brightness=1.0, seed=seed + 6)
        crack_n = int(sr * 0.006)
        crack = np.random.default_rng(seed + 7).standard_normal(crack_n) * np.exp(-np.arange(crack_n) / (sr * 0.0015))
        pop[:crack_n] += 0.8 * crack.astype(np.float32)
        self._grain_pop = (pop / max(1e-9, np.max(np.abs(pop)))).astype(np.float32)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Silence immediately and forget all engine state."""
        self._rpm = 0.0
        self._phase = 0.0                    # crank angle in firing intervals (1.0 = 180 deg)
        self._events = 0
        self._throttle = 0.0
        self._load = 0.0
        self._speed = 0.0
        self._fuel = 0.0                     # 1 = combustion on, 0 = fuel cut / ignition off
        self._starter = 0.0
        self._flare = 0.0                    # extra RPM when the engine catches
        self._hunt = 0.0                     # slow idle RPM wander
        self._prev_mode = "off"
        self._tail = np.zeros(self._grain_len + 8, dtype=np.float32)
        self._noise_pos = 0
        self._starter_phase = 0.0
        self._out_gain = 0.0
        self._boost = 0.0                    # turbo boost 0..1
        self._bov = 0.0                      # blow-off valve envelope
        self._lift_timer = 99.0              # seconds since the throttle was closed
        self._whistle_phase = 0.0

    @property
    def audible_rpm(self) -> float:
        """The RPM the synth is currently sounding (smoothed, incl. start flare / spin-down)."""
        return self._rpm

    # ------------------------------------------------------------------ rendering
    def render(self, n: int, p: EngineInput) -> np.ndarray:
        """Next ``n`` samples as float32 array of shape (n, 2), roughly within -1..1."""
        sr = self.sr
        dt = n / sr
        mode = p.mode
        if mode == "run" and self._prev_mode == "crank":
            self._flare = 0.55 * p.idle_rpm                     # the engine catches and flares
        self._prev_mode = mode

        # --- smoothed controls
        throttle_prev = self._throttle
        self._throttle = _one_pole(self._throttle, p.throttle if mode == "run" else 0.0, dt, 0.05)
        self._load = _one_pole(self._load, p.load if mode == "run" else 0.0, dt, 0.08)
        self._speed = _one_pole(self._speed, p.speed_mps, dt, 0.2)
        self._fuel = _one_pole(self._fuel, 1.0 if mode == "run" else 0.0, dt, 0.03 if mode == "run" else 0.015)
        self._starter = _one_pole(self._starter, 1.0 if mode == "crank" else 0.0, dt, 0.04)
        self._flare = _one_pole(self._flare, 0.0, dt, 0.45)
        self._hunt += (self._rng.standard_normal() * 0.35 - self._hunt * 0.6) * dt * 8.0
        if mode == "run":
            target = p.rpm + self._flare + (self._hunt * 18.0 if p.rpm < p.idle_rpm * 1.15 else 0.0)
            tau = 0.035
        elif mode == "crank":
            target = CRANK_RPM * (1.0 + 0.06 * np.sin(self._phase * np.pi * 0.5))
            tau = 0.12
        else:                                                    # spin-down after switch-off
            target, tau = 0.0, 0.32
        rpm0 = self._rpm
        rpm1 = max(0.0, _one_pole(rpm0, target, dt, tau))
        if mode == "off" and rpm1 < 40.0:
            rpm1 = 0.0
        self._rpm = rpm1

        # --- crank angle (firing intervals) per sample
        rpm_s = np.linspace(rpm0, rpm1, n, endpoint=False)
        inc = rpm_s / 60.0 * (CYLINDERS / 2.0) / sr
        cum = self._phase + np.cumsum(inc)
        prev = np.concatenate(([self._phase], cum[:-1]))
        event_idx = np.nonzero(np.floor(cum) > np.floor(prev))[0]
        self._phase = float(cum[-1]) % 4096.0
        frac = cum - np.floor(cum)                              # 0..1 within each firing interval

        # --- combustion / compression events, overlap-added through the exhaust
        rpm_norm = rpm1 / max(1.0, p.max_rpm)
        drive = float(np.clip(0.55 * self._throttle + 0.45 * self._load, 0.0, 1.0))
        if p.shifting:
            drive *= 0.55
        overrun = mode == "run" and self._throttle < 0.04 and rpm1 > p.idle_rpm + 350.0
        limiter = mode == "run" and rpm1 >= p.max_rpm - 60.0 and p.throttle > 0.2
        self._lift_timer = self._lift_timer + dt if self._throttle < 0.04 else 0.0
        buf = np.zeros(n + self._grain_len + 8, dtype=np.float32)
        buf[: len(self._tail)] += self._tail
        pop_chance = 0.0
        if self.sport and overrun and rpm1 > 2300.0 and self._lift_timer < 2.5:
            pop_chance = 0.10 * min(1.0, (rpm1 - 2300.0) / 2000.0) * (1.0 - self._lift_timer / 2.5)
        for i in event_idx:
            cyl = self._events % CYLINDERS
            self._events += 1
            fuel = self._fuel
            if limiter and self._rng.random() < 0.55:
                fuel = 0.0                                       # rev-limiter fuel cut
            jitter = 0.06 + (0.12 if overrun else 0.0) + (0.06 if rpm1 < p.idle_rpm * 1.1 else 0.0)
            combust = fuel * (0.30 + 0.70 * drive) * (0.55 if overrun else 1.0)
            compress = 0.16 * min(1.0, rpm1 / 600.0)               # puff with no combustion
            amp = max(combust, compress) * CYLINDER_GAIN[cyl] * (1.0 + jitter * self._rng.standard_normal())
            hard = fuel * float(np.clip(0.15 + 0.85 * drive - (0.1 if overrun else 0.0), 0.0, 1.0))
            f_ev = max(3.0, rpm_s[i] / 30.0)
            comp = ((1.0 - hard) * np.interp(f_ev, self._comp_hz, self._comp_soft)
                    + hard * np.interp(f_ev, self._comp_hz, self._comp_hard))
            loud = 0.24 * (0.75 + 0.6 * min(1.0, rpm_s[i] / max(1.0, p.max_rpm))) * comp
            grain = (1.0 - hard) * self._grain_soft + hard * self._grain_hard
            buf[i:i + self._grain_len] += max(0.0, amp) * loud * grain
            if pop_chance and self._rng.random() < pop_chance:     # unburnt fuel igniting in the exhaust
                k = int(min(self._grain_len - 1, self._rng.integers(0, max(1, int(self.sr * 0.004)))))
                buf[i + k:i + self._grain_len] += (0.10 + 0.08 * self._rng.random()) * self._grain_pop[: self._grain_len - k]
        exhaust = buf[:n].copy()
        self._tail = buf[n:].copy()
        if self.sport:
            # aggressive exhaust: drive-dependent saturation adds rasp (odd) and growl (even harmonics)
            k = 1.0 + 5.0 * drive
            shaped = np.tanh(k * exhaust + 0.15 * drive) - np.tanh(0.15 * drive)
            exhaust = (1.0 - 0.75 * drive) * exhaust + 0.75 * drive * shaped / k * 1.6
            # phase-locked firing-order body: fundamental + half-order "lump"
            body = np.sin(2 * np.pi * cum) + 0.45 * np.sin(np.pi * cum + 0.6) + 0.25 * np.sin(4 * np.pi * cum + 1.1)
            exhaust = exhaust + self._fuel * (0.025 + 0.06 * drive) * min(1.0, rpm1 / 600.0) * body.astype(np.float32)

        # --- noise beds
        idx = (self._noise_pos + np.arange(n)) % len(self._intake)
        idx_r = (idx + len(self._intake) // 2) % len(self._intake)
        self._noise_pos = int((self._noise_pos + n) % len(self._intake))
        running = self._fuel
        pulse_env = np.exp(-frac * 5.0)
        intake_lvl = running * (0.012 + (0.16 if self.sport else 0.11) * self._throttle * (0.25 + rpm_norm)) * (0.6 + 0.4 * rpm_norm)
        valve_env = np.exp(-((cum * 2.0) % 1.0) * 14.0)
        mech_lvl = min(1.0, rpm1 / 800.0) * (0.004 + 0.018 * rpm_norm ** 1.5)
        road_lvl = 0.05 * min(1.0, (self._speed / 33.0) ** 2) + 0.012 * min(1.0, self._speed / 3.0)
        intake = intake_lvl * (0.45 + 0.55 * pulse_env)
        mech = mech_lvl * (0.35 + 0.65 * valve_env)
        left = exhaust + intake * self._intake[idx] + mech * self._mech[idx] + road_lvl * self._road[idx]
        right = exhaust + intake * self._intake[idx_r] + mech * self._mech[idx_r] + road_lvl * self._road[idx_r]

        # --- turbocharger: spool whistle + whoosh, blow-off valve when the throttle snaps shut on boost
        if self.sport:
            spool_target = (self._fuel * self._throttle * float(np.clip((rpm1 - 1800.0) / 2600.0, 0.0, 1.0))
                            * (0.4 + 0.6 * self._load))
            if p.shifting:
                spool_target *= 0.5
            self._boost = _one_pole(self._boost, spool_target, dt, 0.55 if spool_target > self._boost else 0.18)
            if throttle_prev - self._throttle > 0.08 * dt / 0.023 and self._boost > 0.25 and self._bov < 0.2:
                self._bov = min(1.0, 0.4 + self._boost)
            b0 = self._boost
            f_wh = 2600.0 + 6200.0 * b0 * (0.5 + 0.5 * rpm_norm)
            ph = self._whistle_phase + 2 * np.pi * f_wh * np.arange(1, n + 1) / sr
            self._whistle_phase = float(ph[-1] % (2 * np.pi))
            whistle = (0.022 * b0 ** 1.5) * (np.sin(ph) + 0.3 * np.sin(2 * ph))
            whoosh = 0.05 * b0 ** 1.3 * self._hiss[idx]
            bov_env = self._bov * np.exp(-np.arange(n) / (sr * 0.28))
            self._bov *= float(np.exp(-dt / 0.28))
            if self._bov < 1e-3:
                self._bov = 0.0
            bov = 0.16 * bov_env * self._hiss[idx_r] * (1.0 + 0.35 * np.sin(2 * np.pi * 22.0 * np.arange(n) / sr))
            if self._bov:
                self._boost *= float(np.exp(-dt / 0.12))
            left = left + whistle + whoosh + bov
            right = right + whistle + whoosh * 0.9 + bov * 1.1

        # --- starter motor: geared whine whose speed sags on each compression stroke
        if self._starter > 1e-3:
            load_sag = 1.0 - 0.18 * np.cos(np.pi * frac) ** 2
            f_st = 155.0 * load_sag
            ph = self._starter_phase + 2 * np.pi * np.cumsum(f_st) / sr
            self._starter_phase = float(ph[-1] % (2 * np.pi))
            whine = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph + 0.4) + 0.25 * np.sin(11 * ph))
            starter = self._starter * 0.07 * whine * (0.6 + 0.4 * load_sag)
            left += starter
            right += starter

        # --- master volume (smoothed per sample), soft clip
        g0 = self._out_gain
        self._out_gain = _one_pole(g0, float(np.clip(p.volume, 0.0, 1.0)), dt, 0.05)
        gain = np.linspace(g0, self._out_gain, n, endpoint=False).astype(np.float32)
        out = np.stack([left, right], axis=1) * gain[:, None] * 1.6
        return np.tanh(out).astype(np.float32)


def render_to_array(synth: EngineSynth, inputs, block: int = 1024) -> np.ndarray:
    """Offline helper: render a sequence of ``(EngineInput, n_blocks)`` pairs into one array."""
    parts = []
    for p, blocks in inputs:
        for _ in range(int(blocks)):
            parts.append(synth.render(block, p))
    return np.concatenate(parts) if parts else np.zeros((0, 2), np.float32)


__all__: Tuple[str, ...] = ("EngineSynth", "EngineInput", "render_to_array", "CRANK_RPM")
