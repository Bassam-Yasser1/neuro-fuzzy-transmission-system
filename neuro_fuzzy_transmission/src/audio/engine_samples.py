"""Recording-based engine sound, the technique racing games use.

Drop real engine recordings into ``assets/audio/`` and they replace the synthesiser automatically:

* ``on_<rpm>.wav|ogg``  - steady loops recorded **on load** (throttle open) at about ``<rpm>``,
* ``off_<rpm>.wav|ogg`` - steady loops recorded **off load** (throttle closed / overrun) at ``<rpm>``,
* ``engine_<rpm>.wav|ogg`` is accepted as an on-load loop; with no ``off_`` files the on-load bank is
  used for both (quieter when off load).

Three to eight loops per bank spread from idle to redline work well (e.g. 1000, 2000, ... 6000).
Playback: every loop is resampled continuously by ``rpm / recorded_rpm`` (so pitch glides exactly with
the simulated RPM), the two loops nearest the current RPM are equal-power cross-faded, and the on/off
banks are cross-faded by throttle and load.  Loop seams are cross-faded on load, so the recordings do
not need to be perfectly cut.  Cranking uses the synthesiser's starter sound; switching off lets the
recordings spin down with the RPM and fade out.
"""
from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.audio.engine_synth import EngineInput, EngineSynth, _one_pole

_FILE_RE = re.compile(r"^(on|off|engine)_(\d+)\.(wav|ogg)$", re.IGNORECASE)
LOOP_XFADE_S = 0.06


def _read_wav(path: Path, sample_rate: int) -> np.ndarray:
    """Read a PCM WAV as float32 (n, 2), resampled to ``sample_rate`` (linear)."""
    with wave.open(str(path), "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif width == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"{path.name}: unsupported sample width {width}")
    x = x.reshape(-1, ch)
    if sr != sample_rate:
        t_new = np.arange(int(len(x) * sample_rate / sr)) * (sr / sample_rate)
        x = np.stack([np.interp(t_new, np.arange(len(x)), x[:, c]) for c in range(ch)], axis=1).astype(np.float32)
    return x


def _read_with_pygame(path: Path) -> np.ndarray:
    """Decode any format the mixer supports (OGG, WAV ...), already in the mixer's rate/channels."""
    import pygame
    snd = pygame.mixer.Sound(str(path))
    a = pygame.sndarray.array(snd)
    fmt = pygame.mixer.get_init()[1]
    scale = float(1 << (abs(fmt) - 1))
    x = a.astype(np.float32) / scale
    return x.reshape(len(x), -1)


def _to_loop_data(x: np.ndarray) -> np.ndarray:
    """Mono recordings (or stereo with identical channels) -> 1-D, else (n, 2); float32."""
    if x.ndim == 1:
        return np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[1] == 1 or np.allclose(x[:, 0], x[:, 1], atol=1e-4):
        return np.ascontiguousarray(x[:, 0], dtype=np.float32)
    return np.ascontiguousarray(x[:, :2], dtype=np.float32)


def make_seamless(x: np.ndarray, sample_rate: int, xfade_s: float = LOOP_XFADE_S) -> np.ndarray:
    """Cross-fade the end of a loop into its start so it repeats without a click."""
    n = min(int(sample_rate * xfade_s), len(x) // 3)
    if n < 8:
        return x
    fade = np.sin(np.linspace(0.0, np.pi / 2, n, dtype=np.float32))
    if x.ndim == 2:
        fade = fade[:, None]
    out = x[:-n].copy()
    out[:n] = x[:n] * fade + x[-n:] * np.sqrt(1.0 - fade ** 2)
    return out


class _Loop:
    def __init__(self, rpm: float, data: np.ndarray) -> None:
        self.rpm = float(rpm)
        self.data = data
        self.pos = 0.0
        self.rms = float(np.sqrt(np.mean(data ** 2))) or 1.0

    def render(self, ratio0: float, ratio1: float, n: int) -> np.ndarray:
        steps = np.linspace(ratio0, ratio1, n, endpoint=False)
        pos = self.pos + np.concatenate(([0.0], np.cumsum(steps[:-1])))
        L = len(self.data)
        self.pos = float((pos[-1] + steps[-1]) % L)
        i0 = np.floor(pos).astype(np.int64)
        f = (pos - i0).astype(np.float32)
        if self.data.ndim == 2:
            f = f[:, None]
        i0 %= L
        i1 = (i0 + 1) % L
        return self.data[i0] * (1.0 - f) + self.data[i1] * f

    def advance(self, ratio0: float, ratio1: float, n: int) -> None:
        self.pos = float((self.pos + 0.5 * (ratio0 + ratio1) * n) % len(self.data))


def find_bank_files(directory: Path) -> Dict[str, List[Tuple[float, Path]]]:
    banks: Dict[str, List[Tuple[float, Path]]] = {"on": [], "off": []}
    if not directory or not Path(directory).is_dir():
        return banks
    for f in sorted(Path(directory).iterdir()):
        m = _FILE_RE.match(f.name)
        if m:
            kind = "off" if m.group(1).lower() == "off" else "on"
            banks[kind].append((float(m.group(2)), f))
    for k in banks:
        banks[k].sort(key=lambda t: t[0])
    return banks


class SampleEngine:
    """Same interface as :class:`EngineSynth` (``render(n, EngineInput)``, ``reset``, ``audible_rpm``)."""

    def __init__(self, directory: Path, sample_rate: int = 44100, use_pygame: bool = False) -> None:
        self.sr = int(sample_rate)
        banks = find_bank_files(directory)
        if not banks["on"]:
            raise FileNotFoundError(f"no on_<rpm>/engine_<rpm> recordings in {directory}")

        def load(entries):
            loops = []
            for rpm, path in entries:
                x = _read_with_pygame(path) if use_pygame else _read_wav(path, self.sr)
                loops.append(_Loop(rpm, make_seamless(_to_loop_data(x), self.sr)))
            return loops

        self.on = load(banks["on"])
        self.off = load(banks["off"]) if banks["off"] else None
        # level-match every loop to its bank's median so cross-fades do not pump
        for bank in (self.on, self.off or []):
            if not bank:
                continue
            ref = float(np.median([lp.rms for lp in bank]))
            for lp in bank:
                lp.data = (lp.data * (ref / lp.rms)).astype(np.float32)
        self.files = [p.name for _, p in banks["on"] + banks["off"]]
        self._starter = EngineSynth(self.sr, sport=False)       # cranking sound only
        self.reset()

    def reset(self) -> None:
        self._rpm = 0.0
        self._drive = 0.0
        self._level = 0.0
        self._out_gain = 0.0
        self._prev_mode = "off"
        self._flare = 0.0
        self._starter.reset()
        for lp in self.on + (self.off or []):
            lp.pos = 0.0

    @property
    def audible_rpm(self) -> float:
        return self._rpm

    @staticmethod
    def _weights(bank: List[_Loop], rpm: float) -> List[float]:
        w = [0.0] * len(bank)
        if rpm <= bank[0].rpm:
            w[0] = 1.0
        elif rpm >= bank[-1].rpm:
            w[-1] = 1.0
        else:
            for i in range(len(bank) - 1):
                if bank[i].rpm <= rpm <= bank[i + 1].rpm:
                    t = (rpm - bank[i].rpm) / (bank[i + 1].rpm - bank[i].rpm)
                    w[i], w[i + 1] = float(np.cos(t * np.pi / 2)), float(np.sin(t * np.pi / 2))
                    break
        return w

    def _bank(self, bank: List[_Loop], rpm0: float, rpm1: float, n: int) -> np.ndarray:
        out = np.zeros((n, 2), np.float32)
        rpm_mid = 0.5 * (rpm0 + rpm1)
        for lp, w in zip(bank, self._weights(bank, rpm_mid)):
            r0, r1 = max(rpm0, 1.0) / lp.rpm, max(rpm1, 1.0) / lp.rpm
            if w > 1e-4:
                v = lp.render(r0, r1, n)
                out += w * (v[:, None] if v.ndim == 1 else v)
            else:
                lp.advance(r0, r1, n)
        return out

    @staticmethod
    def _skip(bank: List[_Loop], rpm0: float, rpm1: float, n: int) -> np.ndarray:
        for lp in bank:                                      # keep loop phases running, render nothing
            lp.advance(max(rpm0, 1.0) / lp.rpm, max(rpm1, 1.0) / lp.rpm, n)
        return np.zeros((n, 2), np.float32)

    def render(self, n: int, p: EngineInput) -> np.ndarray:
        dt = n / self.sr
        mode = p.mode
        if mode == "run" and self._prev_mode == "crank":
            self._flare = 0.5 * p.idle_rpm
        self._prev_mode = mode
        self._flare = _one_pole(self._flare, 0.0, dt, 0.45)
        drive_t = float(np.clip(0.6 * p.throttle + 0.4 * p.load, 0.0, 1.0)) if mode == "run" else 0.0
        if p.shifting:
            drive_t *= 0.5
        self._drive = _one_pole(self._drive, drive_t, dt, 0.06)
        if mode == "run":
            target, tau = p.rpm + self._flare, 0.035
        elif mode == "crank":
            target, tau = p.idle_rpm * 0.3, 0.15
        else:
            target, tau = 0.0, 0.32
        rpm0 = self._rpm
        rpm1 = max(0.0, _one_pole(rpm0, target, dt, tau))
        if mode == "off" and rpm1 < 40.0:
            rpm1 = 0.0
        self._rpm = rpm1
        level_t = 1.0 if mode == "run" else 0.0
        l0 = self._level
        self._level = _one_pole(l0, level_t, dt, 0.08 if mode == "run" else 0.25)

        out = np.zeros((n, 2), np.float32)
        if max(l0, self._level) > 1e-4 and max(rpm0, rpm1) > 1.0:
            d = self._drive
            # equal-power on/off cross-fade; on-load is louder and grows with RPM
            g_on = np.sin(d * np.pi / 2) * (0.9 + 0.3 * min(1.0, rpm1 / max(1.0, p.max_rpm)))
            g_off = np.cos(d * np.pi / 2) * 0.75
            if self.off:
                on = self._bank(self.on, rpm0, rpm1, n) if g_on > 1e-3 else self._skip(self.on, rpm0, rpm1, n)
                off = self._bank(self.off, rpm0, rpm1, n) if g_off > 1e-3 else self._skip(self.off, rpm0, rpm1, n)
            else:
                on = self._bank(self.on, rpm0, rpm1, n)
                off = on * 0.45
            lvl = np.linspace(l0, self._level, n, endpoint=False, dtype=np.float32)[:, None]
            out = (g_on * on + g_off * off) * lvl * 0.5
        if mode == "crank" or self._starter.audible_rpm > 1.0:
            starter_in = EngineInput(mode="crank" if mode == "crank" else "off", idle_rpm=p.idle_rpm,
                                     max_rpm=p.max_rpm, volume=1.0)
            out += self._starter.render(n, starter_in)
        g0 = self._out_gain
        self._out_gain = _one_pole(g0, float(np.clip(p.volume, 0.0, 1.0)), dt, 0.05)
        gain = np.linspace(g0, self._out_gain, n, endpoint=False, dtype=np.float32)[:, None]
        return np.tanh(out * gain * 1.4).astype(np.float32)


__all__ = ["SampleEngine", "find_bank_files", "make_seamless"]
