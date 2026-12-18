"""Engine audio manager: streams the real-time engine sound to the
Pygame mixer, with global volume/mute and pause.  Never blocks the application: if the mixer cannot
be opened the manager is simply inactive.

Streaming: a daemon thread renders short blocks (~70 ms) and keeps exactly one block queued on a
dedicated mixer channel (SDL_mixer starts a queued chunk gaplessly when the current one ends).  The
simulation only publishes the latest :class:`EngineInput`; pitch, timbre and loudness are computed
continuously by the synth, so the sound follows RPM, throttle, load, gear shifts and the ignition
state without steps.

Sound source: real engine recordings in ``assets/audio/`` (``on_<rpm>`` / ``off_<rpm>`` loops, see
:mod:`src.audio.engine_samples`) when present, otherwise the simulated V8 (:mod:`src.audio.engine_v8`,
needs the exhaust responses in ``assets/audio/exhaust/``), otherwise the procedural four-cylinder.
The tyre sound of hard braking (:mod:`src.audio.brake_synth`) is mixed on top of any of them.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pygame

from src.audio.brake_synth import BrakeSynth
from src.audio.engine_samples import SampleEngine, find_bank_files
from src.audio.engine_synth import EngineInput, EngineSynth
from src.audio.engine_v8 import has_exhaust_responses
from src.audio.render_process import V8Process
from src.utils import paths
from src.simulation.engine import IgnitionState
from src.simulation.vehicle import VehicleState
from src.utils.config import UserSettings
from src.utils.log import get_logger

log = get_logger(__name__)

BLOCK_FRAMES = 3072
# The game loop spends most of each frame in Python/pygame code holding the GIL.  With CPython's
# default 5 ms switch interval the audio thread only got the CPU in short slices and fell behind
# (blocks arrived late -> choppy or no sound).  A 1 ms interval lets it keep up; restored on shutdown.
AUDIO_SWITCH_INTERVAL_S = 0.001
_MODE = {IgnitionState.OFF: "off", IgnitionState.STARTING: "crank", IgnitionState.RUNNING: "run"}


class AudioManager:
    def __init__(self, settings: UserSettings, assets_dir: Optional[Path] = None, enabled: bool = True,
                 idle_rpm: float = 800.0, max_rpm: float = 6000.0) -> None:
        self.settings = settings
        self.assets_dir = Path(assets_dir) if assets_dir else paths.ASSETS_DIR / "audio"
        self.available = False
        self.synthesized = True
        self.recordings: List[str] = []
        self.missing_assets: List[str] = []
        self.idle_rpm = float(idle_rpm)
        self.max_rpm = float(max_rpm)
        self.synth = None                              # V8Process, SampleEngine or EngineSynth
        self.brakes: Optional[BrakeSynth] = None
        self._input = EngineInput(volume=self.master_volume)
        self._brake_pct = 0.0
        self._paused = False
        self._reset_requested = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._channel: Optional[pygame.mixer.Channel] = None
        self.underruns = 0                             # times the stream ran dry and was restarted
        self._prev_switch_interval: Optional[float] = None
        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            freq, size, channels = pygame.mixer.get_init()
            if abs(size) != 16:
                raise RuntimeError(f"unsupported mixer sample size {size}")
            self._channels_out = channels
            self.synth = self._make_source(freq)
            self.brakes = BrakeSynth(freq)
            pygame.mixer.set_num_channels(max(8, pygame.mixer.get_num_channels()))
            self._channel = pygame.mixer.Channel(0)
            self._thread = threading.Thread(target=self._feed, name="engine-audio", daemon=True)
            self.available = True
            self._prev_switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(min(self._prev_switch_interval, AUDIO_SWITCH_INTERVAL_S))
            self._thread.start()
        except Exception as exc:  # pygame.error etc.: keep the app running without sound
            log.warning("Audio disabled: %s", exc)
            self.available = False

    def _make_source(self, freq: int):
        if any(find_bank_files(self.assets_dir).values()):
            try:
                eng = SampleEngine(self.assets_dir, sample_rate=freq, use_pygame=True)
                self.synthesized = False
                self.recordings = eng.files
                log.info("Engine sound: %d recordings from %s", len(eng.files), self.assets_dir)
                return eng
            except Exception as exc:  # unreadable/broken files: fall back to the synthesiser
                log.warning("Engine recordings unusable (%s); using the synthesiser", exc)
        if has_exhaust_responses(self.assets_dir / "exhaust"):
            try:
                return V8Process(self.assets_dir / "exhaust", sample_rate=freq)
            except Exception as exc:
                log.warning("Exhaust responses unusable (%s); using the simple synthesiser", exc)
        self.missing_assets.append("on_<rpm>/off_<rpm> engine recordings (synthesiser in use)")
        return EngineSynth(sample_rate=freq, sport=True)

    # ------------------------------------------------------------------ streaming thread
    def _make_sound(self) -> pygame.mixer.Sound:
        synth = self.synth
        if self._reset_requested:
            self._reset_requested = False
            synth.reset()
            self.brakes.reset()
        p = self._input
        block = synth.render(BLOCK_FRAMES, p)
        block = block + self.brakes.render(BLOCK_FRAMES, self._brake_pct, p.speed_mps, p.volume)
        if self._channels_out == 1:
            block = block.mean(axis=1, keepdims=True)
        elif self._channels_out > 2:
            block = np.concatenate([block, np.repeat(block.mean(axis=1, keepdims=True),
                                                     self._channels_out - 2, axis=1)], axis=1)
        pcm = (np.clip(block, -1.0, 1.0) * 32000.0).astype(np.int16)
        return pygame.mixer.Sound(buffer=pcm.tobytes())

    def _feed(self) -> None:
        ch = self._channel
        try:
            ch.play(self._make_sound())
            ahead = self._make_sound()        # the next block is always rendered before it is needed,
            idle_polls = 0                    # so queueing it costs no time when the slot frees up
            while not self._stop.is_set():
                if self._paused:
                    idle_polls = 0
                    time.sleep(0.01)
                    continue
                busy = ch.get_busy()
                if busy and ch.get_queue() is None:
                    ch.queue(ahead)
                    ahead = self._make_sound()
                    idle_polls = 0
                elif not busy:
                    # Not playing.  For an instant this is normal while SDL swaps in the queued block,
                    # but if the queue slot was filled just as the channel ran dry, pygame never starts
                    # the queued block and the channel stays silent forever: restart it ourselves.
                    idle_polls += 1
                    if idle_polls >= 3:
                        self.underruns += 1
                        ch.play(ahead)
                        ahead = self._make_sound()
                        idle_polls = 0
                    else:
                        time.sleep(0.002)
                else:
                    idle_polls = 0
                    time.sleep(0.004)
        except Exception as exc:  # mixer closed underneath us, etc.
            if not self._stop.is_set():
                log.warning("Engine audio stream stopped: %s", exc)

    # ------------------------------------------------------------------ settings
    @property
    def master_volume(self) -> float:
        return 0.0 if self.settings.audio_muted else float(self.settings.audio_volume)

    def apply_settings(self) -> None:
        """Called after the user changes volume/mute (applied smoothly by the stream)."""
        self._input = EngineInput(**{**self._input.__dict__, "volume": self.master_volume})

    # ------------------------------------------------------------------ playback control
    def stop_engine(self) -> None:
        """Silence the engine immediately (scene change / session reset), no spin-down."""
        if not self.available:
            return
        self._input = EngineInput(volume=self.master_volume, idle_rpm=self.idle_rpm, max_rpm=self.max_rpm)
        self._brake_pct = 0.0
        self._reset_requested = True

    def pause(self) -> None:
        if self.available and not self._paused:
            self._paused = True
            pygame.mixer.pause()

    def resume(self) -> None:
        if self.available and self._paused:
            pygame.mixer.unpause()
            self._paused = False

    def update(self, state: VehicleState) -> None:
        """Publish the latest vehicle state to the synth (cheap; called every frame)."""
        if not self.available:
            return
        self._brake_pct = float(state.brake_pct)
        self._input = EngineInput(
            mode=_MODE.get(state.ignition, "off"),
            rpm=float(state.engine_rpm),
            throttle=float(np.clip(state.throttle_effective_pct / 100.0, 0.0, 1.0)),
            load=float(np.clip(state.engine_load_pct / 100.0, 0.0, 1.0)),
            speed_mps=float(state.speed_mps),
            shifting=bool(state.shifting),
            idle_rpm=self.idle_rpm,
            max_rpm=self.max_rpm,
            volume=self.master_volume,
        )

    def shutdown(self) -> None:
        if self.available:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            if hasattr(self.synth, "close"):
                self.synth.close()
            if self._prev_switch_interval is not None:
                sys.setswitchinterval(self._prev_switch_interval)
                self._prev_switch_interval = None
            try:
                if self._channel is not None:
                    self._channel.stop()
                pygame.mixer.quit()
            except pygame.error:
                pass
            self.available = False
