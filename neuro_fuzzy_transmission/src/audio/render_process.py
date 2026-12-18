"""Runs :class:`~src.audio.engine_v8.V8Engine` in its own process.

The game loop holds Python's interpreter lock for most of every frame.  Rendering in a thread means
waiting for that lock dozens of times per block, which made the sound drop out; a separate process
renders on another CPU core and the audio thread only exchanges one message per block.

Protocol: pickled requests on stdin (``("render", n, EngineInput)`` or ``("reset",)``), raw float32
stereo blocks on stdout.  The child exits when its stdin closes, so it cannot outlive the game.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from src.audio.engine_synth import EngineInput
from src.audio.engine_v8 import V8Engine
from src.utils import paths
from src.utils.log import get_logger

log = get_logger(__name__)


class V8Process:
    """Same interface as ``V8Engine``; falls back to rendering in-process if the child fails."""

    def __init__(self, exhaust_dir: Path, sample_rate: int = 44100) -> None:
        self._args = (Path(exhaust_dir).resolve(), int(sample_rate))
        self._lock = threading.Lock()
        self._closed = False
        self._local = None
        self._proc = None
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.ABOVE_NORMAL_PRIORITY_CLASS
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "src.audio.render_process", str(self._args[0]), str(self._args[1])],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags,
                cwd=str(paths.PROJECT_ROOT), env={**os.environ, "PYGAME_HIDE_SUPPORT_PROMPT": "1"})
        except OSError as exc:
            self._fall_back(exc)

    def _fall_back(self, exc: Exception) -> None:
        log.warning("Engine sound process failed (%s); rendering in the game process", exc)
        self._local = V8Engine(*self._args)

    def _send(self, message) -> None:
        pickle.dump(message, self._proc.stdin)
        self._proc.stdin.flush()

    def render(self, n: int, p: EngineInput) -> np.ndarray:
        with self._lock:
            if self._local is None and not self._closed:
                try:
                    self._send(("render", n, p))
                    data = self._proc.stdout.read(n * 8)
                    if len(data) == n * 8:
                        return np.frombuffer(data, np.float32).reshape(n, 2)
                    raise OSError("process ended")
                except (OSError, ValueError) as exc:
                    if not self._closed:
                        self._fall_back(exc)
            if self._closed:
                return np.zeros((n, 2), np.float32)
            return self._local.render(n, p)

    def reset(self) -> None:
        with self._lock:
            if self._local is not None:
                self._local.reset()
            elif not self._closed:
                try:
                    self._send(("reset",))
                except (OSError, ValueError):
                    pass                                    # the next render() falls back

    def close(self) -> None:
        self._closed = True
        if self._proc is not None:
            self._proc.kill()                               # unblocks a pending read; it holds no state
            self._proc.wait(timeout=2.0)
            with self._lock:
                for pipe in (self._proc.stdin, self._proc.stdout):
                    try:
                        pipe.close()
                    except OSError:
                        pass


def _serve(exhaust_dir: str, sample_rate: str) -> None:
    engine = V8Engine(Path(exhaust_dir), int(sample_rate))
    requests, replies = sys.stdin.buffer, sys.stdout.buffer
    while True:
        try:
            message = pickle.load(requests)
        except EOFError:
            return
        if message[0] == "reset":
            engine.reset()
        else:
            replies.write(engine.render(message[1], message[2]).tobytes())
            replies.flush()


if __name__ == "__main__":
    _serve(*sys.argv[1:3])
