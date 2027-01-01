"""Play speech so that it can be interrupted.

`sounddevice.play()` is stopped by calling `sounddevice.stop()` from
somewhere else. When the playing thread is waiting for the sound to end at
that moment, both try to close the same stream and neither returns. Every
interruption risked that, and quitting mid-sentence left a process behind
that held the model in memory and would not exit.

Here the thread that opens the stream is the only one that touches it. To
interrupt it, make `should_stop` return True.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

#: How long an interruption may take to be noticed.
BLOCK_SECONDS = 0.05


def play(samples: np.ndarray, rate: int, should_stop: Callable[[], bool]) -> None:
    """Play float audio, blocking until it ends or is told to stop."""
    import sounddevice as sd

    audio = np.ascontiguousarray(samples, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    block = max(1, int(rate * BLOCK_SECONDS))

    with sd.OutputStream(
        samplerate=int(rate), channels=audio.shape[1], dtype="float32"
    ) as stream:
        for start in range(0, len(audio), block):
            if should_stop():
                # Drop what is buffered; leaving normally plays it out.
                stream.abort()
                return
            stream.write(audio[start: start + block])
