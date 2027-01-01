"""Tell speech from the room it is spoken in.

The level that counts as speech depends on how loud the room is. That used
to be measured once, from the first half second of a recording — which is
where the speech is, if you start talking when the orb says it is
listening. Your own voice became the background, the threshold went above
it, and the answer was "no speech detected".

So nothing is decided from the opening. Each block is judged against the
quietest sound heard so far, and as that becomes clearer everything before
it is judged again. Speech always has gaps in it, and silence follows it,
so the room shows itself within a syllable or two either way.
"""
from __future__ import annotations

import numpy as np

#: Length of one judged block. Short enough to fall between syllables.
BLOCK_SECONDS = 0.1
#: How far above the room a block has to be.
SPEECH_RATIO = 2.5
#: The share of blocks assumed to be quiet. Not the minimum: a microphone
#: often opens with a few blocks of pure zeros.
QUIET_PERCENTILE = 10
#: Anything briefer is a click or a bump.
MIN_LOUD_SECONDS = 0.2


class SpeechDetector:
    """Judges a recording block by block as it arrives."""

    def __init__(
        self, threshold: float, silence_seconds: float, ceiling: float,
        block_seconds: float = BLOCK_SECONDS,
    ) -> None:
        self._base = threshold
        self._ceiling = max(ceiling, threshold)
        self._silence_blocks = max(1, round(silence_seconds / block_seconds))
        self._min_loud = max(1, round(MIN_LOUD_SECONDS / block_seconds))
        self._levels: list[float] = []
        self.threshold = threshold
        #: Has anything been said yet?
        self.heard = False
        #: Was something said, and has the speaker now stopped?
        self.finished = False

    def feed(self, chunk: np.ndarray) -> float:
        """Take the next block. Returns its level, 0..1, for the orb's ring."""
        rms = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
        self._levels.append(rms)

        levels = np.asarray(self._levels)
        room = float(np.percentile(levels, QUIET_PERCENTILE))
        self.threshold = max(self._base, min(room * SPEECH_RATIO, self._ceiling))

        loud = np.flatnonzero(levels > self.threshold)
        self.heard = loud.size >= self._min_loud
        self.finished = (
            self.heard and levels.size - 1 - int(loud[-1]) >= self._silence_blocks
        )
        return min(1.0, rms / self.threshold) if self.threshold else 0.0

    @property
    def peak(self) -> float:
        return max(self._levels, default=0.0)
