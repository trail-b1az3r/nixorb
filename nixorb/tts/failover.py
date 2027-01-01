"""Keep talking when a voice stops working.

Choosing a backend at startup only proves its package is installed. The
model still has to be downloaded and loaded, and when that failed — no
network on the first run, a repo that moved, not enough memory — every
sentence failed the same way and the orb sat there in silence.

This walks the same chain `build_tts` does, but at the moment of speaking:
an engine that cannot say a sentence is dropped for the session, and the
next one says it instead.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nixorb.tts.tts_factory import build_chain

if TYPE_CHECKING:
    from nixorb.settings import Settings

log = logging.getLogger(__name__)


class FailoverTTS:
    """Speaks through the first engine in the chain that actually works."""

    def __init__(self, settings: Settings) -> None:
        self._chain = build_chain(settings)
        self._engine: Any = next(self._chain)
        self.last_error: str = ""

    @property
    def name(self) -> str:
        return str(getattr(self._engine, "name", "tts"))

    @property
    def engine(self) -> Any:
        """The engine currently speaking."""
        return self._engine

    def _advance(self, reason: str) -> bool:
        """Move to the next engine, or return False when there is none."""
        failed = self.name
        following = next(self._chain, None)
        if following is None:
            log.error("TTS: %s failed (%s) and no other voice is left", failed, reason)
            return False
        self._engine = following
        log.warning(
            "TTS: %s failed (%s) — speaking through %s from now on",
            failed, reason, self.name,
        )
        return True

    def stop(self) -> None:
        stop = getattr(self._engine, "stop", None)
        if callable(stop):
            stop()

    async def preload(self) -> None:
        """Load the voice, settling on one that works before it is needed."""
        while True:
            load = getattr(self._engine, "preload", None)
            if load is None:
                return
            try:
                await load()
                return
            except Exception as exc:
                if not self._advance(str(exc)):
                    return

    async def speak(self, text: str) -> None:
        self.last_error = ""
        while True:
            await self._engine.speak(text)
            reason = str(getattr(self._engine, "last_error", "") or "")
            if not reason:
                return
            if not self._advance(reason):
                self.last_error = reason
                return

    async def synthesize_to_file(self, text: str, output_path: Path) -> bool:
        while True:
            write = getattr(self._engine, "synthesize_to_file", None)
            if write is not None and await write(text, output_path):
                return True
            if not self._advance("could not synthesise speech"):
                return False
