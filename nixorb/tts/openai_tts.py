"""nixorb/tts/openai_tts.py — OpenAI TTS backend."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from nixorb.core.event_bus import Event, bus
from nixorb.tts.playback import play

if TYPE_CHECKING:
    from nixorb.settings import Settings

log = logging.getLogger(__name__)


class OpenAITTS:
    name = "openai"
    SAMPLE_RATE = 24_000

    def __init__(self, settings: Settings) -> None:
        import openai
        self._client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        # tts_voice is shared, and may describe a voice or name a Piper one.
        voice = settings.tts_voice.strip()
        self._voice  = voice if voice.isalpha() else "alloy"
        #: Why the last speak() produced nothing, or "" if it was fine.
        self.last_error: str = ""
        self._stopped = False

    def stop(self) -> None:
        """Cut playback off mid-sentence (barge-in)."""
        self._stopped = True

    async def speak(self, text: str) -> None:
        self.last_error = ""
        self._stopped = False
        await bus.emit(Event.TTS_START, source="OpenAITTS")
        try:
            pcm_bytes = await self._synthesise(text)

            # Emit PCM so orb can animate to the audio
            await bus.emit(
                Event.TTS_AUDIO_CHUNK,
                data={"pcm": pcm_bytes},
                source="OpenAITTS",
                priority=3,
            )

            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._play_pcm, pcm_bytes)
        except Exception as exc:
            self.last_error = str(exc)
            log.exception("OpenAI TTS failed")
        finally:
            await bus.emit(Event.TTS_DONE, source="OpenAITTS")

    async def _synthesise(self, text: str) -> bytes:
        response = await self._client.audio.speech.create(
            model="tts-1",
            voice=self._voice,
            input=text[:4_096],   # API limit
            response_format="pcm",
        )
        return response.content

    async def synthesize_to_file(self, text: str, output_path: Path) -> bool:
        """Write speech to a WAV file instead of playing it."""
        import soundfile as sf

        try:
            pcm = np.frombuffer(await self._synthesise(text), dtype=np.int16)
            await asyncio.to_thread(sf.write, str(output_path), pcm, self.SAMPLE_RATE)
            return True
        except Exception as exc:
            log.error("TTS: OpenAI could not synthesise: %s", exc)
            return False

    def _play_pcm(self, pcm: bytes) -> None:
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32_768.0
        play(arr, self.SAMPLE_RATE, lambda: self._stopped)
