"""
nixorb/tts/glados_tts.py — GLaDOS-style TTS using torphix/stablelm-2-glados-v1.

The torphix/stablelm-2-glados-v1 model on HuggingFace is a StableLM model
fine-tuned with GLaDOS personality. For TTS we use the model's text-to-speech
pipeline if available, otherwise fall back to SpeechT5 with a custom voice.

If you want a true GLaDOS *voice*, install and configure piper-tts with
a GLaDOS voice model (several are available in the community).
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from nixorb.core.event_bus import Event, bus
from nixorb.tts.playback import play

if TYPE_CHECKING:
    from nixorb.settings import Settings

log = logging.getLogger(__name__)


class GladosTTS:
    """
    GLaDOS-style TTS. Uses the pipeline from the HF model if it exposes
    a TTS head; otherwise falls back to SpeechT5 + vocoder with a
    neutral voice and slightly robotic pitch.
    """

    name = "glados"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pipeline: tuple[str, Any] | None = None
        self._loaded   = False
        #: Why the last speak() produced nothing, or "" if it was fine.
        self.last_error: str = ""
        self._stopped = False

    def stop(self) -> None:
        """Cut playback off mid-sentence (barge-in)."""
        self._stopped = True

    def _load(self) -> tuple[str, Any]:
        try:
            from transformers import pipeline as hf_pipeline
            # Try TTS pipeline directly
            task: Any = "text-to-speech"
            pipe = hf_pipeline(
                task,
                model=self._settings.tts_hf_repo,
                token=self._settings.hf_token or None,
                device=0 if _has_cuda() else -1,
            )
            log.info("GladosTTS: pipeline loaded from %s", self._settings.tts_hf_repo)
            return ("pipeline", pipe)
        except Exception as exc:
            log.warning("GladosTTS: TTS pipeline unavailable (%s), using SpeechT5", exc)
            return _load_speecht5(self._settings.hf_token)

    async def speak(self, text: str) -> None:
        self.last_error = ""
        self._stopped = False
        await bus.emit(Event.TTS_START, source="GladosTTS")
        loop = asyncio.get_running_loop()
        try:
            if not self._loaded:
                self._pipeline = await loop.run_in_executor(None, self._load)
                self._loaded   = True

            pcm = await loop.run_in_executor(None, self._synthesise, text)
            if pcm is not None:
                await bus.emit(
                    Event.TTS_AUDIO_CHUNK, data={"pcm": pcm}, source="GladosTTS"
                )
                await loop.run_in_executor(
                    None, _play, pcm, lambda: self._stopped
                )
        except Exception as exc:
            self.last_error = str(exc)
            log.exception("GladosTTS synthesis failed")
            await bus.emit(
                Event.LOG,
                data={"level": "error", "msg": f"❌ TTS failed: {exc}"},
                source="GladosTTS",
            )
        finally:
            await bus.emit(Event.TTS_DONE, source="GladosTTS")

    async def synthesize_to_file(self, text: str, output_path: Path) -> bool:
        """Write speech to a WAV file instead of playing it."""
        import soundfile as sf

        try:
            if not self._loaded:
                self._pipeline = await asyncio.to_thread(self._load)
                self._loaded   = True
            pcm = await asyncio.to_thread(self._synthesise, text)
            samples = np.frombuffer(pcm or b"", dtype=np.int16)
            await asyncio.to_thread(sf.write, str(output_path), samples, 16000)
            return bool(samples.size)
        except Exception as exc:
            log.error("TTS: GLaDOS could not synthesise: %s", exc)
            return False

    def _synthesise(self, text: str) -> bytes | None:
        if self._pipeline is None:
            return None
        kind, pipe = self._pipeline
        if kind == "pipeline":
            out = cast(Any, pipe)(text)
            arr = np.array(out["audio"], dtype=np.float32)
            if arr.ndim > 1:
                arr = arr[0]
            return (arr * 32767).astype(np.int16).tobytes()
        # SpeechT5 path
        return _synthesise_speecht5(pipe, text)


# ── Helpers ───────────────────────────────────────────────────────── #

def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _load_speecht5(token: str | None) -> tuple[str, Any]:
    import torch
    from datasets import load_dataset
    from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

    device = "cuda" if _has_cuda() else "cpu"
    proc  = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts", token=token or None)
    model = cast(Any, SpeechT5ForTextToSpeech.from_pretrained(
        "microsoft/speecht5_tts", token=token or None
    )).to(device)
    voc   = cast(Any, SpeechT5HifiGan.from_pretrained(
        "microsoft/speecht5_hifigan", token=token or None
    )).to(device)
    embs  = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
    # speaker 7306 = neutral/robotic sounding
    spk   = torch.tensor(embs[7306]["xvector"]).unsqueeze(0).to(device)
    return ("speecht5", (proc, model, voc, spk))


def _synthesise_speecht5(pipe: Any, text: str) -> bytes | None:
    import torch
    proc, model, voc, spk = pipe
    inputs = proc(text=text, return_tensors="pt").to(spk.device)
    with torch.no_grad():
        speech = model.generate_speech(inputs["input_ids"], spk, vocoder=voc)
    arr = speech.cpu().numpy()
    return (arr * 32767).astype(np.int16).tobytes()


def _play(
    pcm: bytes, should_stop: Callable[[], bool], sr: int = 16000
) -> None:
    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    play(arr, sr, should_stop)
