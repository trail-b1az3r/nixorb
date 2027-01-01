"""Kokoro — a good neural voice that does not need torch.

The Hugging Face TTS backend is the flexible one, and it wants torch plus
a matching transformers. On a machine without that stack — which is most
machines that have not been set up for ML — it cannot run, and NixOrb
falls back to Piper's binary or to espeak's robot.

Kokoro is an 82M-parameter model that runs through onnxruntime. No torch,
no CUDA, no transformers version to match, a few hundred megabytes, and it
sounds like a person. That makes it the best voice available to a plain
install, which is why it is here.

It needs two files — the model and the voice pack — and they are not
bundled with the pip package. `tts_kokoro_model` and `tts_kokoro_voices`
take paths; left blank, NixOrb fetches the pair kokoro-onnx publishes
(about 120 MB together) once, and caches them under
~/.local/share/nixorb/kokoro.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nixorb.core.event_bus import Event, bus

if TYPE_CHECKING:
    from nixorb.settings import Settings

log = logging.getLogger(__name__)

#: Where the two files are cached when they are not given as paths.
CACHE_DIR = Path.home() / ".local" / "share" / "nixorb" / "kokoro"

#: The model and voice pack kokoro-onnx publishes for itself. They have to
#: come as a pair: the Hub's Kokoro exports ship one raw file per voice,
#: which kokoro-onnx cannot read.
DOWNLOAD_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
MODEL_FILE = "kokoro-v1.0.int8.onnx"
VOICES_FILE = "voices-v1.0.bin"
CHECKSUMS = {
    MODEL_FILE: "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    VOICES_FILE: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
DOWNLOAD_TIMEOUT = 30.0

DEFAULT_VOICE = "af_heart"

#: Kokoro rejects anything outside this range outright.
MIN_SPEED, MAX_SPEED = 0.5, 2.0

#: The first letter of a voice id is its language.
VOICE_LANGUAGES = {
    "a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi",
    "i": "it", "j": "ja", "p": "pt-br", "z": "cmn",
}
#: Everyday codes espeak does not accept.
LANGUAGE_ALIASES = {"en": "en-us", "fr": "fr-fr", "pt": "pt-br", "zh": "cmn"}

_VOICE_ID = re.compile(r"[a-z][fm]_[a-z]+")


class KokoroUnavailable(RuntimeError):
    """Kokoro cannot run — the package or its model files are missing."""


class KokoroTTS:
    """Neural text-to-speech through onnxruntime."""

    name = "kokoro"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings
        self._voice = _voice_name(getattr(settings, "tts_voice", "") if settings else "")
        speed = float(getattr(settings, "tts_speed", 1.0) or 1.0)
        self._speed = min(MAX_SPEED, max(MIN_SPEED, speed))
        self._language = _language_for(
            self._voice, str(getattr(settings, "tts_language", "") or "")
        )
        self._model_path = str(getattr(settings, "tts_kokoro_model", "") or "")
        self._voices_path = str(getattr(settings, "tts_kokoro_voices", "") or "")
        self._engine: Any = None
        self._stopped = False
        #: Why the last speak() produced nothing, or "" if it was fine.
        self.last_error: str = ""

    # ── availability ─────────────────────────────────────────────── #

    @property
    def available(self) -> bool:
        """True when the package is importable. Files are fetched lazily."""
        import importlib.util

        try:
            return importlib.util.find_spec("kokoro_onnx") is not None
        except (ImportError, ValueError):
            return False

    def stop(self) -> None:
        self._stopped = True
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass

    # ── loading ──────────────────────────────────────────────────── #

    def _resolve_files(self) -> tuple[str, str]:
        """The model and voice-pack paths, downloading them if need be."""
        # One given and one blank is fine: fetch only the missing half.
        paths = []
        for given, filename in (
            (self._model_path, MODEL_FILE), (self._voices_path, VOICES_FILE)
        ):
            if given:
                path = Path(given).expanduser()
                if not path.is_file():
                    raise KokoroUnavailable(f"{given} does not exist")
            else:
                path = fetch(filename)
            paths.append(str(path))
        return paths[0], paths[1]

    def _load(self) -> Any:
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            from nixorb.hf import explain_import_error

            raise KokoroUnavailable(
                explain_import_error(exc, "kokoro_onnx", "The Kokoro voice",
                                     extra="kokoro")
            ) from exc

        model_path, voices_path = self._resolve_files()
        log.info("TTS: loading Kokoro from %s", model_path)
        engine = Kokoro(model_path, voices_path)

        voices = getattr(engine, "voices", None)
        if voices is not None and self._voice not in voices:
            log.warning(
                "TTS: Kokoro has no voice '%s' — using '%s'. It has: %s",
                self._voice, DEFAULT_VOICE, ", ".join(sorted(voices)),
            )
            self._voice = DEFAULT_VOICE
            self._language = VOICE_LANGUAGES["a"]
        return engine

    async def preload(self) -> None:
        """Fetch and load the model now, rather than mid-answer."""
        if self._engine is None:
            self._engine = await asyncio.to_thread(self._load)

    def _synthesise(self, text: str) -> tuple[np.ndarray, int]:
        if self._engine is None:
            self._engine = self._load()
        audio, rate = self._engine.create(
            text, voice=self._voice, speed=self._speed, lang=self._language
        )
        return np.asarray(audio, dtype=np.float32), int(rate)

    # ── speaking ─────────────────────────────────────────────────── #

    async def speak(self, text: str) -> None:
        if not text.strip():
            return
        self._stopped = False
        self.last_error = ""
        await bus.emit(Event.TTS_START, source="KokoroTTS")
        try:
            audio, rate = await asyncio.to_thread(self._synthesise, text)
        except Exception as exc:
            self.last_error = str(exc)
            log.error("TTS: Kokoro failed: %s", exc)
        else:
            if not self._stopped:
                try:
                    await asyncio.to_thread(self._play, audio, rate)
                except Exception as exc:
                    # The speakers, not the voice: no other engine would help.
                    log.error("TTS: playback failed: %s", exc)
        finally:
            await bus.emit(Event.TTS_DONE, source="KokoroTTS")

    def _play(self, audio: np.ndarray, rate: int) -> None:
        import sounddevice as sd

        volume = float(getattr(self._settings, "tts_volume", 1.0) or 1.0)
        sd.play(audio * volume, samplerate=rate, blocking=True)
        sd.wait()

    async def synthesize_to_file(self, text: str, output_path: Path) -> bool:
        try:
            audio, rate = await asyncio.to_thread(self._synthesise, text)
        except Exception as exc:
            log.error("TTS: Kokoro could not synthesise: %s", exc)
            return False
        try:
            import soundfile as sf

            await asyncio.to_thread(sf.write, str(output_path), audio, rate)
        except Exception as exc:
            log.error("TTS: could not write %s: %s", output_path, exc)
            return False
        return True


def fetch(filename: str) -> Path:
    """Download one of Kokoro's files into the cache, once.

    Written to a temporary name and checked before it is renamed, so an
    interrupted download is never mistaken for a model.
    """
    target = CACHE_DIR / filename
    if target.is_file():
        return target

    url = f"{DOWNLOAD_URL}/{filename}"
    partial = target.with_name(f"{filename}.{os.getpid()}.part")
    log.info("TTS: downloading %s (once)", url)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with (
            urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT) as response,
            open(partial, "wb") as out,
        ):
            while block := response.read(1 << 20):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != CHECKSUMS[filename]:
            raise OSError("the download is incomplete or corrupt")
        partial.replace(target)
    except Exception as exc:
        raise KokoroUnavailable(
            f"could not fetch {url}: {exc}. Download {MODEL_FILE} and "
            f"{VOICES_FILE} by hand into {CACHE_DIR}, or set "
            "tts_kokoro_model and tts_kokoro_voices to where they are."
        ) from exc
    finally:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
    return target


def _language_for(voice: str, configured: str) -> str:
    """The language to pronounce text in.

    A voice belongs to a language, and `tts_language` defaults to US
    English — so a French voice left on the default would read French with
    English pronunciation. The voice decides unless something else was
    chosen deliberately.
    """
    language = configured.strip().lower().replace("_", "-")
    language = LANGUAGE_ALIASES.get(language, language)
    if language and language != "en-us":
        return language
    return VOICE_LANGUAGES.get(voice[:1], "en-us")


def _voice_name(configured: str) -> str:
    """Kokoro voices are short ids like `af_heart`, not prose.

    `tts_voice` is shared with every other backend, and its default is a
    sentence describing a voice for the Hugging Face voice-design models.
    Handing that to Kokoro picks nothing.
    """
    text = (configured or "").strip()
    if not text:
        return DEFAULT_VOICE
    # Language, gender, name. Piper's `en_US-lessac-medium` must not match.
    if _VOICE_ID.fullmatch(text):
        return text
    log.info(
        "TTS: tts_voice is not a Kokoro voice id — using '%s'. Kokoro voices "
        "look like 'af_heart', 'am_michael', 'bf_emma'.", DEFAULT_VOICE,
    )
    return DEFAULT_VOICE
