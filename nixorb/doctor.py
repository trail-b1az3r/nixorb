"""`nixorb doctor` — run every stage of a turn for real.

`nixorb check` says what is installed. Installed is not the same as
working: every failure reported against this project came from a machine
where the packages were all present and a model would not load, or loaded
and then failed on its first input.

So this does what a conversation does. The configured voice says a
sentence, the configured recogniser transcribes it, and the configured
language model answers a question, each through the code the orb itself
uses. Then it listens to the microphone for a moment.
"""
from __future__ import annotations

import asyncio
import os
import re
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from nixorb.settings import Settings

PHRASE = "The weather tomorrow looks sunny, and your disk is nearly full."
QUESTION = "What is the capital of France? Answer in one word."
#: A level this low is a muted or disconnected microphone, not a quiet room.
SILENT_MIC = 1e-5


@dataclass
class Finding:
    """The outcome of one stage."""

    stage: str
    ok: bool
    detail: str
    fix: str = ""


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def understood(said: str, heard: str) -> bool:
    """Did enough of the sentence survive the round trip?"""
    wanted = _words(said)
    return len(wanted & _words(heard)) * 2 >= len(wanted)


def _read_speech(path: Path) -> np.ndarray:
    """A WAV file as the 16 kHz mono float32 every recogniser takes."""
    import soundfile as sf

    from nixorb.asr.base import SAMPLE_RATE

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    count = int(len(mono) * SAMPLE_RATE / rate)
    positions = np.linspace(0, max(len(mono) - 1, 0), count)
    return np.interp(positions, np.arange(len(mono)), mono).astype(np.float32)


async def _check_voice(settings: Settings, wav: Path) -> Finding:
    from nixorb.tts.failover import FailoverTTS
    from nixorb.tts.tts_factory import normalise_backend

    tts = FailoverTTS(settings)
    started = time.monotonic()
    if not await tts.synthesize_to_file(PHRASE, wav):
        return Finding(
            "Voice", False, "no voice could speak",
            "pip install 'nixorb[kokoro]', or install espeak-ng",
        )
    took = time.monotonic() - started
    wanted = normalise_backend(settings.tts_backend)
    if tts.name != wanted and wanted != "espeak":
        return Finding(
            "Voice", True, f"{tts.name} works, standing in for {wanted} ({took:.1f}s)",
            f"the messages above say why {wanted} does not",
        )
    return Finding("Voice", True, f"{wanted} ({took:.1f}s)")


async def _check_hearing(settings: Settings, wav: Path) -> Finding:
    from nixorb.asr.factory import build_asr

    fix = "run `nixorb setup` to pick a recogniser that works here"
    asr = build_asr(settings)
    try:
        await asr.preload()
        started = time.monotonic()
        heard = await asr.transcribe(await asyncio.to_thread(_read_speech, wav))
        took = time.monotonic() - started
        name = asr.active_name
    except Exception as exc:
        return Finding("Hearing", False, f"{asr.name}: {exc}", fix)
    finally:
        await asr.unload()

    if understood(PHRASE, heard):
        return Finding("Hearing", True, f"{name} ({took:.1f}s)")
    return Finding(
        "Hearing", False, f"{name} heard {heard!r} instead of {PHRASE!r}",
        "check asr_language, or try another asr_model",
    )


async def _check_thinking(settings: Settings) -> Finding:
    from nixorb.llm.factory import build_llm
    from nixorb.llm.reasoning import strip_reasoning

    fix = "run `nixorb setup`, or set llm_model to something smaller"
    llm = build_llm(settings)
    try:
        health = await llm.health_check()
        if not health["ok"]:
            return Finding("Thinking", False, str(health["error"]), fix)
        started = time.monotonic()
        answer = strip_reasoning(
            await llm.generate([{"role": "user", "content": QUESTION}])
        )
        took = time.monotonic() - started
    except Exception as exc:
        return Finding("Thinking", False, str(exc), fix)
    finally:
        await llm.close()

    if not answer:
        return Finding(
            "Thinking", False, f"{llm.model} gave an empty answer",
            "raise llm_max_tokens, or leave llm_thinking off",
        )
    return Finding("Thinking", True, f"{llm.model}: {answer[:60]!r} ({took:.1f}s)")


def _check_microphone(settings: Settings) -> Finding:
    fix = "check the input device in System Settings, or set microphone_name"
    try:
        import sounddevice as sd

        from nixorb.asr.base import SAMPLE_RATE
        from nixorb.utils.audio import resolve_input_device

        device: Any = resolve_input_device(
            settings.microphone_index, settings.microphone_name
        )
        audio = sd.rec(
            SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            device=device.index, blocking=True,
        )
    except Exception as exc:
        return Finding("Microphone", False, str(exc), fix)

    level = float(np.sqrt(np.mean(np.square(audio))))
    if level < SILENT_MIC:
        return Finding("Microphone", False, f"{device.name} is silent — muted?", fix)
    return Finding("Microphone", True, f"{device.name} (level {level:.4f})")


def _check_commands(settings: Settings) -> Finding:
    if os.geteuid() == 0:
        return Finding(
            "Commands", False, "NixOrb does not run commands as root",
            "start it as your normal user",
        )
    how = (
        "each one asks first" if settings.require_action_confirmation
        else "they run without asking"
    )
    return Finding("Commands", True, f"allowed — {how}")


async def examine(settings: Settings) -> AsyncIterator[Finding]:
    """Run each stage, yielding findings as they arrive."""
    with tempfile.TemporaryDirectory(prefix="nixorb-doctor-") as folder:
        wav = Path(folder) / "speech.wav"
        voice = await _check_voice(settings, wav)
        yield voice
        if voice.ok:
            yield await _check_hearing(settings, wav)
        else:
            yield Finding("Hearing", False, "not tested: there was no speech to hear")
    yield await _check_thinking(settings)
    yield await asyncio.to_thread(_check_microphone, settings)
    yield _check_commands(settings)
