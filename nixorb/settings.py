"""NixOrb settings — Pydantic v2 settings with TOML persistence."""
from __future__ import annotations

import logging
import os
import sys
import tomllib
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel, ValidationError

_CONFIG_ENV = "NIXORB_CONFIG"
_DEFAULTS_ENV = "NIXORB_DEFAULT_CONFIG"
_DEFAULT_CONFIG = Path.home() / ".config" / "nixorb" / "config.toml"

log = logging.getLogger(__name__)


def config_path() -> Path:
    """The config file NixOrb reads and writes."""
    return Path(os.environ[_CONFIG_ENV]) if _CONFIG_ENV in os.environ else _DEFAULT_CONFIG


# Kept for callers that already used the private name.
_config_path = config_path


def packaged_defaults() -> Path | None:
    """The `default.toml` shipped alongside the package, if it is installed.

    This file is installed as shared data and documented as the defaults,
    but nothing ever read it, so editing it did exactly nothing. It is now
    a real layer underneath the user's own config.
    """
    override = os.environ.get(_DEFAULTS_ENV)
    if override:
        candidate = Path(override)
        return candidate if candidate.is_file() else None

    here = Path(__file__).resolve().parent
    candidates = (
        Path(sys.prefix) / "share" / "nixorb" / "config" / "default.toml",
        Path.home() / ".local" / "share" / "nixorb" / "config" / "default.toml",
        here.parent / "config" / "default.toml",  # a source checkout
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            return dict(tomllib.load(handle))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        log.error("Config: %s could not be read (%s) — ignoring it", path, exc)
        return {}


def _drop_invalid(
    model: type[Settings], data: dict[str, Any], source: str
) -> dict[str, Any]:
    """Keep every key the model accepts, naming the ones it does not.

    A single mistyped value used to fail the whole load, and every other
    setting in the file silently reverted to its default — which is what
    "changing the config does nothing" looked like from the outside. One
    bad key should cost one key.
    """
    kept = dict(data)
    for _ in range(len(data) + 1):
        try:
            model(**kept)
            return kept
        except ValidationError as exc:
            bad = {
                str(error["loc"][0])
                for error in exc.errors()
                if error.get("loc")
            }
            if not bad:
                log.error("Config: %s could not be applied: %s", source, exc)
                return {}
            for key in bad:
                log.error(
                    "Config: %s in %s is not valid (%s) — using the default "
                    "for it; the rest of the file still applies.",
                    key, source, kept.pop(key, None),
                )
    return {}


class Settings(BaseModel):
    """NixOrb configuration — all user-tunable parameters."""

    # ── Orb UI ───────────────────────────────────────────────────── #
    orb_x: int | None = None
    orb_y: int | None = None
    orb_size: int = 88
    orb_opacity: float = 1.0
    hotkey: str = "Ctrl+Alt+Space"

    # ── ASR ──────────────────────────────────────────────────────── #
    # "nemotron"       — NVIDIA's streaming ASR, through transformers.
    # "vosk"           — Kaldi: 40 MB, no torch.
    # "faster_whisper" — CTranslate2 Whisper models (fast, GTX 1080-friendly).
    # "huggingface"    — any transformers ASR model/pipeline (Whisper variants,
    #                     distil-whisper, wav2vec2, Parakeet, Moonshine, ...).
    asr_backend: str = "huggingface"
    # Model identifier, interpreted per-backend: a faster-whisper size/repo
    # (e.g. "large-v3") when asr_backend="faster_whisper", or any HF repo id
    # (e.g. "openai/whisper-large-v3-turbo", "nvidia/parakeet-tdt-0.6b-v2")
    # when asr_backend="huggingface".
    asr_model: str = "nvidia/nemotron-3.5-asr-streaming-0.6b"
    asr_language: str = "en"
    hf_token: str = ""
    # Chunk-and-transcribe partial results while the user is still talking,
    # instead of waiting for silence. Emits Event.ASR_PARTIAL_TRANSCRIPT.
    asr_streaming: bool = False
    asr_streaming_chunk_seconds: float = 2.5
    # Nemotron only. Its cache-aware encoder streams natively rather than
    # re-transcribing a rolling buffer, and this is the latency dial:
    # right-context in 80ms frames, 0 | 3 | 6 | 13 → 80/320/560/1120 ms.
    asr_nemotron_lookahead: int = 3
    microphone_index: int | None = None
    # Preferred input device by name substring (case-insensitive), e.g. "USB".
    # Survives reboots/replugs better than an index, which PipeWire/ALSA can
    # renumber. Tried before microphone_index if both are set.
    microphone_name: str = ""
    # 0.0 (least sensitive, needs a loud/close voice) .. 1.0 (most sensitive,
    # picks up quiet/distant speech but also more room noise). 0.5 reproduces
    # the original fixed threshold.
    mic_sensitivity: float = 0.5

    # ── LLM ──────────────────────────────────────────────────────── #
    # "ollama"      — local Ollama server (default, no API keys)
    # "huggingface" — any local HF model: safetensors via transformers, or a
    #                 GGUF file/repo via llama-cpp-python (auto-detected)
    # "openai"      — any OpenAI-compatible HTTP API (OpenAI, vLLM, LM Studio,
    #                 llama.cpp server, TGI, ...)
    # "auto" prefers the local model and answers through T1 only when the
    # local one cannot load — which is the commonest way the orb ends up
    # with nothing to say. Name a backend directly to pin it.
    llm_backend: str = "auto"
    # Model identifier, interpreted per-backend: an Ollama tag when
    # llm_backend="ollama", or any HF repo id / local path when
    # llm_backend="huggingface", or a model name for the OpenAI-compatible
    # endpoint when llm_backend="openai".
    llm_model: str = "empero-ai/Qwen3.8-2B-Distill-GGUF"
    ollama_host: str = "http://localhost:11434"
    # Which local backend `llm_backend = "auto"` prefers before reaching
    # for T1. Ignored unless llm_backend is "auto".
    llm_local_backend: str = "huggingface"

    # ── T1 API (hypernix) ────────────────────────────────────────── #
    # A hosted answer for when the local model will not load. Leave
    # t1_base_url blank and nothing here is ever contacted.
    t1_base_url: str = ""
    t1_api_key: str = ""
    # Blank lets T1 route the request through your plan's cascade.
    t1_model: str = ""
    t1_timeout: float = 30.0

    # Where web search goes. "auto" scrapes DuckDuckGo first and falls back
    # to hypernix's keyless multi-engine search; "hypernix" prefers it.
    web_search_provider: str = "auto"
    # Specific GGUF filename to pick out of a multi-file HF repo, e.g.
    # "model.Q4_K_M.gguf". Leave blank to auto-pick the first .gguf, or to
    # load full-precision/safetensors weights via transformers instead.
    # Q4_K_M is the repo's recommended quant — 1.31 GB, comfortable on 8 GB VRAM.
    llm_gguf_file: str = "Qwen3.8-2B-Q4_K_M.gguf"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    # 4-bit quantisation for the non-GGUF (transformers) path, so a larger
    # model fits beside ASR on 8 GB. Needs bitsandbytes: nixorb[quant].
    llm_hf_load_in_4bit: bool = False
    # Let a reasoning model think before it answers. Off by default: the
    # thinking is never spoken, so out loud it is only a long silence. Models
    # with no such switch ignore this, and their thinking is still hidden.
    llm_thinking: bool = False
    # Context window for GGUF models, in tokens. The oldest turns are dropped
    # when a conversation outgrows it. Larger costs memory.
    llm_context: int = 8192
    llm_system_prompt: str = (
        "You are NixOrb, a voice assistant running on Arch Linux with KDE "
        "Plasma 6. You're direct, dryly funny, and don't pad your answers. "
        "Your reply is read aloud, so answer the way a person would out "
        "loud: one or two short sentences, the answer first, no preamble, "
        "no markdown, no bullet lists, no code blocks unless asked. Spell "
        "out numbers and units the way you would say them. If you need to "
        "run a shell command, put it in <ACTION>…</ACTION> and say briefly "
        "what you are doing. Only give a long answer when asked for detail. "
        "You can execute bash commands, search the web, capture the screen, "
        "and remember conversations."
    )
    # Reasoning models spend a whole <think> block before answering, and
    # 512 tokens ran out inside it — the thinking was all you ever got.
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.7
    # Seconds to wait for the user to answer a command-confirmation dialog.
    action_confirm_timeout: float = 60.0

    # ── TTS ──────────────────────────────────────────────────────── #
    # "kokoro" | "piper" | "huggingface" | "glados" | "openai" | "espeak"
    tts_backend: str = "huggingface"
    # Tried in order when tts_backend cannot run here. The configured
    # backend is always tried first, whatever this says.
    tts_fallbacks: list[str] = ["kokoro", "huggingface", "piper", "espeak"]
    # Kokoro needs an ONNX model and a voice pack. Leave both blank and
    # NixOrb fetches them once into ~/.local/share/nixorb/kokoro.
    tts_kokoro_model: str = ""
    tts_kokoro_voices: str = ""
    tts_language: str = "en-us"
    # For tts_backend="huggingface": Breeze-TTS-2 is a voice-design model (no
    # named presets) — this is fed to it as a natural-language voice instruction.
    tts_voice: str = "A calm, clear-voiced woman with a dry, confident wit and unhurried delivery."
    tts_speed: float = 1.0
    tts_volume: float = 1.0
    # HF repo id for tts_backend="huggingface" (e.g. "microsoft/speecht5_tts",
    # "suno/bark-small", "hexgrad/Kokoro-82M", any text-to-speech pipeline).
    # NOTE: Breeze-TTS-2 needs ~7.7 GB VRAM minimum (12 GB recommended per its
    # own card) — confirm this actually fits your card before relying on it.
    tts_hf_repo: str = "BreezeBlue/Breeze-TTS-2"
    # Piper ships no voice models. Any name from
    # https://huggingface.co/rhasspy/piper-voices is fetched on first use
    # into ~/.local/share/piper/voices; turn this off to keep NixOrb
    # entirely offline and use only voices already on disk.
    tts_download_voices: bool = True
    # SpeechT5 needs a speaker x-vector: a .npy path, a cmu-arctic-xvectors
    # index, or blank for the default voice. Ignored by other models.
    tts_hf_speaker: str = ""
    # Speak each sentence as the model produces it, rather than waiting for
    # the whole answer. This is most of what makes the orb feel responsive.
    tts_streaming: bool = True

    # ── Wake Word ────────────────────────────────────────────────── #
    # openwakeword ships as the optional "wakeword" extra, so this stays
    # off until the user installs it and opts in.
    wake_word_enabled: bool = False
    # A bundled openwakeword pretrained name ("alexa", "hey_jarvis",
    # "hey_mycroft", "timer", "weather"), or an absolute path to a custom
    # .onnx/.tflite model you trained yourself. "hey_nixorb" is not a real
    # model — nobody has trained one — so this falls back to "hey_jarvis"
    # at runtime with a warning until you point it at a real one.
    # Comma-separate multiple names/paths to activate on any of them, e.g.
    # "~/.local/share/nixorb/wakeword/hey_nixorb.onnx,~/.local/share/nixorb/wakeword/nixorb.onnx".
    wake_word_model: str = "hey_nixorb"
    wake_word_sensitivity: float = 0.5

    # ── Conversation ─────────────────────────────────────────────── #
    # Triggering while the orb is talking stops it and starts listening,
    # rather than queueing behind the current answer.
    barge_in: bool = True
    # After answering, keep listening this long for a follow-up without
    # needing the hotkey again. 0 disables it.
    follow_up_seconds: float = 6.0
    # Cap spoken replies when tts_streaming is off.
    tts_max_sentences: int = 6

    # ── Hugging Face ─────────────────────────────────────────────── #
    # "auto" | "cuda" | "cpu"
    hf_device: str = "auto"
    # Override the model cache location (default: ~/.cache/huggingface).
    hf_cache_dir: str = ""
    # Off by default: this executes Python from the model repo. Some models
    # (custom architectures) do not load without it.
    hf_trust_remote_code: bool = False

    # ── Features ─────────────────────────────────────────────────── #
    screen_capture_enabled: bool = True
    web_search_enabled: bool = True
    web_search_max_results: int = 4
    clipboard_enabled: bool = True
    require_action_confirmation: bool = True
    # bubblewrap sandbox for <ACTION> commands. Off by default: the
    # sandbox is read-only with no network, so an approved command that
    # writes a file or installs a package fails for no visible reason.
    sandbox_actions: bool = False
    memory_enabled: bool = True
    plugins_enabled: bool = True

    # ── VRAM ─────────────────────────────────────────────────────── #
    vram_total_mb: int = 8192
    vram_system_reserve_mb: int = 512
    vram_safety_buffer_mb: int = 256

    # ── Paths ────────────────────────────────────────────────────── #
    plugin_dir: str = str(Path.home() / ".local" / "share" / "nixorb" / "plugins")
    memory_dir: str = str(Path.home() / ".local" / "share" / "nixorb" / "memory")

    @classmethod
    def load(cls) -> Settings:
        """Load settings, layering the user's config over the packaged one.

        Three layers, each overriding the one before: the field defaults
        below, `default.toml` as installed with the package, then the
        user's `~/.config/nixorb/config.toml`. Keys the model rejects are
        dropped individually and named, so one mistake costs one setting
        rather than the whole file.
        """
        merged: dict[str, Any] = {}

        packaged = packaged_defaults()
        if packaged is not None:
            merged.update(_drop_invalid(cls, _read_toml(packaged), str(packaged)))

        user = config_path()
        user.parent.mkdir(parents=True, exist_ok=True)
        if user.exists():
            data = _read_toml(user)
            cls._warn_unknown(data, str(user))
            merged.update(_drop_invalid(cls, data, str(user)))

        try:
            return cls(**merged)
        except ValidationError as exc:  # pragma: no cover - _drop_invalid ran
            log.error("Config: falling back to defaults entirely: %s", exc)
            return cls()

    @classmethod
    def _warn_unknown(cls, data: dict[str, Any], source: str) -> list[str]:
        """Name settings that do not exist, instead of ignoring them.

        pydantic drops unknown keys without a word, so a typo like
        `tts_backendd` looked exactly like a setting that does nothing.
        """
        unknown = sorted(set(data) - set(cls.model_fields))
        for key in unknown:
            near = get_close_matches(key, cls.model_fields, n=1, cutoff=0.7)
            suggestion = f" — did you mean '{near[0]}'?" if near else ""
            log.warning(
                "Config: '%s' in %s is not a NixOrb setting and has no "
                "effect%s", key, source, suggestion,
            )
        return unknown

    def save(self) -> None:
        """Persist current settings to config file."""
        p = _config_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in self.model_dump().items() if v is not None}
        with open(p, "wb") as f:
            tomli_w.dump(data, f)
