"""The ways 2.2.0 failed on a real machine, one class per failure.

Each of these was found by running the real packages rather than a
stand-in, so the fakes here copy the behaviour that broke.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import os
import sys
import time
import types
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from nixorb.settings import Settings


class TestWhisperInput:
    async def test_samples_are_passed_directly(self):
        # A WAV in a BytesIO goes through PyAV, which broke underneath it.
        from nixorb.asr.whisper_engine import WhisperEngine

        seen = []

        class _Model:
            def transcribe(self, audio, **_kwargs):
                seen.append(audio)
                return [], types.SimpleNamespace(language="en", language_probability=1.0)

        engine = WhisperEngine(Settings(asr_backend="faster_whisper"))
        engine._model = _Model()
        engine._transcribe(np.zeros(1600, dtype=np.float32))
        assert isinstance(seen[0], np.ndarray) and seen[0].dtype == np.float32

    async def test_a_question_during_the_preload_does_not_load_twice(self):
        from nixorb.asr.whisper_engine import WhisperEngine

        engine = WhisperEngine(Settings(asr_backend="faster_whisper"))
        loads = []

        def _load():
            loads.append(1)
            time.sleep(0.05)
            return object()

        with patch.object(engine, "_load", _load):
            await asyncio.gather(engine.preload(), engine.preload())
        assert len(loads) == 1


class TestKokoroDownload:
    @pytest.fixture
    def cache(self, tmp_path, monkeypatch):
        import nixorb.tts.kokoro_tts as kokoro

        monkeypatch.setattr(kokoro, "CACHE_DIR", tmp_path / "kokoro")
        return kokoro

    def _serve(self, monkeypatch, body: bytes):
        urls = []

        def _open(url, timeout):
            urls.append(url)
            return io.BytesIO(body)

        monkeypatch.setattr("urllib.request.urlopen", _open)
        return urls

    def test_a_good_file_is_kept_and_not_fetched_again(self, cache, monkeypatch):
        body = b"model"
        monkeypatch.setitem(
            cache.CHECKSUMS, cache.MODEL_FILE, hashlib.sha256(body).hexdigest()
        )
        urls = self._serve(monkeypatch, body)
        path = cache.fetch(cache.MODEL_FILE)
        assert path.read_bytes() == body
        cache.fetch(cache.MODEL_FILE)
        assert len(urls) == 1

    def test_a_truncated_file_is_not_mistaken_for_a_model(self, cache, monkeypatch):
        self._serve(monkeypatch, b"half a mo")
        with pytest.raises(cache.KokoroUnavailable, match="incomplete"):
            cache.fetch(cache.MODEL_FILE)
        assert list(cache.CACHE_DIR.iterdir()) == []

    def test_a_piper_voice_is_not_a_kokoro_voice(self, cache):
        assert cache._voice_name("en_US-lessac-medium") == cache.DEFAULT_VOICE

    @pytest.mark.parametrize("voice,configured,expected", [
        ("ff_siwis", "en-us", "fr-fr"), ("bf_emma", "", "en-gb"),
        ("af_heart", "en", "en-us"), ("af_heart", "fr", "fr-fr"),
    ])
    def test_the_voice_decides_the_language(self, cache, voice, configured, expected):
        assert cache._language_for(voice, configured) == expected

    def test_speed_stays_in_range(self, cache):
        assert cache.KokoroTTS(Settings(tts_speed=3.0))._speed == 2.0


class TestVosk:
    @pytest.mark.parametrize("model,language", [
        ("fr", "fr"), ("en-us", "en-us"), ("uk", "ua"), ("vosk-model-small-de-0.15", "en-us"),
    ])
    def test_asr_model_names_the_language(self, model, language):
        from nixorb.asr.vosk_asr import VoskASREngine

        engine = VoskASREngine(Settings(asr_model=model, asr_language="en"))
        assert engine._language == language

    def test_vosk_calling_exit_is_only_an_error(self, monkeypatch):
        from nixorb.asr.vosk_asr import VoskASREngine

        module = types.ModuleType("vosk")
        module.SetLogLevel = lambda _level: None  # type: ignore[attr-defined]
        module.Model = lambda **_kw: sys.exit(1)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vosk", module)
        with pytest.raises(RuntimeError, match="could not load"):
            VoskASREngine(Settings(asr_model="xx"))._load()


class _Voice:
    def __init__(self, name: str, error: str = "") -> None:
        self.name, self._error = name, error
        self.last_error, self.said = "", []

    async def speak(self, text: str) -> None:
        self.last_error = self._error
        if not self._error:
            self.said.append(text)


class TestVoiceFailover:
    def _tts(self, *voices):
        from nixorb.tts import failover

        with patch.object(failover, "build_chain", lambda _s: iter(voices)):
            return failover.FailoverTTS(Settings())

    async def test_the_next_voice_says_the_same_sentence(self):
        broken, working = _Voice("kokoro", "404"), _Voice("espeak")
        tts = self._tts(broken, working)
        await tts.speak("Hello.")
        await tts.speak("Again.")
        assert working.said == ["Hello.", "Again."]
        assert tts.name == "espeak" and tts.last_error == ""

    async def test_running_out_of_voices_is_reported(self):
        tts = self._tts(_Voice("kokoro", "404"))
        await tts.speak("Hello.")
        assert tts.last_error == "404"

    async def test_preload_settles_on_a_voice_that_loads(self):
        broken, working = _Voice("kokoro"), _Voice("espeak")
        broken.preload = AsyncMock(side_effect=OSError("offline"))  # type: ignore[attr-defined]
        tts = self._tts(broken, working)
        await tts.preload()
        assert tts.name == "espeak"


class TestActionInstructions:
    def test_a_custom_prompt_learns_the_tag(self):
        from nixorb.llm.prompt_builder import with_action_instructions

        prompt = with_action_instructions("You can run commands.")
        assert prompt.startswith("You can run commands.")
        assert "<ACTION>df -h /</ACTION>" in prompt

    def test_a_prompt_that_explains_it_is_left_alone(self):
        from nixorb.llm.prompt_builder import with_action_instructions

        prompt = "Use <ACTION>cmd</ACTION>."
        assert with_action_instructions(prompt) == prompt

    def test_the_shipped_prompt_ends_up_with_it(self):
        from nixorb.llm.prompt_builder import with_action_instructions

        assert "<ACTION>" in with_action_instructions(Settings.load().llm_system_prompt)


class TestApplications:
    @pytest.fixture(autouse=True)
    def desktop(self, tmp_path, monkeypatch):
        apps = tmp_path / "applications"
        apps.mkdir()
        (apps / "f.desktop").write_text("[Desktop Entry]\nExec=/usr/bin/firefox %u\n")
        (apps / "h.desktop").write_text("[Desktop Entry]\nExec=htop\nTerminal=true\n")
        (apps / "e.desktop").write_text("[Desktop Entry]\nExec=env A=1 thing\n")
        monkeypatch.setattr(
            "nixorb.action.executor._application_dirs", lambda: [apps]
        )

    @pytest.mark.parametrize("command,expected", [
        ("firefox", True), ("firefox https://archlinux.org", True), ("firefox &", True),
        ("xdg-open /tmp", True), ("htop", False), ("env", False), ("df -h /", False),
        ("firefox --version | head -1", False), ("echo 'unclosed", False), ("", False),
    ])
    def test_which_commands_open_one(self, command, expected):
        from nixorb.action.executor import opens_application

        assert opens_application(command) is expected

    async def _run(self, command, monkeypatch):
        from nixorb.action.executor import ActionExecutor

        monkeypatch.setattr("nixorb.action.executor.LAUNCH_GRACE_SECONDS", 0.3)
        monkeypatch.setattr("nixorb.action.executor.opens_application", lambda _c: True)
        executor = ActionExecutor.__new__(ActionExecutor)
        executor._build_command = lambda c: ["bash", "-c", c]  # type: ignore[method-assign]
        return await executor._launch(command)

    async def test_it_is_left_running(self, monkeypatch, tmp_path):
        pid_file = tmp_path / "pid"
        result = await self._run(f"echo $$ > {pid_file}; exec sleep 5", monkeypatch)
        pid = int(pid_file.read_text())
        try:
            assert result.success and result.stdout == "Opened."
            os.kill(pid, 0)
        finally:
            os.kill(pid, 15)

    async def test_one_that_dies_at_once_is_a_failure(self, monkeypatch):
        assert not (await self._run("exit 3", monkeypatch)).success


class _Llama:
    """Counts one token per character."""

    metadata: dict = {}

    def tokenize(self, text, add_bos=True):
        return list(text)


class TestContext:
    def _backend(self, **kwargs):
        from nixorb.llm.hf_llm_backend import HuggingFaceLLMBackend

        backend = HuggingFaceLLMBackend(Settings(
            llm_backend="huggingface", llm_model="x.gguf", llm_gguf_file="", **kwargs
        ))
        backend._llama = _Llama()
        return backend

    def test_the_oldest_turns_go_first(self):
        backend = self._backend(llm_context=400, llm_max_tokens=100)
        messages = [{"role": "system", "content": "s" * 50}]
        for i in range(6):
            messages.append({"role": "user", "content": f"{i}" * 50})
            messages.append({"role": "assistant", "content": "a" * 50})
        messages.append({"role": "user", "content": "the question"})

        kept = backend._fit_context(messages)
        assert kept[0] == messages[0] and kept[-1] == messages[-1]
        assert kept[1]["role"] == "user"
        assert sum(len(m["content"]) + 8 for m in kept) <= 300
        assert len(messages) == 14, "the caller's history must not change"

    def test_one_huge_message_is_shortened_not_refused(self):
        backend = self._backend(llm_context=1000, llm_max_tokens=100)
        kept = backend._fit_context([{"role": "user", "content": "A" + "x" * 5000 + "Z"}])
        text = kept[0]["content"]
        assert len(text) <= 900 and text[0] == "A" and text[-1] == "Z"

    def test_what_fits_is_untouched(self):
        backend = self._backend(llm_context=1000, llm_max_tokens=100)
        messages = [{"role": "user", "content": "hi"}]
        assert backend._fit_context(messages) == messages


class TestLateT1Fallback:
    def _auto(self, t1_ok=True, chunks_before_failing=()):
        from nixorb.llm.auto_backend import AutoBackend

        class _Local:
            model = "local"

            async def health_check(self):
                return {"ok": True}

            async def stream(self, _messages, tools=None):
                for chunk in chunks_before_failing:
                    yield chunk
                raise RuntimeError("cannot load")

        class _T1:
            model = "t1"

            async def health_check(self):
                return {"ok": t1_ok, "error": "down"}

            async def stream(self, _messages, tools=None):
                yield "from t1"

        auto = AutoBackend.__new__(AutoBackend)
        auto._local, auto._remote = _Local(), _T1()
        auto._chosen, auto._reason = None, ""
        return auto

    async def test_a_model_that_will_not_load_goes_to_t1(self):
        auto = self._auto()
        assert [c async for c in auto.stream([])] == ["from t1"]

    async def test_half_an_answer_is_not_started_again(self):
        auto = self._auto(chunks_before_failing=["The"])
        with pytest.raises(RuntimeError, match="cannot load"):
            _ = [c async for c in auto.stream([])]

    async def test_the_local_error_survives_a_dead_t1(self):
        auto = self._auto(t1_ok=False)
        with pytest.raises(RuntimeError, match="cannot load"):
            _ = [c async for c in auto.stream([])]


class TestNumba:
    @pytest.mark.parametrize("requires,numpy,conflict", [
        (["numpy<2.6,>=1.22"], "2.6.0", True), (["numpy<2.6,>=1.22"], "2.5.3", False),
        (["llvmlite<0.50,>=0.49"], "2.6.0", False),
    ])
    def test_the_limit_is_numbas_own(self, monkeypatch, requires, numpy, conflict):
        from nixorb import machine

        monkeypatch.setattr("importlib.metadata.requires", lambda _n: requires)
        monkeypatch.setattr(machine, "_version_of", lambda _n: numpy)
        assert bool(machine._numba_conflict()) is conflict

    def test_no_numba_is_no_conflict(self, monkeypatch):
        from importlib.metadata import PackageNotFoundError

        from nixorb import machine

        def _missing(_name):
            raise PackageNotFoundError

        monkeypatch.setattr("importlib.metadata.requires", _missing)
        assert machine._numba_conflict() == ""


class TestSettingsWindow:
    def test_saving_keeps_every_backend(self, qtbot, monkeypatch, tmp_path):
        from nixorb.asr.factory import BACKENDS as ASR
        from nixorb.llm.factory import BACKENDS as LLM
        from nixorb.tts.tts_factory import BACKENDS as TTS
        from nixorb.ui import settings_window

        monkeypatch.setattr(settings_window, "QMessageBox", types.SimpleNamespace(
            information=lambda *a: None, warning=lambda *a: None,
        ))
        monkeypatch.setattr(Settings, "save", lambda self: None)
        for i in range(max(len(ASR), len(LLM), len(TTS))):
            chosen = Settings(
                asr_backend=ASR[i % len(ASR)], llm_backend=LLM[i % len(LLM)],
                tts_backend=TTS[i % len(TTS)], llm_max_tokens=8000,
                tts_hf_repo="facebook/mms-tts-eng",
            )
            before = chosen.model_dump()
            window = settings_window.SettingsWindow(chosen)
            qtbot.addWidget(window)
            window._on_save()
            for key in ("asr_backend", "llm_backend", "tts_backend", "llm_max_tokens"):
                assert getattr(chosen, key) == before[key]


class TestDoctor:
    def test_understood(self):
        from nixorb.doctor import PHRASE, understood

        assert understood(PHRASE, "the weather tomorrow looks sunny your disk is full")
        assert not understood(PHRASE, "")
        assert not understood(PHRASE, "thank you for watching")

    async def test_a_silent_voice_is_reported_and_the_rest_still_runs(self, monkeypatch):
        from nixorb import doctor

        ok = doctor.Finding("x", True, "")
        monkeypatch.setattr(
            doctor, "_check_voice",
            AsyncMock(return_value=doctor.Finding("Voice", False, "no")),
        )
        monkeypatch.setattr(doctor, "_check_thinking", AsyncMock(return_value=ok))
        monkeypatch.setattr(doctor, "_check_microphone", lambda _s: ok)
        found = [f async for f in doctor.examine(Settings())]
        assert len(found) == 5
        assert "not tested" in found[1].detail


class TestHearingSpeech:
    """A sentence has to be heard whenever it starts, in whatever room."""

    RATE = 16000
    BLOCK = 1600

    def _noise(self, seconds, level):
        rng = np.random.default_rng(0)
        return rng.normal(0, level, int(seconds * self.RATE)).astype(np.float32)

    def _speech(self, seconds, level=0.1):
        # Syllables: 200 ms of sound, 100 ms of gap.
        t = np.arange(int(seconds * self.RATE)) / self.RATE
        return (self._noise(seconds, level) * ((t % 0.3) < 0.2)).astype(np.float32)

    def _run(self, *parts, room=0.001, sensitivity=0.015):
        from nixorb.asr.vad import SpeechDetector

        audio = np.concatenate(parts)
        audio = audio + self._noise(len(audio) / self.RATE, room)[: len(audio)]
        detector = SpeechDetector(sensitivity, 2.0, 0.09)
        for start in range(0, len(audio) - self.BLOCK + 1, self.BLOCK):
            detector.feed(audio[start: start + self.BLOCK])
            if detector.finished:
                return detector, (start + self.BLOCK) / self.RATE
        return detector, None

    def _quiet(self, seconds):
        return np.zeros(int(seconds * self.RATE), dtype=np.float32)

    @pytest.mark.parametrize("room", [0.0, 0.001, 0.02])
    def test_talking_straight_away(self, room):
        # 2.2.0 took this for background noise and heard nothing.
        detector, stopped = self._run(self._speech(2.0), self._quiet(4), room=room)
        assert detector.heard
        assert stopped == pytest.approx(4.0, abs=0.4)

    def test_talking_after_a_pause(self):
        detector, stopped = self._run(
            self._quiet(1.5), self._speech(3.0), self._quiet(4)
        )
        assert detector.heard and stopped == pytest.approx(6.5, abs=0.4)

    def test_a_pause_for_thought_does_not_end_it(self):
        _, stopped = self._run(
            self._speech(1.5), self._quiet(1.2), self._speech(1.5), self._quiet(4)
        )
        assert stopped == pytest.approx(6.2, abs=0.4)

    def test_a_long_sentence_is_not_cut_short(self):
        _, stopped = self._run(self._speech(15), self._quiet(4))
        assert stopped == pytest.approx(17, abs=0.5)

    @pytest.mark.parametrize("room", [0.0, 0.005, 0.03])
    def test_an_empty_room_is_not_speech(self, room):
        detector, stopped = self._run(self._quiet(6), room=room)
        assert not detector.heard and stopped is None

    def test_a_click_is_not_speech(self):
        click = self._quiet(6)
        click[16000:16400] = 0.8
        assert not self._run(click)[0].heard

    def test_a_microphone_that_opens_with_zeros(self):
        from nixorb.asr.vad import SpeechDetector

        detector = SpeechDetector(0.015, 2.0, 0.09)
        fan = self._noise(6, 0.03)
        fan[:3200] = 0.0
        for start in range(0, len(fan), self.BLOCK):
            detector.feed(fan[start: start + self.BLOCK])
        assert not detector.heard


class TestToolCalls:
    """Plugins only work if the model and NixOrb agree on how to ask."""

    GLM = ("<tool_call>weather<arg_key>city</arg_key><arg_value>Oslo</arg_value>"
           "<arg_key>days</arg_key><arg_value>2</arg_value></tool_call>")
    TOOLS = [{"type": "function", "function": {
        "name": "weather", "description": "Forecast",
        "parameters": {"properties": {"city": {"type": "string"}}},
    }}]

    def _backend(self, template="", pieces=()):
        from nixorb.llm.hf_llm_backend import HuggingFaceLLMBackend

        backend = HuggingFaceLLMBackend(Settings(
            llm_backend="huggingface", llm_model="x.gguf", llm_gguf_file=""
        ))

        class _Model(_Llama):
            metadata = {"tokenizer.chat_template": template}
            seen: dict = {}

            def create_chat_completion(self, **kwargs):
                self.seen.update(kwargs)
                return iter([{"choices": [{"delta": {"content": p}}]} for p in pieces])

        backend._llama = _Model()
        return backend

    @pytest.mark.parametrize("body,expected", [
        ('{"name": "a", "arguments": {"b": 1}}', {"name": "a", "arguments": {"b": 1}}),
        ('{"name": "a", "parameters": {"b": 1}}', {"name": "a", "arguments": {"b": 1}}),
        ("a", {"name": "a", "arguments": {}}),
        ('{{"name": "a", "arguments": {}}}', {"name": "a", "arguments": {}}),
        ('{{"name": "a", "arguments": {"b": "c"}}}}',
         {"name": "a", "arguments": {"b": "c"}}),
        ("a\n<arg_key>b</arg_key>\n<arg_value>x y</arg_value>\n",
         {"name": "a", "arguments": {"b": "x y"}}),
        ("{broken", None), ("what is this", None),
    ])
    def test_both_formats_are_read(self, body, expected):
        from nixorb.llm.hf_llm_backend import _parse_tool_call

        assert _parse_tool_call(body) == expected

    @pytest.mark.parametrize("size", [1, 3, 7, 500])
    async def test_a_call_never_leaks_however_it_is_split(self, size, started_bus):
        text = f"Let me check. {self.GLM}"
        pieces = [text[i: i + size] for i in range(0, len(text), size)]
        backend = self._backend(pieces=pieces)
        said = "".join([c async for c in backend.stream([{"role": "user", "content": "x"}])])
        assert said == "Let me check. "
        assert backend.last_tool_calls == [
            {"name": "weather", "arguments": {"city": "Oslo", "days": 2}}
        ]

    async def test_a_less_than_sign_still_gets_through(self, started_bus):
        backend = self._backend(pieces=["1 ", "<", " 2 and a <"])
        said = [c async for c in backend.stream([{"role": "user", "content": "x"}])]
        assert "".join(said) == "1 < 2 and a <"

    def test_a_template_that_takes_tools_gets_them(self):
        messages = [{"role": "user", "content": "x"}]
        backend = self._backend(template="{% if tools %}…{% endif %}")
        assert backend._prepare(messages, self.TOOLS) == (messages, self.TOOLS)

    def test_any_other_template_gets_plain_conversation(self):
        backend = self._backend(template="{{ messages }}")
        prepared, tools = backend._prepare([
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "weather", "arguments": {}}}]},
            {"role": "tool", "name": "weather", "content": "Rain"},
        ], self.TOOLS)
        assert tools is None
        assert [m["role"] for m in prepared] == ["system", "user", "assistant", "user"]
        assert '"city"' in prepared[0]["content"]
        assert "Rain" in prepared[3]["content"]


class TestNeverSilent:
    @pytest.mark.parametrize("results,unfinished,expected", [
        ([], False, "no answer"),
        ([{"returncode": 0}], False, "Done"),
        ([{"returncode": 0}], True, "couldn't finish"),
        ([{"returncode": 127}], False, "didn't work"),
        ([{"returncode": -1, "approved": False}], False, "didn't run"),
    ])
    def test_a_turn_ends_in_words(self, results, unfinished, expected):
        from nixorb.action.executor import ActionResult
        from nixorb.main import _outcome

        done = [ActionResult(command="x", **r) for r in results]
        assert expected in _outcome(done, unfinished)

    async def test_a_plugin_named_as_a_command_is_called(self, monkeypatch, started_bus):
        from nixorb.action.executor import ActionExecutor

        monkeypatch.setattr("os.geteuid", lambda: 1000)
        executor = ActionExecutor(Settings(require_action_confirmation=False))
        executor.plugins = types.SimpleNamespace(
            get_tool_function=lambda name: name == "system_status",
            dispatch=AsyncMock(return_value="all well"),
        )
        results = await executor.handle_llm_output("<ACTION>system_status()</ACTION>")
        assert results[0].stdout == "all well" and results[0].success

    async def test_it_still_asks_first(self, monkeypatch, started_bus):
        from nixorb.action.executor import ActionExecutor

        monkeypatch.setattr("os.geteuid", lambda: 1000)
        executor = ActionExecutor(Settings(require_action_confirmation=True))
        executor._request_approval = AsyncMock(return_value=False)  # type: ignore[method-assign]
        executor.plugins = types.SimpleNamespace(
            get_tool_function=lambda _n: True, dispatch=AsyncMock(),
        )
        results = await executor.handle_llm_output("<ACTION>start_service</ACTION>")
        assert not results[0].approved
        executor.plugins.dispatch.assert_not_awaited()


class TestPlayback:
    """Interrupting used to deadlock the player against `sounddevice.stop()`."""

    @pytest.fixture
    def stream(self, monkeypatch):
        calls: list = []

        class _Stream:
            def __init__(self, **kwargs):
                calls.append(("open", kwargs["channels"], kwargs["samplerate"]))

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                calls.append("close")

            def write(self, block):
                calls.append(len(block))

            def abort(self):
                calls.append("abort")

        module = types.ModuleType("sounddevice")
        module.OutputStream = _Stream  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", module)
        return calls

    def test_everything_is_played(self, stream):
        from nixorb.tts.playback import play

        play(np.zeros(1100), 1000, lambda: False)
        assert stream[0] == ("open", 1, 1000) and stream[-1] == "close"
        assert sum(c for c in stream if isinstance(c, int)) == 1100
        assert "abort" not in stream

    def test_an_interruption_is_noticed_between_blocks(self, stream):
        from nixorb.tts.playback import play

        play(np.zeros((5000, 2)), 1000, lambda: len(stream) > 3)
        assert stream == [("open", 2, 1000), 50, 50, 50, "abort", "close"]

    def test_no_voice_goes_around_it(self):
        from pathlib import Path

        import nixorb.tts

        for path in Path(nixorb.tts.__file__).parent.glob("*.py"):
            source = path.read_text()
            assert "sd.play(" not in source and "sd.stop()" not in source, path.name


def test_quitting_does_not_wait_for_a_stuck_thread():
    import subprocess

    code = (
        "import threading, time\n"
        "from nixorb.main import _exit_within\n"
        "threading.Thread(target=time.sleep, args=(60,)).start()\n"
        "_exit_within(0.2)\n"
    )
    assert subprocess.run([sys.executable, "-c", code], timeout=20).returncode == 0
