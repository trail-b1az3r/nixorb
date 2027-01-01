"""nixorb/llm/hf_llm_backend.py — any local HuggingFace LLM, GGUF or full-precision.

Mirrors ``OllamaBackend``'s interface exactly (``stream``, ``last_tool_calls``,
``health_check``, ``close``, ``.model``, ``generate``) so main.py's
tool-calling loop and turn handling work unmodified regardless of which
backend ``build_llm`` returned.

Two model kinds, auto-detected from ``settings.llm_model`` /
``settings.llm_gguf_file``:

  * GGUF, via llama-cpp-python — used when ``llm_gguf_file`` is set, or the
    model string names a ``.gguf`` file, or the repo id looks like a GGUF
    repo (e.g. anything under ``*-GGUF``). Much lighter on the GTX 1080's
    8GB than full precision.
  * Full-precision / safetensors, via transformers — everything else. Loads
    with ``device_map="auto"`` and fp16 on CUDA, matching this project's
    documented Pascal constraints (no bf16, no flash-attn2).

Tool calling has no standard across arbitrary HF checkpoints the way it does
for Ollama's API, so this implements the convention several popular
instruct models (Qwen2.5, Hermes, Llama-3.1 fine-tunes) already speak
natively via their chat template: a ``<tool_call>{"name": ..., "arguments":
{...}}</tool_call>`` tag in the output. For models whose chat template
doesn't accept a ``tools=`` argument, the same convention is requested
explicitly via an appended system instruction, so tool calling degrades
gracefully instead of silently doing nothing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nixorb.core.event_bus import Event, bus

if TYPE_CHECKING:
    from nixorb.settings import Settings

log = logging.getLogger(__name__)

_SENTINEL = object()
_TOOL_OPEN, _TOOL_CLOSE = "<tool_call>", "</tool_call>"
_TOOL_CALL_RE = re.compile(
    re.escape(_TOOL_OPEN) + r"(.*?)" + re.escape(_TOOL_CLOSE), re.DOTALL
)
#: The other common way to write a call: a name, then tagged arguments.
_TOOL_ARG_RE = re.compile(
    r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL
)

_TOOL_FALLBACK_INSTRUCTIONS = (
    "\n\nYou have access to tools. If you need to call one, respond with "
    "exactly one line of the form:\n"
    "<tool_call>{{\"name\": \"tool_name\", \"arguments\": {{...}}}}</tool_call>\n"
    "Available tools:\n{tool_list}"
)


class HuggingFaceLLMError(RuntimeError):
    """Raised when a local HF model can't be loaded or fails to generate."""


def _unfinished_tag(text: str) -> int:
    """Where an unclosed tool call starts in `text`, or its length."""
    start = text.rfind(_TOOL_OPEN)
    if start >= 0 and _TOOL_CLOSE not in text[start:]:
        return start
    for size in range(min(len(_TOOL_OPEN) - 1, len(text)), 0, -1):
        if _TOOL_OPEN.startswith(text[-size:]):
            return len(text) - size
    return len(text)


def _parse_tool_call(body: str) -> dict[str, Any] | None:
    """Read one call, in either of the formats models write."""
    body = body.strip()
    if body.startswith("{"):
        try:
            # Qwen 2.5 doubles the outer braces, as its own template shows it,
            # and not always evenly — so read one object and stop there.
            # strict=False: models put raw newlines inside strings.
            call, _ = json.JSONDecoder(strict=False).raw_decode(
                re.sub(r"^\{\s*\{", "{", body)
            )
        except json.JSONDecodeError:
            return None
        arguments = call.get("arguments") or call.get("parameters") or {}
        return {"name": call["name"], "arguments": arguments} if call.get("name") else None

    # name<arg_key>k</arg_key><arg_value>v</arg_value>…
    name = body.split("<", 1)[0].strip()
    if not re.fullmatch(r"[\w.-]+", name):
        return None
    arguments = {}
    for key, raw in _TOOL_ARG_RE.findall(body):
        try:
            arguments[key] = json.loads(raw)
        except json.JSONDecodeError:
            arguments[key] = raw
    return {"name": name, "arguments": arguments}


_THINK_OPEN = "<think>"


def _ends_in_thought(prompt: str) -> bool:
    """Does this prompt open a <think> block for the model to continue?

    The model's own output then starts mid-thought, so the opening tag has
    to be put back for anything downstream to recognise it as thinking.
    """
    return prompt.rstrip().endswith(_THINK_OPEN)


def _looks_like_gguf(model_id: str) -> bool:
    lowered = model_id.lower()
    return lowered.endswith(".gguf") or "gguf" in Path(lowered).name


class HuggingFaceLLMBackend:
    """Local LLM backend for any transformers or GGUF checkpoint."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model_id = settings.llm_model
        self._gguf_file = getattr(settings, "llm_gguf_file", "") or ""
        self._token = getattr(settings, "hf_token", "") or None
        self._use_gguf = bool(self._gguf_file) or _looks_like_gguf(self._model_id)

        self._n_ctx = int(getattr(settings, "llm_context", 0) or 8192)
        self._thinking = bool(getattr(settings, "llm_thinking", False))
        # Set per request when the prompt itself opens the <think> block.
        self._opens_in_thought = False
        self._load_lock = threading.Lock()
        # One llama.cpp context can only serve one request at a time.
        self._generate_lock = threading.Lock()

        self._llama: Any = None  # llama_cpp.Llama instance
        self._hf_model: Any = None  # transformers model
        self._tokenizer: Any = None
        self.last_tool_calls: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return self._model_id

    async def close(self) -> None:
        """No persistent connection to close — kept for interface parity."""
        return None

    # ── loading ──────────────────────────────────────────────────── #

    def _load_gguf(self) -> Any:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            from nixorb.hf import explain_import_error

            raise HuggingFaceLLMError(
                explain_import_error(exc, "llama_cpp", "GGUF models")
            ) from exc

        n_gpu_layers = -1  # offload everything; llama.cpp falls back on OOM
        try:
            if self._gguf_file:
                return Llama.from_pretrained(
                    repo_id=self._model_id,
                    filename=self._gguf_file,
                    n_ctx=self._n_ctx,
                    n_gpu_layers=n_gpu_layers,
                    verbose=False,
                )
            if Path(self._model_id).is_file():
                return Llama(
                    model_path=self._model_id,
                    n_ctx=self._n_ctx,
                    n_gpu_layers=n_gpu_layers,
                    verbose=False,
                )
            # A bare repo id with no filename: let llama-cpp-python pick a
            # default quant out of the repo (its own "*Q4_K_M*" heuristic).
            return Llama.from_pretrained(
                repo_id=self._model_id,
                filename="*.gguf",
                n_ctx=self._n_ctx,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )
        except Exception as exc:
            raise HuggingFaceLLMError(
                f"Could not load GGUF model '{self._model_id}'"
                f"{' / ' + self._gguf_file if self._gguf_file else ''}: "
                f"{self._describe_gguf_failure(exc)}"
            ) from exc

    @staticmethod
    def _describe_gguf_failure(exc: Exception) -> str:
        """llama.cpp says "Failed to load model from file" and nothing else.

        That one line covers a truncated download, a file that is not a
        GGUF at all, and a good GGUF whose architecture the bundled
        llama.cpp is too old to build — three problems with three
        different fixes. The file's own header says which.
        """
        import re

        match = re.search(r"Failed to load model from file:\s*(\S.*)", str(exc))
        if not match:
            return str(exc)

        from nixorb.llm.gguf_probe import explain_load_failure

        return explain_load_failure(match.group(1).strip(), exc)

    def _load_transformers(self) -> tuple[Any, Any]:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            # torch is imported here too, and it is deliberately not one of
            # this project's dependencies — so this branch blamed
            # transformers for a missing torch, and pointed at an extra
            # that would not have installed torch even if it existed.
            from nixorb.hf import explain_import_error

            raise HuggingFaceLLMError(
                explain_import_error(exc, "transformers", "The HuggingFace LLM backend")
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(self._model_id, token=self._token)
            # GTX 1080 is Pascal: fp16 works, bf16 does not.
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model: Any = AutoModelForCausalLM.from_pretrained(
                self._model_id,
                token=self._token,
                dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if not torch.cuda.is_available():
                model = model.to("cpu")
            return model, tokenizer
        except Exception as exc:
            raise HuggingFaceLLMError(
                f"Could not load HuggingFace model '{self._model_id}': {exc}"
            ) from exc

    def _apply_thinking(self, llama: Any) -> None:
        """Tell the model's chat template whether to think.

        llama-cpp-python has no argument for this, so a template's
        `enable_thinking` is left undefined. Some models then think without
        ever opening a <think> tag, and with only the closing one to go on
        the reasoning cannot be told from the answer until it has already
        been read aloud.
        """
        template = (getattr(llama, "metadata", None) or {}).get(
            "tokenizer.chat_template", ""
        )
        if "enable_thinking" not in template:
            return
        try:
            from llama_cpp import llama_chat_format

            vocab = llama._model
            eos, bos = llama.token_eos(), llama.token_bos()
            formatter = llama_chat_format.Jinja2ChatFormatter(
                template=template,
                eos_token=vocab.token_get_text(eos) if eos != -1 else "",
                bos_token=vocab.token_get_text(bos) if bos != -1 else "",
                stop_token_ids=[eos],
            )

            def render(**kwargs: Any) -> Any:
                result = formatter(**kwargs, enable_thinking=self._thinking)
                self._opens_in_thought = _ends_in_thought(result.prompt)
                return result

            llama.chat_handler = (
                llama_chat_format.chat_formatter_to_chat_completion_handler(render)
            )
        except Exception as exc:
            log.warning("LLM: cannot control this model's thinking (%s)", exc)

    def _fit_context(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> list[dict]:
        """Drop the oldest turns until the prompt leaves room to answer.

        llama.cpp refuses a prompt longer than its window, so without this
        a long enough conversation failed on every turn from then on.
        """
        def cost(message: dict) -> int:
            text = str(message.get("content") or "")
            if message.get("tool_calls"):
                text += json.dumps(message["tool_calls"])
            return count(text) + 8

        def count(text: str) -> int:
            return len(self._llama.tokenize(text.encode("utf-8"), add_bos=False))

        reserve = min(int(self._settings.llm_max_tokens), self._n_ctx // 2)
        budget = self._n_ctx - reserve - (count(json.dumps(tools)) if tools else 0)
        kept = list(messages)
        costs = [cost(m) for m in kept]
        first = 1 if kept and kept[0].get("role") == "system" else 0
        while sum(costs) > budget and len(kept) > first + 1:
            del kept[first], costs[first]
            # Templates expect the conversation to open with the user.
            while len(kept) > first + 1 and kept[first].get("role") != "user":
                del kept[first], costs[first]

        if sum(costs) > budget and kept:
            # One message too long by itself: keep its beginning and end.
            text = str(kept[-1].get("content") or "")
            share = (budget - sum(costs[:-1])) / costs[-1]
            # A little under: tokens are not spread evenly over the text.
            room = max(200, int(len(text) * share * 0.95))
            kept[-1] = {
                **kept[-1],
                "content": f"{text[: room // 2]}\n[…]\n{text[-(room // 2):]}",
            }
        if len(kept) < len(messages):
            log.info(
                "LLM: dropped the %d oldest message(s) to fit %d tokens",
                len(messages) - len(kept), self._n_ctx,
            )
        return kept

    async def preload(
        self, messages: list[dict] | None = None, tools: list[dict] | None = None
    ) -> None:
        """Download and load the model now, rather than on the first question.

        Given the system prompt, also read it in. llama.cpp keeps what it has
        already processed, and on a CPU a long prompt is most of the wait
        before the first word.
        """
        await asyncio.to_thread(self._ensure_loaded)
        if self._use_gguf and messages:
            await asyncio.to_thread(self._warm_up, *self._prepare(messages, tools))

    def _warm_up(
        self, prompt_messages: list[dict], tools: list[dict] | None
    ) -> None:
        probe = [*prompt_messages, {"role": "user", "content": "Hi"}]
        try:
            with self._generate_lock:
                self._llama.create_chat_completion(
                    messages=self._fit_context(probe, tools), tools=tools,
                    max_tokens=1,
                )
        except Exception as exc:
            log.debug("LLM: warm-up failed (%s)", exc)

    def _ensure_loaded(self) -> None:
        # A question can arrive while the startup preload is still running.
        with self._load_lock:
            self._load_once()

    def _load_once(self) -> None:
        if self._use_gguf:
            if self._llama is None:
                log.info("LLM: loading GGUF model '%s'", self._model_id)
                llama = self._load_gguf()
                self._apply_thinking(llama)
                self._llama = llama
                log.info("LLM: GGUF model loaded")
        else:
            if self._hf_model is None:
                log.info("LLM: loading HuggingFace model '%s'", self._model_id)
                self._hf_model, self._tokenizer = self._load_transformers()
                log.info("LLM: HuggingFace model loaded")

    # ── health ───────────────────────────────────────────────────── #

    async def health_check(self) -> dict[str, Any]:
        """Best-effort load check. Never raises — loading a multi-GB model
        just to answer "is this configured right" would defeat the point of
        a health check, so this only validates that the repo/path exists
        and the required library is importable, not that the full model
        loads cleanly (that happens lazily on first use).
        """
        try:
            if self._use_gguf:
                try:
                    import llama_cpp  # noqa: F401
                except ImportError:
                    return {
                        "ok": False,
                        "error": "llama-cpp-python is not installed. Install "
                                 "with: pip install 'nixorb[llama_cpp]'",
                        "models": [],
                    }
            else:
                try:
                    import transformers  # noqa: F401
                except ImportError as exc:
                    from nixorb.hf import explain_import_error

                    return {
                        "ok": False,
                        "error": explain_import_error(
                            exc, "transformers", "The HuggingFace LLM backend"
                        ),
                        "models": [],
                    }
                if not Path(self._model_id).exists():
                    from huggingface_hub import HfApi
                    from huggingface_hub.utils import HfHubHTTPError
                    try:
                        HfApi().model_info(self._model_id, token=self._token)
                    except HfHubHTTPError as exc:
                        return {
                            "ok": False,
                            "error": f"HuggingFace model '{self._model_id}' "
                                     f"not found or not accessible: {exc}",
                            "models": [],
                        }
                    except Exception:
                        # Offline / no network — don't block startup on this.
                        pass
            return {"ok": True, "error": "", "models": [self._model_id]}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "models": []}

    # ── prompt / tool-call plumbing ─────────────────────────────────── #

    def _takes_tools(self) -> bool:
        """Does the model's own chat template know about tools?"""
        if self._use_gguf:
            metadata = getattr(self._llama, "metadata", None) or {}
            template: Any = metadata.get("tokenizer.chat_template", "")
        else:
            template = getattr(self._tokenizer, "chat_template", "")
        # Word-bounded: every template mentions something like "tool_call".
        return bool(re.search(r"\btools\b", str(template or "")))

    def _prepare(
        self, messages: list[dict], tools: list[dict] | None
    ) -> tuple[list[dict], list[dict] | None]:
        """The messages to render, and the tools for the template, if it can.

        A model answers best in the format it was trained on, and its
        template is what describes that. Only a template without tools gets
        them spelled out in the system prompt.
        """
        if self._takes_tools():
            return messages, tools or None
        return self._build_prompt_messages(messages, tools), None

    def _build_prompt_messages(
        self, messages: list[dict], tools: list[dict] | None
    ) -> list[dict]:
        """Spell tools and their results out as ordinary conversation."""
        out: list[dict] = []
        for message in messages:
            if message.get("role") == "tool":
                out.append({
                    "role": "user",
                    "content": f"Result of {message.get('name', 'the tool')}:\n"
                               f"{message.get('content', '')}",
                })
            elif message.get("tool_calls"):
                written = "\n".join(
                    f"{_TOOL_OPEN}{json.dumps(call.get('function', call))}{_TOOL_CLOSE}"
                    for call in message["tool_calls"]
                )
                text = f"{message.get('content') or ''}\n{written}".strip()
                out.append({"role": "assistant", "content": text})
            else:
                out.append(message)

        if not tools:
            return out
        tool_list = "\n".join(
            f"- {t.get('function', t).get('name', '?')}: "
            f"{t.get('function', t).get('description', '')} "
            f"Arguments: {json.dumps(t.get('function', t).get('parameters', {}))}"
            for t in tools
        )
        extra = _TOOL_FALLBACK_INSTRUCTIONS.format(tool_list=tool_list)
        if out and out[0].get("role") == "system":
            out[0] = {**out[0], "content": out[0]["content"] + extra}
        else:
            out.insert(0, {"role": "system", "content": extra.strip()})
        return out

    def _extract_tool_calls(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """Strip <tool_call> tags out of the visible text, parse them out."""
        calls: list[dict[str, Any]] = []

        def _pull(match: re.Match) -> str:
            call = _parse_tool_call(match.group(1))
            if call is None:
                log.warning("LLM: unreadable tool call: %r", match.group(1)[:200])
            else:
                calls.append(call)
            return ""

        # No .strip() here. This runs on every streamed token, and llama.cpp
        # emits them with their leading space attached (" the", " quick").
        # Stripping each one ran the whole answer together —
        # "Iamthinkingaboutthis" — and dropped space-only tokens entirely,
        # because "" is falsy at the call site.
        cleaned = _TOOL_CALL_RE.sub(_pull, text)
        return cleaned, calls

    # ── generation ───────────────────────────────────────────────── #

    def _gguf_token_worker(
        self, prompt_messages: list[dict], out_q: queue.Queue,
        tools: list[dict] | None = None,
    ) -> None:
        try:
            with self._generate_lock:
                self._opens_in_thought = False
                chunks = self._llama.create_chat_completion(
                    messages=self._fit_context(prompt_messages, tools),
                    tools=tools,
                    max_tokens=int(self._settings.llm_max_tokens),
                    temperature=float(self._settings.llm_temperature),
                    stream=True,
                )
                if self._opens_in_thought:
                    out_q.put(_THINK_OPEN)
                for chunk in chunks:
                    delta = chunk["choices"][0].get("delta", {})
                    piece = delta.get("content")
                    if piece:
                        out_q.put(piece)
        except Exception as exc:
            out_q.put(exc)
        finally:
            out_q.put(_SENTINEL)

    def _transformers_token_worker(
        self, prompt_messages: list[dict], out_q: queue.Queue,
        tools: list[dict] | None = None,
    ) -> None:
        try:
            from transformers import TextIteratorStreamer

            try:
                prompt = self._tokenizer.apply_chat_template(
                    prompt_messages, add_generation_prompt=True, tokenize=False,
                    enable_thinking=self._thinking, tools=tools,
                )
            except Exception:
                prompt = "\n".join(
                    f"{m.get('role', 'user')}: {m.get('content', '')}"
                    for m in prompt_messages
                ) + "\nassistant:"

            if _ends_in_thought(prompt):
                out_q.put(_THINK_OPEN)

            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._hf_model.device)
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=int(self._settings.llm_max_tokens),
                temperature=max(float(self._settings.llm_temperature), 0.01),
                do_sample=float(self._settings.llm_temperature) > 0,
            )
            gen_thread = threading.Thread(
                target=self._hf_model.generate, kwargs=gen_kwargs, daemon=True
            )
            gen_thread.start()
            for piece in streamer:
                if piece:
                    out_q.put(piece)
            gen_thread.join()
        except Exception as exc:
            out_q.put(exc)
        finally:
            out_q.put(_SENTINEL)

    async def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        self.last_tool_calls = []

        await loop.run_in_executor(None, self._ensure_loaded)

        await bus.emit(
            Event.LLM_START, data={"model": self._model_id},
            source="HuggingFaceLLMBackend", priority=3,
        )

        prompt_messages, native_tools = self._prepare(messages, tools)
        out_q: queue.Queue = queue.Queue()
        worker = self._gguf_token_worker if self._use_gguf else self._transformers_token_worker
        threading.Thread(target=worker, args=(prompt_messages, out_q, native_tools), daemon=True).start()

        # Buffer text until a <tool_call> block (if any) is complete, rather
        # than streaming raw JSON tags to the UI/TTS mid-generation.
        pending = ""
        while True:
            item = await loop.run_in_executor(None, out_q.get)
            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                raise HuggingFaceLLMError(str(item)) from item

            pending += item
            # Hold back an open tag until it closes, and anything that
            # might yet turn into one: it can arrive a piece at a time.
            keep = _unfinished_tag(pending)
            ready, pending = pending[:keep], pending[keep:]
            cleaned, calls = self._extract_tool_calls(ready)
            self.last_tool_calls.extend(calls)
            if cleaned:
                await bus.emit(
                    Event.LLM_CHUNK, data={"chunk": cleaned},
                    source="HuggingFaceLLMBackend", priority=3,
                )
                yield cleaned

        # Some models stop right after the arguments, without closing the tag.
        if pending.startswith(_TOOL_OPEN):
            pending += _TOOL_CLOSE
        cleaned, calls = self._extract_tool_calls(pending)
        self.last_tool_calls.extend(calls)
        if cleaned:
            yield cleaned

        await bus.emit(
            Event.LLM_DONE, data={"model": self._model_id},
            source="HuggingFaceLLMBackend", priority=3,
        )

    async def generate(self, messages: list[dict]) -> str:
        chunks: list[str] = []
        async for chunk in self.stream(messages):
            chunks.append(chunk)
        return "".join(chunks)
