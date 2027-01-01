"""NixOrb CLI — command-line interface.

Usage:
    nixorb start              Launch the GUI orb
    nixorb start --headless   Daemon mode (no Qt)
    nixorb trigger            Activate the running orb (for KDE shortcuts)
    nixorb quit               Shut down the running orb
    nixorb ask "query"        One-shot text query
    nixorb tts "text"         Speak text
    nixorb status             Show system status
    nixorb config             Open config in editor
    nixorb config --gui       Open the graphical settings window
    nixorb check              Check dependencies
    nixorb version            Show version
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
from typing import Any

import typer

import nixorb
from nixorb.settings import Settings

app = typer.Typer(
    name="nixorb",
    help="NixOrb — AI assistant for Arch Linux + KDE Plasma 6",
    no_args_is_help=True,
)

log = logging.getLogger(__name__)


@app.command()
def start(
    headless: bool = typer.Option(False, "--headless", help="Run without GUI"),
) -> None:
    """Start NixOrb."""
    if headless:
        typer.echo("Headless mode not yet implemented — use GUI mode")
        raise typer.Exit(1)

    from nixorb.main import main

    raise typer.Exit(main() or 0)


def _control(command: str, success: str) -> None:
    """Send one command to the running instance, or explain why we can't."""
    from nixorb.core.ipc import send

    try:
        reply = send(command)
    except ConnectionError:
        typer.echo(
            "NixOrb is not running — start it with:  nixorb start", err=True
        )
        raise typer.Exit(1) from None

    if reply.startswith("ok"):
        typer.echo(success)
    else:
        typer.echo(f"❌ {reply}", err=True)
        raise typer.Exit(1)


@app.command()
def trigger() -> None:
    """Activate the running orb (bind this to a KDE global shortcut)."""
    _control("trigger", "🔔 NixOrb activated")


@app.command()
def quit() -> None:  # noqa: A001 — this is the user-facing command name
    """Ask the running NixOrb to shut down."""
    _control("quit", "👋 NixOrb shutting down")


@app.command()
def ask(
    query: str = typer.Argument(..., help="Text query to send to the AI"),
) -> None:
    """Send a one-shot query to the AI."""

    async def _ask() -> None:
        settings = Settings.load()
        from nixorb.llm.factory import create_llm

        llm = create_llm(settings)
        messages = [
            {"role": "system", "content": settings.llm_system_prompt},
            {"role": "user", "content": query},
        ]

        try:
            health = await llm.health_check()
            if not health["ok"]:
                typer.echo(f"❌ {health['error']}", err=True)
                if settings.llm_backend == "ollama":
                    typer.echo(
                        f"   Try: ollama pull {settings.llm_model}", err=True
                    )
                raise typer.Exit(1)

            typer.echo(f"🤔 Querying {settings.llm_backend}/{llm.model}…")
            response = await llm.generate(messages)
            typer.echo(f"\n🤖 {response}")
        except typer.Exit:
            raise
        except Exception as exc:
            typer.echo(f"❌ Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        finally:
            await llm.close()

    asyncio.run(_ask())


@app.command()
def tts(
    text: str = typer.Argument(..., help="Text to speak"),
) -> None:
    """Speak text using TTS."""

    async def _speak() -> None:
        settings = Settings.load()
        from nixorb.tts.failover import FailoverTTS

        tts_engine = FailoverTTS(settings)
        typer.echo(f"🔊 Speaking: {text}")
        await tts_engine.speak(text)
        if tts_engine.last_error:
            typer.echo(f"❌ {tts_engine.last_error}", err=True)
            raise typer.Exit(1)

    asyncio.run(_speak())


@app.command()
def status() -> None:
    """Show NixOrb system status."""
    settings = Settings.load()

    typer.echo("═" * 50)
    typer.echo(f"  NixOrb {nixorb.__version__}")
    typer.echo("═" * 50)

    from nixorb.core.ipc import is_running, socket_path

    typer.echo("\n🌐 Orb:")
    if is_running():
        typer.echo(f"  ✅ Running (control socket: {socket_path()})")
        typer.echo("     Activate with: nixorb trigger")
    else:
        typer.echo("  ⭘ Not running — start it with: nixorb start")

    # ── Models ──
    typer.echo("\n🤖 Language model:")
    typer.echo(f"  Backend: {settings.llm_backend}")

    async def _probe() -> tuple[dict, str]:
        from nixorb.llm.factory import create_llm

        llm = create_llm(settings)
        try:
            return await llm.health_check(), llm.model
        finally:
            await llm.close()

    health, llm_model = asyncio.run(_probe())
    typer.echo(f"  Model: {llm_model}")
    if settings.llm_backend == "ollama":
        typer.echo(f"  Host: {settings.ollama_host}")
    if health["ok"]:
        typer.echo(f"  ✅ Reachable, '{llm_model}' available")
    else:
        typer.echo(f"  ❌ {health['error']}")

    typer.echo("\n🎙 Speech recognition:")
    from nixorb.asr.factory import create_asr

    asr = create_asr(settings)
    typer.echo(f"  Backend: {asr.name}")
    typer.echo(f"  Model: {settings.asr_model}")
    typer.echo(f"  Language: {settings.asr_language or 'auto'}")
    if asr.supports_streaming:
        from nixorb.asr.nemotron_asr import LOOKAHEAD_LATENCY_MS

        lookahead = settings.asr_nemotron_lookahead
        latency = LOOKAHEAD_LATENCY_MS.get(lookahead, "?")
        typer.echo(
            f"  Streaming: {'on' if settings.asr_streaming else 'off'} "
            f"(lookahead {lookahead} ≈ {latency}ms)"
        )

    typer.echo("\n🔊 Speech synthesis:")
    typer.echo(f"  Backend: {settings.tts_backend}")
    if settings.tts_backend == "huggingface":
        typer.echo(f"  Model: {settings.tts_hf_repo}")
    else:
        typer.echo(f"  Voice: {settings.tts_voice}")

    # Check dependencies
    typer.echo("\n📦 Dependencies:")
    deps = {
        "piper-tts": "TTS engine (AUR: piper-tts)",
        "wl-paste": "Clipboard (Wayland)",
        "grim": "Screenshot",
        "espeak-ng": "TTS fallback",
        "bwrap": "Sandbox",
        "ollama": "AI backend",
    }
    for dep, desc in deps.items():
        found = "✅" if shutil.which(dep) else "❌"
        typer.echo(f"  {found} {dep} — {desc}")

    # Silent when the environment is healthy; `nixorb check` always reports.
    from nixorb import envcheck

    trouble = envcheck.problems()
    if trouble:
        typer.echo("\n🐍 Python environment:")
        for line in trouble:
            typer.echo(f"  {line}")

    # VRAM
    typer.echo("\n🎮 GPU:")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader"],
            timeout=2,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        name, free, total = [x.strip() for x in out.split(",")]
        typer.echo(f"  {name}")
        typer.echo(f"  VRAM: {free} / {total} MB free")
    except Exception:
        typer.echo("  (No NVIDIA GPU detected)")

    typer.echo("")


@app.command()
def config(
    gui: bool = typer.Option(
        False, "--gui", "-g", help="Open the graphical settings window instead of a text editor."
    ),
) -> None:
    """Open NixOrb configuration in default editor (or --gui for a graphical dialog)."""
    # settings.config_path(), not a second hardcoded copy: with
    # NIXORB_CONFIG set this used to open a file NixOrb never reads, so
    # every edit made here was discarded.
    from nixorb.settings import config_path as _resolve_config_path

    config_path = _resolve_config_path()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        Settings().save()

    if gui:
        from PySide6.QtWidgets import QApplication

        from nixorb.settings import Settings as _Settings
        from nixorb.ui.settings_window import SettingsWindow

        # Held for the duration of .exec() — required to keep the QApplication alive.
        _app = QApplication.instance() or QApplication([])
        window = SettingsWindow(_Settings.load())
        window.exec()
        return

    editor = shutil.which("nano") or shutil.which("vim") or shutil.which("vi")
    if editor:
        subprocess.call([editor, str(config_path)])
    else:
        typer.echo(f"Config file: {config_path}")


@app.command()
def check() -> None:
    """Check system dependencies and the Python environment."""
    from nixorb import envcheck

    typer.echo("Python environment:")
    for line in envcheck.full_report():
        typer.echo(line)

    typer.echo("")
    required = ["python", "pip"]
    recommended = [
        "wl-paste", "wl-copy", "grim", "espeak-ng",
        "bwrap", "ollama", "nvidia-smi",
    ]

    typer.echo("Required:")
    for dep in required:
        found = shutil.which(dep)
        typer.echo(f"  {'✅' if found else '❌'} {dep}")

    typer.echo("\nRecommended:")

    # Piper needs its own lookup: the AUR package installs `piper-tts`, and
    # a bare `piper` on Arch is the gaming-mouse tool, not a speech engine.
    from nixorb.tts.piper_tts import find_piper_binary

    piper = find_piper_binary()
    typer.echo(
        f"  {'✅' if piper else '❌'} piper-tts"
        + (f" ({piper})" if piper else "  — install with: yay -S piper-tts")
    )

    for dep in recommended:
        found = shutil.which(dep)
        typer.echo(f"  {'✅' if found else '❌'} {dep}")


@app.command()
def doctor() -> None:
    """Try every stage for real — speak, hear, think — and say what fails."""
    settings = Settings.load()

    async def _examine() -> int:
        from nixorb.doctor import examine

        typer.echo("Trying each stage. A first run may download models.\n")
        failures = 0
        async for finding in examine(settings):
            failures += not finding.ok
            typer.echo(f"{'✅' if finding.ok else '❌'} {finding.stage}: {finding.detail}")
            if finding.fix:
                typer.echo(f"   → {finding.fix}")
        return failures

    failures = asyncio.run(_examine())
    if failures:
        typer.echo(f"\n{failures} stage(s) need attention.")
        raise typer.Exit(1)
    typer.echo("\nEverything works. Start it with:  nixorb start")


@app.command()
def setup(
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Write the config without asking."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", "-n", help="Show the plan and change nothing."
    ),
) -> None:
    """Look at this machine and configure NixOrb to suit it.

    The shipped defaults aim high. This picks what will actually run
    here — and says what to install to do better.
    """
    from nixorb.setup_wizard import apply_plan, build_plan

    settings = Settings.load()
    typer.echo("Looking at this machine…\n")
    plan = build_plan(settings)
    machine = plan.machine
    assert machine is not None

    typer.echo("This machine:")
    typer.echo(f"  Python {machine.python}   RAM {machine.ram_gb or '?'} GB"
               f"   free disk {machine.disk_free_gb or '?'} GB")
    if machine.has_gpu:
        typer.echo(
            f"  GPU: {machine.gpu_name}, {machine.vram_gb} GB"
            + ("" if machine.torch_cuda else "  (torch cannot use it)")
        )
    else:
        typer.echo("  GPU: none detected — everything will run on the CPU")

    present = [
        name for name, value in (
            (f"torch {machine.torch}", machine.torch),
            (f"transformers {machine.transformers}", machine.transformers),
            (f"faster-whisper {machine.faster_whisper}", machine.faster_whisper),
            (f"llama-cpp-python {machine.llama_cpp}", machine.llama_cpp),
            (f"hypernix {machine.hypernix}", machine.hypernix),
            ("piper-tts", machine.piper_binary),
            ("espeak-ng", machine.espeak),
            ("ollama (running)", machine.ollama_reachable),
        ) if value
    ]
    typer.echo("  Installed: " + (", ".join(present) if present else "nothing relevant"))

    typer.echo("\nWhat NixOrb will use:")
    width = max((len(c.key) for c in plan.choices), default=0)
    for choice in plan.choices:
        typer.echo(f"  {choice.key:<{width}} = {choice.value!r}")
        typer.echo(f"  {'':<{width}}   {choice.why}")

    if plan.warnings:
        typer.echo("\nWorth knowing:")
        for warning in plan.warnings:
            typer.echo(f"  ⚠  {warning}")

    if dry_run:
        typer.echo("\n(--dry-run: nothing was written)")
        return

    if not yes:
        typer.echo("")
        if not typer.confirm(f"Write this to {config_file()}?", default=True):
            typer.echo("Nothing written.")
            raise typer.Exit(1)

    apply_plan(plan, settings).save()
    typer.echo(f"\n✅ Written to {config_file()}")
    typer.echo("   Start it with:  nixorb start")
    typer.echo("   Test it with:   nixorb doctor")


def config_file() -> Any:
    from nixorb.settings import config_path

    return config_path()


@app.command()
def models(
    search: str = typer.Argument("", help="Only show models matching this."),
    remote: bool = typer.Option(
        False, "--remote", "-r", help="List what the configured T1 API serves."
    ),
    every: bool = typer.Option(
        False, "--all", "-a", help="The full catalogue, not just the curated list."
    ),
) -> None:
    """List the models you can name in `llm_model`."""
    settings = Settings.load()

    if remote:
        base_url = str(getattr(settings, "t1_base_url", "") or "")
        if not base_url:
            typer.echo("No T1 API configured — set t1_base_url in your config.")
            raise typer.Exit(1)

        from nixorb.llm.t1_backend import T1Backend

        health = asyncio.run(T1Backend(settings).health_check())
        if not health["ok"]:
            typer.echo(f"❌ {health['error']}")
            raise typer.Exit(1)
        names = [m for m in health["models"] if not search or search.lower() in m.lower()]
        typer.echo(f"{len(names)} model(s) on {base_url}:")
        for name in sorted(names):
            typer.echo(f"  {name}")
        return

    from nixorb.utils.hypernix_client import INSTALL_HINT, HypernixClient

    client = HypernixClient(settings)
    if not client.is_available():
        typer.echo(f"The model catalogue needs hypernix — {INSTALL_HINT}")
        raise typer.Exit(1)

    # The curated list first: 44 entries with a human label, rather than
    # 115 rows nobody should pick from blind. --all shows everything.
    curated = client.curated_models(contains=search or None, local_only=not every)
    if curated and not every:
        width = max(len(row["short"]) for row in curated)
        typer.echo(
            f"{len(curated)} curated model(s) — use either column in llm_model"
            "   (--all for the full catalogue):"
        )
        family = ""
        for row in sorted(curated, key=lambda r: (r["family"], r["short"])):
            if row["family"] != family:
                family = row["family"]
                typer.echo(f"\n  {family}")
            badge = f"{row['badge']} " if row["badge"] else "  "
            typer.echo(f"    {badge}{row['short']:<{width}}  {row['repo_id']}")
            if row["label"]:
                typer.echo(f"      {'':<{width}}  {row['label']}")
        return

    rows = client.list_models(contains=search or None)
    if not rows:
        typer.echo(f"No models matching {search!r}." if search else "No models found.")
        return

    width = max(len(name) for name, _, _ in rows)
    typer.echo(f"{len(rows)} model(s) — use either column in llm_model:")
    for name, repo_id, notes in sorted(rows):
        typer.echo(f"  {name:<{width}}  {repo_id}")
        if notes and search:
            typer.echo(f"  {'':<{width}}  {notes}")


@app.command()
def version() -> None:
    """Show NixOrb version."""
    typer.echo(f"NixOrb {nixorb.__version__}")


if __name__ == "__main__":
    app()
