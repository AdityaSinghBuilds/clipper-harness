"""Clipper CLI: deterministic media commands + OpenCode-style interactive terminal."""

from __future__ import annotations

import asyncio
import json
import webbrowser
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import PathCompleter, WordCompleter, merge_completers
from rich.console import Console
from rich.table import Table

from clipper.bootstrap import resolve_ffmpeg_bin
from clipper.config import get_settings
from clipper.diagnostics import run_debug_checks
from clipper.router import ClipperModelRouter
from clipper.session import CLISession
from clipper.tools import tool_generate_voice, tool_shell, tool_transcribe_words, tool_vision_inspect

app = typer.Typer(
    name="clipper",
    help="Deterministic media CLI & OpenCode-style interactive terminal.",
    invoke_without_command=True,
    no_args_is_help=False,
)
console = Console()

MODEL_CHOICES = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "groq/openai/gpt-oss-120b",
]


async def _interactive_loop() -> None:
    session = CLISession(cwd=Path.cwd(), console=console)
    cmd_completer = WordCompleter(["/model", "/skills", "/clear", "/exit"], ignore_case=True)
    prompt_sess: PromptSession[str] = PromptSession(
        completer=merge_completers([cmd_completer, PathCompleter(expanduser=True)])
    )

    console.print(f"[bold]clipper[/bold] [dim]· {session.cwd}[/dim]")
    console.print("[dim]/model  /skills  /clear  /exit[/dim]\n")

    while True:
        try:
            user_input = await prompt_sess.prompt_async("> ")
        except (EOFError, KeyboardInterrupt):
            break

        text = user_input.strip()
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            break
        if text == "/clear":
            session.reset()
            console.print("[dim]Cleared.[/dim]")
            continue
        if text == "/skills":
            skills_dir = get_settings().skills_dir
            for f in sorted(skills_dir.glob("*.md")) if skills_dir.exists() else []:
                console.print(f"  [cyan]{f.name}[/cyan]")
            continue
        if text.startswith("/model"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                chosen = parts[1].strip()
            else:
                for idx, m in enumerate(MODEL_CHOICES, 1):
                    console.print(f"  {idx}. {m}")
                pick = (await prompt_sess.prompt_async("model> ")).strip()
                chosen = MODEL_CHOICES[int(pick) - 1] if pick.isdigit() and 1 <= int(pick) <= len(MODEL_CHOICES) else pick
            if chosen:
                session.set_model(chosen)
                console.print(f"[dim]Model -> {chosen}[/dim]")
            continue

        try:
            await session.run(text)
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")


@app.callback()
def main(ctx: typer.Context) -> None:
    """Launch interactive terminal CLI when invoked without a subcommand."""
    if ctx.invoked_subcommand is None:
        asyncio.run(_interactive_loop())


@app.command()
def run(instruction: str = typer.Argument(..., help="One-shot instruction in the current directory.")) -> None:
    """Run a single instruction and exit."""
    asyncio.run(CLISession(cwd=Path.cwd(), console=console).run(instruction))


@app.command()
def download(
    url_or_query: str = typer.Argument(..., help="Direct URL or search query."),
    audio_only: bool = typer.Option(False, "--audio-only", "-a", help="Extract MP3 audio only."),
    out_dir: str = typer.Option(".", "--out", "-o", help="Output directory."),
) -> None:
    """Download video or audio via yt-dlp (deterministic, no AI)."""
    target = url_or_query if url_or_query.startswith(("http://", "https://", "ytsearch")) else f"ytsearch1:{url_or_query}"
    tmpl = str(Path(out_dir) / "%(title).60s [%(id)s].%(ext)s")
    if audio_only:
        cmd = f'yt-dlp --no-playlist -x --audio-format mp3 --audio-quality 0 -o "{tmpl}" "{target}"'
    else:
        cmd = f'yt-dlp --no-playlist -f "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best" --merge-output-format mp4 -o "{tmpl}" "{target}"'
    res = asyncio.run(tool_shell(cmd, timeout_sec=180))
    if res["stdout"]:
        console.print(res["stdout"])
    if res["exit_code"] != 0:
        console.print(f"[red]{res['stderr']}[/red]")
        raise typer.Exit(code=res["exit_code"])


@app.command()
def crop(
    input_video: str = typer.Argument(..., help="Input video file."),
    start: float = typer.Option(0.0, "--start", "-s", help="Start time in seconds."),
    duration: float = typer.Option(30.0, "--duration", "-d", help="Duration in seconds."),
    out: str = typer.Option("clip_9x16.mp4", "--out", "-o", help="Output MP4 path."),
    mute: bool = typer.Option(True, "--mute/--keep-audio", help="Strip original audio."),
) -> None:
    """Trim and full-bleed 9:16 (1080x1920) crop a video via FFmpeg."""
    ff = resolve_ffmpeg_bin() or "ffmpeg"
    audio_flag = "-an" if mute else "-c:a aac -b:a 192k"
    cmd = (
        f'"{ff}" -nostdin -y -ss {start} -t {duration} -i "{input_video}" '
        f'-vf "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30" '
        f'-c:v libx264 -preset fast -crf 19 -pix_fmt yuv420p {audio_flag} "{out}"'
    )
    res = asyncio.run(tool_shell(cmd))
    if res["exit_code"] != 0:
        console.print(f"[red]{res['stderr']}[/red]")
        raise typer.Exit(code=res["exit_code"])
    console.print(f"[green]✓[/green] {out}")


@app.command()
def mix(
    video: str = typer.Argument(..., help="Input video file."),
    audio: str = typer.Argument(..., help="Input audio/music file."),
    audio_start: float = typer.Option(0.0, "--audio-start", help="Audio start offset in seconds."),
    out: str = typer.Option("final.mp4", "--out", "-o", help="Output MP4 path."),
) -> None:
    """Replace video audio with a loudness-normalized audio track via FFmpeg."""
    ff = resolve_ffmpeg_bin() or "ffmpeg"
    cmd = (
        f'"{ff}" -nostdin -y -i "{video}" -ss {audio_start} -i "{audio}" '
        f'-map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k '
        f'-af "loudnorm=I=-14:TP=-1.5:LRA=11" -shortest "{out}"'
    )
    res = asyncio.run(tool_shell(cmd))
    if res["exit_code"] != 0:
        console.print(f"[red]{res['stderr']}[/red]")
        raise typer.Exit(code=res["exit_code"])
    console.print(f"[green]✓[/green] {out}")


@app.command()
def voice(
    text: str = typer.Argument(..., help="Text to synthesize."),
    voice_name: str = typer.Option("troy", "--voice", "-v", help="Voice name."),
    out: str = typer.Option("voice.wav", "--out", "-o", help="Output WAV path."),
) -> None:
    """Generate expressive TTS audio (Orpheus / edge-tts)."""
    msg = asyncio.run(tool_generate_voice(text=text, voice=voice_name, output_wav=out))
    console.print(f"[green]✓[/green] {msg}")


@app.command()
def transcribe(audio_path: str = typer.Argument(..., help="Audio file to transcribe.")) -> None:
    """Transcribe word-level timestamps via Groq Whisper."""
    words = asyncio.run(tool_transcribe_words(audio_path))
    console.print_json(json.dumps(words))


@app.command()
def vision(
    media_path: str = typer.Argument(..., help="Video, PDF, or image path."),
    question: str = typer.Argument(..., help="Question to ask Nemotron-VL."),
) -> None:
    """Inspect a video/PDF/image with Nemotron-VL."""
    ans = asyncio.run(tool_vision_inspect(media_path, question, router=ClipperModelRouter()))
    console.print(ans)


@app.command()
def keys(port: int = typer.Option(8765, "--port", help="Localhost port for the minimal 3-key setup.")) -> None:
    """Serve the minimal 3-key localhost setup page (GROQ, GEMINI, NVIDIA)."""
    url = f"http://127.0.0.1:{port}"
    console.print(f"[bold]clipper keys[/bold] -> {url}")
    webbrowser.open(url)
    uvicorn.run("clipper.web.app:app", host="127.0.0.1", port=port, log_level="warning")


@app.command()
def debug() -> None:
    """Verify ffmpeg, ffprobe, yt-dlp, chromium, and ping Groq, Gemini, and NVIDIA NIM."""
    checks = asyncio.run(run_debug_checks())
    table = Table(title="clipper debug")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details", style="dim")

    all_ok = True
    for c in checks:
        ok = bool(c["ok"])
        if not ok:
            all_ok = False
        badge = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        table.add_row(c["name"], badge, str(c["detail"]))

    console.print(table)
    raise typer.Exit(code=0 if all_ok else 1)


if __name__ == "__main__":
    app()
