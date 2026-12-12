"""Universal atomic tools for the clipper CLI agent harness."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

from clipper.bootstrap import resolve_ffmpeg_bin
from clipper.config import get_settings
from clipper.router import ClipperModelRouter

MAX_OUTPUT_CHARS = 3000
ORPHEUS_MAX_CHARS = 180


def _compact_tail(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"...[truncated {len(text) - limit} chars]...\n" + text[-limit:]


def _ensure_ffmpeg_on_env() -> dict[str, str]:
    env = os.environ.copy()
    ff_bin = resolve_ffmpeg_bin()
    if ff_bin:
        ff_path = Path(ff_bin)
        shim_dir = Path.home() / ".clipper" / "bin"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_exe = shim_dir / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
        if ff_path.name.lower() not in {"ffmpeg", "ffmpeg.exe"} and not shim_exe.exists():
            shutil.copy2(ff_path, shim_exe)
        extra_dirs = [str(shim_dir), str(ff_path.parent)]
        env["PATH"] = os.pathsep.join(extra_dirs) + os.pathsep + env.get("PATH", "")
    return env


def _resolve_path(path_str: str, cwd: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (cwd / p).resolve()


async def tool_shell(command: str, timeout_sec: int = 120, cwd: Optional[Path] = None) -> dict[str, Any]:
    """Execute any terminal command inside the active working directory."""
    work_dir = cwd or Path.cwd()
    env = _ensure_ffmpeg_on_env()

    def _run() -> dict[str, Any]:
        try:
            res = subprocess.run(
                command,
                shell=True,
                cwd=str(work_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(5, int(timeout_sec)),
            )
            return {
                "exit_code": res.returncode,
                "stdout": _compact_tail(res.stdout or ""),
                "stderr": _compact_tail(res.stderr or ""),
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "exit_code": -1,
                "stdout": _compact_tail((exc.stdout or "") if isinstance(exc.stdout, str) else ""),
                "stderr": f"Command timed out after {timeout_sec}s",
            }

    return await asyncio.to_thread(_run)


def tool_list_files(path: str = ".", cwd: Optional[Path] = None) -> list[str]:
    """List files and sizes in the workspace or a specified directory."""
    target = _resolve_path(path, cwd or Path.cwd())
    if not target.exists():
        raise FileNotFoundError(f"Directory not found: {target}")
    if target.is_file():
        return [f"{target.name} ({target.stat().st_size} bytes)"]

    entries: list[str] = []
    for p in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if p.name.startswith(".") and p.name not in {".env"}:
            continue
        if p.is_dir():
            entries.append(f"{p.name}/")
        else:
            sz = p.stat().st_size
            human = f"{sz / 1048576:.1f} MB" if sz >= 1048576 else (f"{sz / 1024:.1f} KB" if sz >= 1024 else f"{sz} B")
            entries.append(f"{p.name} ({human})")
    return entries[:200]


def tool_read_file(
    path: str,
    cwd: Optional[Path] = None,
    start_line: int = 0,
    end_line: int = 0,
) -> str:
    """Read text, JSON, Markdown skills (with optional line ranges), or extract text & hyperlinks from a PDF."""
    target = _resolve_path(path, cwd or Path.cwd())
    if not target.exists() and not Path(path).is_absolute() and path.lower().endswith(".md"):
        cand = get_settings().skills_dir / Path(path).name
        if cand.exists():
            target = cand
    if not target.exists():
        raise FileNotFoundError(f"File not found: {target}")

    ext = target.suffix.lower()
    if ext == ".pdf":
        import fitz

        doc = fitz.open(str(target))
        pages: list[str] = []
        links: list[str] = []
        for idx, page in enumerate(doc):
            pages.append(f"--- Page {idx + 1} ---\n{page.get_text('text')}")
            for lk in page.get_links():
                uri = lk.get("uri")
                if uri and uri not in links:
                    links.append(uri)
        body = "\n".join(pages)
        if links:
            body += "\n\n--- Extracted Hyperlinks ---\n" + "\n".join(links)
        return _compact_tail(body, 12000)

    raw = target.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = raw.split("\n")
    total = len(lines)
    s_line = start_line if start_line and start_line > 0 else 1
    e_line = end_line if end_line and 0 < end_line <= total else total
    if s_line > total:
        return f"[Lines 0/0 of {total}]"
    out_lines = [f"[Lines {s_line}-{e_line} of {total} in {target.name}]"]
    total_chars = len(out_lines[0])
    for i in range(s_line, e_line + 1):
        entry = f"{i}: {lines[i - 1]}"
        if total_chars + len(entry) + 2 > 14000:
            out_lines.append(f"...[truncated at line {i - 1} of {total}; pass start_line={i} to continue]...")
            break
        out_lines.append(entry)
        total_chars += len(entry) + 1
    return "\n".join(out_lines)


def tool_search_files(query: str, path: str = ".", cwd: Optional[Path] = None) -> str:
    """Search text or regex pattern across workspace text files."""
    root = _resolve_path(path, cwd or Path.cwd())
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")
    try:
        pat = re.compile(query, re.IGNORECASE)
    except re.error:
        pat = re.compile(re.escape(query), re.IGNORECASE)
    skip_exts = {".mp4", ".mov", ".mp3", ".wav", ".jpg", ".jpeg", ".png", ".pdf", ".exe", ".dll", ".zip"}
    hits: list[str] = []
    targets = [root] if root.is_file() else sorted(root.rglob("*"))
    for fp in targets:
        if not fp.is_file() or fp.suffix.lower() in skip_exts:
            continue
        if any(part in {".git", "__pycache__", "node_modules", "build", "dist"} for part in fp.parts):
            continue
        try:
            for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(line):
                    rel = fp.relative_to(cwd or Path.cwd()) if fp.is_relative_to(cwd or Path.cwd()) else fp.name
                    hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= 80:
                        return "\n".join(hits)
        except Exception:
            continue
    return "\n".join(hits) if hits else f"No matches for '{query}'"


def tool_edit_file(path: str, target_str: str, replacement: str, cwd: Optional[Path] = None) -> str:
    """Replace an exact snippet inside an existing file."""
    fp = _resolve_path(path, cwd or Path.cwd())
    if not fp.exists():
        raise FileNotFoundError(f"File not found: {fp}")
    content = fp.read_text(encoding="utf-8")
    if target_str not in content:
        raise ValueError(f"Target snippet not found in {fp.name}")
    updated = content.replace(target_str, replacement, 1)
    fp.write_text(updated, encoding="utf-8")
    return f"Updated {fp.name}"


def tool_rename_file(old_path: str, new_path: str, cwd: Optional[Path] = None) -> str:
    """Rename or move a file safely."""
    src = _resolve_path(old_path, cwd or Path.cwd())
    dst = _resolve_path(new_path, cwd or Path.cwd())
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return f"Renamed {src.name} -> {dst.name}"


async def run_python_worker(
    module_name: str,
    payload: dict[str, Any],
    cwd: Path,
    timeout_sec: int = 300,
) -> str:
    """Invoke a workers.<module_name> module via JSON stdin/stdout (single source of truth with Go)."""
    req = dict(payload)
    req["cwd"] = str(cwd)
    in_bytes = json.dumps(req, ensure_ascii=False).encode("utf-8")

    repo_root = Path(__file__).resolve().parent.parent
    env = _ensure_ffmpeg_on_env()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + existing_pp if existing_pp else "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    def _run() -> str:
        res = subprocess.run(
            [sys.executable, "-m", f"workers.{module_name}"],
            cwd=str(cwd),
            input=in_bytes,
            capture_output=True,
            env=env,
            timeout=timeout_sec,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if sys.platform == "win32" else 0,
        )
        out_str = (res.stdout or b"").decode("utf-8", errors="replace").strip()
        err_str = (res.stderr or b"").decode("utf-8", errors="replace").strip()
        if out_str:
            try:
                parsed = json.loads(out_str)
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    raise RuntimeError(f"worker {module_name} failed: {parsed.get('error') or out_str}")
                return _compact_tail(out_str, 8000)
            except json.JSONDecodeError:
                pass
        if res.returncode != 0:
            raise RuntimeError(f"worker {module_name} exited {res.returncode}: {_compact_tail(err_str or out_str, 1600)}")
        return _compact_tail(out_str, 8000)

    return await asyncio.to_thread(_run)


def tool_write_file(path: str, content: str, cwd: Optional[Path] = None) -> str:
    """Write scripts, HTML5/Anime.js motion scenes, .ass subtitles, or notes to disk."""
    target = _resolve_path(path, cwd or Path.cwd())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {target}"


def _probe_video_duration(video_path: Path) -> float:
    ff_bin = resolve_ffmpeg_bin() or "ffmpeg"
    res = subprocess.run(
        [ff_bin, "-nostdin", "-i", str(video_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
    if m:
        return max(0.5, int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)))
    return 10.0


def _build_grid_b64(media_path: Path, start_sec: float = 0.0, end_sec: float = 0.0) -> str:
    ext = media_path.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        img = Image.open(media_path).convert("RGB")
        img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    if ext == ".pdf":
        import fitz

        doc = fitz.open(str(media_path))
        imgs: list[Image.Image] = []
        for page in doc[:4]:
            pix = page.get_pixmap(dpi=120)
            imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        cols = 2 if len(imgs) > 1 else 1
        rows = math.ceil(len(imgs) / cols)
        cw, ch = 520, int(520 * (imgs[0].height / max(1, imgs[0].width)))
        sheet = Image.new("RGB", (cols * cw, rows * ch), (14, 14, 18))
        for i, im in enumerate(imgs):
            r, c = divmod(i, cols)
            sheet.paste(im.resize((cw, ch), Image.Resampling.LANCZOS), (c * cw, r * ch))
        buf = BytesIO()
        sheet.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # Video -> 3x3 timestamped contact sheet (supports optional start_sec..end_sec window)
    dur = _probe_video_duration(media_path)
    lo = start_sec if 0.0 < start_sec < dur else 0.0
    hi = end_sec if lo < end_sec <= dur else dur
    span = hi - lo if (hi - lo) > 0.1 else dur
    if span == dur:
        lo = 0.0
    ff_bin = resolve_ffmpeg_bin() or "ffmpeg"
    count = 9
    timestamps = [round(lo + (span * (i + 0.5)) / count, 2) for i in range(count)]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        frames: list[tuple[str, Path]] = []
        for idx, ts in enumerate(timestamps):
            out_jpg = tmp / f"f_{idx}.jpg"
            subprocess.run(
                [ff_bin, "-nostdin", "-y", "-ss", f"{ts:.2f}", "-i", str(media_path), "-frames:v", "1", "-q:v", "3", str(out_jpg)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
            )
            if out_jpg.exists():
                frames.append((f"{ts:.1f}s", out_jpg))

        if not frames:
            raise RuntimeError(f"Could not extract frames from {media_path}")

        first = Image.open(frames[0][1])
        cw = 380
        ch = int(cw * (first.height / max(1, first.width)))
        cols = 3 if len(frames) >= 5 else 2
        rows = math.ceil(len(frames) / cols)
        sheet = Image.new("RGB", (cols * cw, rows * ch), (12, 12, 16))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        for i, (lbl, fp) in enumerate(frames):
            r, c = divmod(i, cols)
            x0, y0 = c * cw, r * ch
            im = Image.open(fp).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
            sheet.paste(im, (x0, y0))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 84, y0 + 28], fill=(0, 0, 0))
            draw.text((x0 + 12, y0 + 11), lbl, fill=(255, 230, 0), font=font)

        buf = BytesIO()
        sheet.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


async def tool_vision_inspect(
    media_path: str,
    question: str,
    router: ClipperModelRouter,
    cwd: Optional[Path] = None,
    start_sec: float = 0.0,
    end_sec: float = 0.0,
) -> str:
    """Inspect a video (3x3 frame grid), PDF, or image via Nemotron-VL (fallback: Gemini)."""
    target = _resolve_path(media_path, cwd or Path.cwd())
    if not target.exists():
        raise FileNotFoundError(f"Media file not found: {target}")

    b64 = await asyncio.to_thread(_build_grid_b64, target, start_sec, end_sec)
    resp, model_used = await router.vision_chat(
        prompt=question,
        image_b64=b64,
        role="vision_qa",
        temperature=0.1,
    )
    answer = (resp.choices[0].message.content or "").strip()
    return f"[{model_used}]\n{answer}"


def _split_chunks(text: str, max_chars: int = ORPHEUS_MAX_CHARS) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_chars:
            chunks.append(sent)
        else:
            words = sent.split()
            buf = ""
            for w in words:
                cand = f"{buf} {w}".strip()
                if len(cand) <= max_chars:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = w
            if buf:
                chunks.append(buf)
    return chunks or [text[:max_chars]]


async def tool_generate_voice(
    text: str,
    voice: str = "troy",
    output_wav: str = "voice.wav",
    cwd: Optional[Path] = None,
) -> str:
    """Generate expressive TTS audio via Groq Orpheus (<=180 char chunks) with Gemini/edge-tts fallback."""
    settings = get_settings()
    out_path = _resolve_path(output_wav, cwd or Path.cwd())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff_bin = resolve_ffmpeg_bin() or "ffmpeg"

    chunks = _split_chunks(text)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        part_files: list[Path] = []
        used_backend = "orpheus"

        if settings.groq_api_key:
            try:
                from openai import AsyncOpenAI

                client = AsyncOpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url, timeout=60.0)
                for idx, chunk in enumerate(chunks):
                    p = tmp / f"p_{idx:03d}.wav"
                    resp = await client.audio.speech.create(
                        model=settings.groq_tts_model,
                        voice=voice,
                        input=chunk,
                        response_format="wav",
                    )
                    p.write_bytes(resp.read())
                    part_files.append(p)
            except Exception:
                part_files.clear()

        if not part_files:
            used_backend = "edge_tts"
            import edge_tts

            mp3_tmp = tmp / "edge.mp3"
            await edge_tts.Communicate(text, "en-US-GuyNeural").save(str(mp3_tmp))
            raw_wav = tmp / "raw.wav"
            subprocess.run([ff_bin, "-nostdin", "-y", "-i", str(mp3_tmp), str(raw_wav)], stdin=subprocess.DEVNULL, capture_output=True, check=True)
            part_files.append(raw_wav)

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in part_files), encoding="utf-8")
        merged = tmp / "merged.wav"
        subprocess.run(
            [ff_bin, "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(merged)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
        )
        # Vocal mastering (-14 LUFS)
        subprocess.run(
            [ff_bin, "-nostdin", "-y", "-i", str(merged), "-af", "highpass=f=80,loudnorm=I=-14:TP=-1.5:LRA=11", str(out_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
        )

    return f"Generated voiceover ({used_backend}, {len(chunks)} chunk(s)) -> {out_path}"


async def tool_transcribe_words(audio_path: str, cwd: Optional[Path] = None) -> list[dict[str, Any]]:
    """Transcribe word-level timestamps via Groq whisper-large-v3-turbo."""
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is required for transcribe_words.")
    target = _resolve_path(audio_path, cwd or Path.cwd())
    if not target.exists():
        raise FileNotFoundError(f"Audio file not found: {target}")

    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url, timeout=90.0)
    with open(target, "rb") as f:
        res = await client.audio.transcriptions.create(
            model=settings.groq_whisper_model,
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["word"],
        )
    words = getattr(res, "words", None) or []
    return [
        {"word": getattr(w, "word", w.get("word", "")), "start": getattr(w, "start", w.get("start", 0.0)), "end": getattr(w, "end", w.get("end", 0.0))}
        for w in words
    ]


OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_plan",
            "description": "Create or update your dynamic task list for multi-step work. Do NOT call for simple chat/greetings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "done", "failed"]},
                            },
                            "required": ["id", "title", "status"],
                        },
                    }
                },
                "required": ["tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell",
            "description": "Execute any real terminal command (ffmpeg, ffprobe, yt-dlp, python, playwright, dir/ls) in the active workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_sec": {"type": "integer", "default": 120},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and sizes in the workspace or a specified directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search text or regex pattern across files in the workspace or a subfolder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read text, JSON, Markdown skill playbooks (supports start_line/end_line), or extract text & hyperlinks from a PDF.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite scripts, HTML, .ass subtitles, or notes on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet inside an existing file without rewriting the whole file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rename_file",
            "description": "Rename or move a file natively (handles emojis, spaces, and special characters safely).",
            "parameters": {
                "type": "object",
                "properties": {
                    "old_path": {"type": "string"},
                    "new_path": {"type": "string"},
                },
                "required": ["old_path", "new_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vision_inspect",
            "description": "Targeted 3x3 contact sheet QA (hook, title card, cuts, motion beats, CTA) with 9:16 safe-zone guides, black-bar pixel audit, FFprobe/LUFS telemetry, and 5-axis PASS/FAIL scoring via Nemotron VL / Gemini Flash.",
            "parameters": {
                "type": "object",
                "properties": {
                    "media_path": {"type": "string"},
                    "question": {"type": "string"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "draw_safe_zones": {"type": "boolean", "default": True},
                    "spec_path": {"type": "string", "default": "campaign_spec.json"},
                    "edit_plan_path": {"type": "string", "default": "edit_plan.json"},
                },
                "required": ["media_path", "question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_voice",
            "description": "Generate expressive TTS voiceover (Orpheus + mastering). ONLY call when voiceover is explicitly requested.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "voice": {"type": "string", "default": "troy"},
                    "output_wav": {"type": "string", "default": "voice.wav"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transcribe_words",
            "description": "Transcribe word-level timestamps from an audio file via Groq Whisper. ONLY call when word timestamps are needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "audio_path": {"type": "string"},
                },
                "required": ["audio_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compile_campaign_pdf",
            "description": "Parse a Whop Content Rewards / campaign brief PDF (text, tables, hyperlinks, and visual watermark/layout pages) into campaign_spec.json.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pdf_path": {"type": "string"},
                    "output_spec": {"type": "string", "default": "campaign_spec.json"},
                },
                "required": ["pdf_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_compliance",
            "description": "Hard pre-export compliance gate verifying duration, 1080x1920 resolution, single H.264 stream, -14 LUFS loudness, banned words, and mandatory verbatim overlays.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_path": {"type": "string"},
                    "spec_path": {"type": "string", "default": "campaign_spec.json"},
                    "transcript_path": {"type": "string", "default": "transcript_words.json"},
                    "edit_plan_path": {"type": "string", "default": "edit_plan.json"},
                    "overlay_texts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["video_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_subtitles",
            "description": "Fetch and deduplicate YouTube .vtt/.srt subtitles via yt-dlp into transcript.txt without downloading heavy video files first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url_or_query": {"type": "string"},
                    "output_txt": {"type": "string", "default": "transcript.txt"},
                },
                "required": ["url_or_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transcribe_media",
            "description": "Transcribe any-length local video or audio into global word-level transcript_words.json + silence map + RMS energy profile using chunked 16kHz mono MP3 and Groq whisper-large-v3-turbo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "media_path": {"type": "string"},
                    "output_json": {"type": "string", "default": "transcript_words.json"},
                    "output_txt": {"type": "string", "default": "transcript.txt"},
                },
                "required": ["media_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_transcript",
            "description": "Scan a full transcript against campaign_spec.json, rank top viral hooks or multi-part stories, snap cuts to Whisper word boundaries, and write edit_plan.json.",
            "parameters": {
                "type": "object",
                "properties": {
                    "transcript_path": {"type": "string", "default": "transcript_words.json"},
                    "spec_path": {"type": "string", "default": "campaign_spec.json"},
                    "media_path": {"type": "string"},
                    "focus": {"type": "string"},
                    "target_duration_sec": {"type": "number"},
                    "output_plan": {"type": "string", "default": "edit_plan.json"},
                },
                "required": ["transcript_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "smart_reframe",
            "description": "Scene-aware 9:16 reframing using PySceneDetect shot boundaries, MediaPipe Tasks FaceDetector (with OpenCV saliency fallback), dead-zone temporal smoothing, and automatic 2-panel split-screen. ALWAYS pass edit_plan_path (or start_sec/end_sec) on long VODs so only the selected seconds are reframed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_path": {"type": "string"},
                    "edit_plan_path": {"type": "string"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "output_path": {"type": "string", "default": "reframed_9x16.mp4"},
                    "split_screen_broll_path": {"type": "string"},
                    "spec_path": {"type": "string", "default": "campaign_spec.json"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assemble_base_video",
            "description": "Execute edit_plan.json in FFmpeg: merge cold_open + segments with duration-preserving J-cuts, pacing silence compression, procedural SFX cues, emphasis punch-in zooms, and -14 LUFS audio mastering.",
            "parameters": {
                "type": "object",
                "properties": {
                    "edit_plan_path": {"type": "string", "default": "edit_plan.json"},
                    "video_path": {"type": "string"},
                    "transcript_path": {"type": "string", "default": "transcript_words.json"},
                    "bgm_path": {"type": "string"},
                    "voiceover_path": {"type": "string"},
                    "spec_path": {"type": "string", "default": "campaign_spec.json"},
                    "output_path": {"type": "string", "default": "assembled_base.mp4"},
                },
                "required": ["edit_plan_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_motion_overlay",
            "description": "Render deterministic virtual-clock transparent RGBA motion overlays (KineticCaptions, HookTitleCard, CalloutCard, ComplianceLayer) via offline Playwright/Chromium and composite cleanly onto base_video_path in one FFmpeg pass.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_video_path": {"type": "string", "default": "assembled_base.mp4"},
                    "edit_plan_path": {"type": "string", "default": "edit_plan.json"},
                    "transcript_path": {"type": "string", "default": "transcript_words.json"},
                    "spec_path": {"type": "string", "default": "campaign_spec.json"},
                    "quality": {"type": "string", "enum": ["draft", "final"], "default": "final"},
                    "fps": {"type": "integer", "default": 30},
                    "enable_captions": {"type": "boolean"},
                    "show_safe_guides": {"type": "boolean", "default": False},
                    "output_path": {"type": "string", "default": "final_clip.mp4"},
                },
                "required": ["base_video_path"],
            },
        },
    },
]


async def execute_tool(
    name: str,
    args: dict[str, Any],
    router: ClipperModelRouter,
    cwd: Path,
) -> str:
    """Dispatch an atomic tool call and return compact string output."""
    if name == "set_plan":
        return json.dumps({"ok": True, "tasks": args.get("tasks", [])})
    if name == "shell":
        res = await tool_shell(command=args["command"], timeout_sec=args.get("timeout_sec", 120), cwd=cwd)
        return json.dumps(res)
    if name == "list_files":
        res = await asyncio.to_thread(tool_list_files, args.get("path", "."), cwd)
        return json.dumps(res)
    if name == "search_files":
        return await asyncio.to_thread(tool_search_files, args["query"], args.get("path", "."), cwd)
    if name == "read_file":
        return await asyncio.to_thread(
            tool_read_file,
            args["path"],
            cwd,
            int(args.get("start_line") or 0),
            int(args.get("end_line") or 0),
        )
    if name == "write_file":
        return await asyncio.to_thread(tool_write_file, args["path"], args["content"], cwd)
    if name == "edit_file":
        return await asyncio.to_thread(tool_edit_file, args["path"], args["target"], args["replacement"], cwd)
    if name == "rename_file":
        return await asyncio.to_thread(tool_rename_file, args["old_path"], args["new_path"], cwd)
    if name == "vision_inspect":
        p: dict[str, Any] = {
            "media_path": args["media_path"],
            "question": args["question"],
            "start_sec": float(args.get("start_sec") or 0.0),
            "end_sec": float(args.get("end_sec") or 0.0),
            "spec_path": args.get("spec_path", "campaign_spec.json"),
            "edit_plan_path": args.get("edit_plan_path", "edit_plan.json"),
        }
        if "draw_safe_zones" in args:
            p["draw_safe_zones"] = bool(args["draw_safe_zones"])
        return await run_python_worker("qa_inspect", p, cwd=cwd, timeout_sec=120)
    if name == "generate_voice":
        return await run_python_worker(
            "tts",
            {
                "text": args["text"],
                "voice": args.get("voice", "troy"),
                "output_wav": args.get("output_wav", "voice.wav"),
            },
            cwd=cwd,
            timeout_sec=120,
        )
    if name == "transcribe_words":
        res = await tool_transcribe_words(args["audio_path"], cwd=cwd)
        return _compact_tail(json.dumps(res))
    if name == "compile_campaign_pdf":
        return await run_python_worker(
            "campaign_pdf",
            {
                "action": "compile_campaign_pdf",
                "pdf_path": args["pdf_path"],
                "output_spec": args.get("output_spec", "campaign_spec.json"),
            },
            cwd=cwd,
            timeout_sec=120,
        )
    if name == "validate_compliance":
        return await run_python_worker(
            "campaign_pdf",
            {
                "action": "validate_compliance",
                "video_path": args["video_path"],
                "spec_path": args.get("spec_path", "campaign_spec.json"),
                "transcript_path": args.get("transcript_path", "transcript_words.json"),
                "edit_plan_path": args.get("edit_plan_path", "edit_plan.json"),
                "overlay_texts": args.get("overlay_texts") or [],
            },
            cwd=cwd,
            timeout_sec=120,
        )
    if name == "fetch_subtitles":
        return await run_python_worker(
            "subtitles",
            {
                "url_or_query": args["url_or_query"],
                "output_txt": args.get("output_txt", "transcript.txt"),
            },
            cwd=cwd,
            timeout_sec=90,
        )
    if name == "transcribe_media":
        return await run_python_worker(
            "transcribe",
            {
                "media_path": args["media_path"],
                "output_json": args.get("output_json", "transcript_words.json"),
                "output_txt": args.get("output_txt", "transcript.txt"),
            },
            cwd=cwd,
            timeout_sec=600,
        )
    if name == "analyze_transcript":
        return await run_python_worker(
            "director",
            {
                "transcript_path": args.get("transcript_path", "transcript_words.json"),
                "spec_path": args.get("spec_path", "campaign_spec.json"),
                "media_path": args.get("media_path", ""),
                "focus": args.get("focus", ""),
                "target_duration_sec": args.get("target_duration_sec"),
                "output_plan": args.get("output_plan", "edit_plan.json"),
            },
            cwd=cwd,
            timeout_sec=180,
        )
    if name == "smart_reframe":
        return await run_python_worker(
            "smart_reframe",
            {
                "video_path": args.get("video_path", ""),
                "edit_plan_path": args.get("edit_plan_path", ""),
                "start_sec": float(args.get("start_sec") or 0.0),
                "end_sec": float(args.get("end_sec") or 0.0),
                "output_path": args.get("output_path", "reframed_9x16.mp4"),
                "split_screen_broll_path": args.get("split_screen_broll_path", ""),
                "spec_path": args.get("spec_path", "campaign_spec.json"),
            },
            cwd=cwd,
            timeout_sec=600,
        )
    if name == "assemble_base_video":
        return await run_python_worker(
            "assemble_video",
            {
                "edit_plan_path": args.get("edit_plan_path", "edit_plan.json"),
                "video_path": args.get("video_path", ""),
                "transcript_path": args.get("transcript_path", "transcript_words.json"),
                "bgm_path": args.get("bgm_path", ""),
                "voiceover_path": args.get("voiceover_path", ""),
                "spec_path": args.get("spec_path", "campaign_spec.json"),
                "output_path": args.get("output_path", "assembled_base.mp4"),
            },
            cwd=cwd,
            timeout_sec=600,
        )
    if name == "render_motion_overlay":
        payload = {
            "base_video_path": args.get("base_video_path", "assembled_base.mp4"),
            "edit_plan_path": args.get("edit_plan_path", "edit_plan.json"),
            "transcript_path": args.get("transcript_path", "transcript_words.json"),
            "spec_path": args.get("spec_path", "campaign_spec.json"),
            "quality": args.get("quality", "final"),
            "output_path": args.get("output_path", "final_clip.mp4"),
        }
        if "fps" in args and args["fps"]:
            payload["fps"] = int(args["fps"])
        if "enable_captions" in args:
            payload["enable_captions"] = bool(args["enable_captions"])
        if "show_safe_guides" in args:
            payload["show_safe_guides"] = bool(args["show_safe_guides"])
        return await run_python_worker("motion_overlay", payload, cwd=cwd, timeout_sec=600)
    raise ValueError(f"Unknown tool: {name}")
