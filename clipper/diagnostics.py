"""Fast terminal diagnostics for clipper-harness (`clipper debug`)."""

from __future__ import annotations

import importlib.util
import shutil
import time
from pathlib import Path
from typing import Any

from clipper.bootstrap import resolve_ffmpeg_bin
from clipper.router import ClipperModelRouter


async def run_debug_checks() -> list[dict[str, Any]]:
    """Verify ffmpeg, ffprobe, yt-dlp, chromium, and ping Groq, Gemini, and NVIDIA NIM."""
    results: list[dict[str, Any]] = []

    # 1. ffmpeg
    ff = resolve_ffmpeg_bin()
    results.append({
        "name": "ffmpeg",
        "ok": bool(ff),
        "detail": ff or "Missing (install ffmpeg or imageio-ffmpeg)",
    })

    # 2. ffprobe
    fp = shutil.which("ffprobe")
    results.append({
        "name": "ffprobe",
        "ok": bool(fp or ff),
        "detail": fp or (f"fallback via ffmpeg ({ff})" if ff else "Missing"),
    })

    # 3. yt-dlp
    yt_cli = shutil.which("yt-dlp")
    yt_mod = importlib.util.find_spec("yt_dlp") is not None
    results.append({
        "name": "yt-dlp",
        "ok": bool(yt_cli or yt_mod),
        "detail": yt_cli or ("python -m yt_dlp" if yt_mod else "Missing"),
    })

    # 4. Playwright Chromium
    pw_detail = "Missing"
    pw_ok = False
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as pw:
            exe = Path(pw.chromium.executable_path)
            pw_ok = exe.exists()
            pw_detail = str(exe) if pw_ok else f"Not found at {exe}"
    except Exception as exc:
        pw_detail = str(exc)
    results.append({"name": "chromium", "ok": pw_ok, "detail": pw_detail})

    # 5. Live API Pings (Groq, Gemini, NVIDIA NIM)
    router = ClipperModelRouter()
    for provider in ("groq", "gemini", "nvidia"):
        t0 = time.perf_counter()
        try:
            res = await router.discover_models(provider)  # type: ignore[arg-type]
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if res.get("ok"):
                results.append({
                    "name": f"api:{provider}",
                    "ok": True,
                    "detail": f"{len(res.get('models', []))} models ({ms}ms)",
                })
            else:
                results.append({
                    "name": f"api:{provider}",
                    "ok": False,
                    "detail": str(res.get("error") or res.get("status_code")),
                })
        except Exception as exc:
            results.append({"name": f"api:{provider}", "ok": False, "detail": str(exc)})

    return results
