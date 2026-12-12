"""Phase 2 Worker: Fast YouTube Subtitle / Auto-Caption Fetcher & Deduplicator."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from workers.common import resolve_path, run_cmd, run_worker_main


def format_clock(sec: float) -> str:
    total = max(0, int(sec))
    s = total % 60
    m = (total // 60) % 60
    h = total // 3600
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _parse_ts(raw: str) -> float | None:
    clean = raw.strip().replace(",", ".")
    parts = clean.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
    except Exception:
        return None
    return None


def parse_srt_or_vtt(raw_text: str) -> list[dict[str, Any]]:
    """Parse .vtt or .srt into deduplicated timestamped segment dicts."""
    time_re = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
    )
    tag_re = re.compile(r"<[^>]+>")
    segments: list[dict[str, Any]] = []
    last_text = ""

    cur_s = -1.0
    cur_e = -1.0
    buf: list[str] = []

    def flush() -> None:
        nonlocal cur_s, cur_e, buf, last_text
        if cur_s < 0:
            return
        joined = re.sub(r"\s+", " ", " ".join(buf)).strip()
        if joined and joined != last_text:
            dedup = joined[len(last_text) :].strip() if (last_text and joined.startswith(last_text)) else joined
            if dedup:
                segments.append(
                    {
                        "start": round(cur_s, 2),
                        "end": round(max(cur_e, cur_s + 0.5), 2),
                        "text": dedup,
                    }
                )
                last_text = joined
        cur_s = -1.0
        cur_e = -1.0
        buf = []

    for line in raw_text.replace("\r\n", "\n").split("\n"):
        s = line.strip()
        if not s:
            flush()
            continue
        if s.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        m = time_re.search(s)
        if m:
            flush()
            ps = _parse_ts(m.group(1))
            pe = _parse_ts(m.group(2))
            cur_s = ps if ps is not None else -1.0
            cur_e = pe if pe is not None else -1.0
            continue
        if cur_s < 0 and s.isdigit():
            continue
        if cur_s >= 0:
            cleaned = tag_re.sub(" ", s).strip()
            if cleaned:
                buf.append(cleaned)
    flush()
    return segments


def fetch_subtitles(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    url_or_query = str(payload.get("url_or_query") or "").strip()
    if not url_or_query:
        raise ValueError("Missing required parameter: url_or_query")
    out_txt = resolve_path(str(payload.get("output_txt") or "transcript.txt"), cwd)

    ytdlp = shutil.which("yt-dlp") or "yt-dlp"
    target = (
        url_or_query
        if url_or_query.startswith(("http://", "https://", "ytsearch"))
        else f"ytsearch1:{url_or_query}"
    )

    with tempfile.TemporaryDirectory(prefix="clipper_subs_") as td:
        tmp = Path(td)
        attempts = [
            [],
            ["--extractor-args", "youtube:player_client=android_vr,tv,web_embedded"],
        ]
        sub_files: list[Path] = []
        last_err = ""
        for extra in attempts:
            cmd = [
                ytdlp,
                "--no-playlist",
                "--skip-download",
                "--restrict-filenames",
                "--socket-timeout",
                "15",
                "--write-subs",
                "--write-auto-subs",
                "--sub-langs",
                "en.*,en",
                "--sub-format",
                "vtt/srt/best",
                *extra,
                "-o",
                str(tmp / "%(id)s.%(ext)s"),
                target,
            ]
            res = run_cmd(cmd, cwd=cwd, timeout=60)
            sub_files = sorted(
                [p for p in tmp.iterdir() if p.is_file() and p.suffix.lower() in {".vtt", ".srt"}],
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            if sub_files:
                break
            last_err = (res.stderr or res.stdout or "").strip()[-400:]

        if not sub_files:
            return {
                "ok": True,
                "status": "NO_SUBTITLES_AVAILABLE",
                "detail": f"No English subtitles/auto-captions retrieved ({last_err}). Use local footage or transcribe_media.",
            }

        chosen = sub_files[0]
        segs = parse_srt_or_vtt(chosen.read_text(encoding="utf-8", errors="replace"))
        if not segs:
            return {
                "ok": True,
                "status": "NO_SUBTITLES_AVAILABLE",
                "detail": f"Subtitle file {chosen.name} had no spoken cues.",
            }

        lines = [
            f"[{format_clock(s['start'])}-{format_clock(s['end'])} | {int(s['start'])}s-{int(s['end'])}s] {s['text']}"
            for s in segs
        ]
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text("\n".join(lines), encoding="utf-8")

        return {
            "ok": True,
            "status": "OK",
            "transcript_path": str(out_txt),
            "source_file": chosen.name,
            "segment_count": len(segs),
            "duration_sec": segs[-1]["end"],
            "preview_lines": lines[:12],
        }


if __name__ == "__main__":
    run_worker_main(fetch_subtitles)
