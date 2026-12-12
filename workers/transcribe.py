"""Phase 2 Worker: Chunked Long-Video Whisper Transcription + Silence Map + RMS Energy Profile.

Extracts 16kHz mono 32kbps MP3 chunks (<=8 min each), transcribes via Groq whisper-large-v3-turbo
(verbose_json with word & segment timestamps), stitches global timestamps drift-free via FFprobe,
runs FFmpeg silencedetect + 1s RMS energy profiling, and writes transcript_words.json + transcript.txt.
"""

from __future__ import annotations

import json
import math
import re
import struct
import tempfile
from pathlib import Path
from typing import Any

import httpx

from workers.common import (
    PROVIDER_BASES,
    load_keys,
    probe_media,
    resolve_ffmpeg_bin,
    resolve_path,
    run_cmd,
    run_worker_main,
)
from workers.subtitles import format_clock


def _detect_silences(audio_path: Path, noise_db: str = "-32dB", min_dur: float = 0.35) -> list[dict[str, float]]:
    ff = resolve_ffmpeg_bin()
    res = run_cmd(
        [
            ff,
            "-nostdin",
            "-i",
            str(audio_path),
            "-vn",
            "-af",
            f"silencedetect=noise={noise_db}:d={min_dur}",
            "-f",
            "null",
            "-",
        ],
        timeout=120,
    )
    silences: list[dict[str, float]] = []
    cur_start: float | None = None
    for line in (res.stderr or "").splitlines():
        ms = re.search(r"silence_start:\s*([0-9.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
            continue
        me = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if me:
            end_v = float(me.group(1))
            dur_v = float(me.group(2))
            start_v = cur_start if cur_start is not None else max(0.0, end_v - dur_v)
            silences.append({"start": round(start_v, 3), "end": round(end_v, 3), "duration": round(dur_v, 3)})
            cur_start = None
    return silences


def _compute_rms_profile(audio_path: Path) -> tuple[list[dict[str, float]], list[float]]:
    """Compute 1-second RMS energy buckets via FFmpeg 8kHz mono s16le pipe (fast, zero extra deps)."""
    ff = resolve_ffmpeg_bin()
    import subprocess
    from workers.common import win_no_window_kwargs

    proc = subprocess.run(
        [
            ff,
            "-nostdin",
            "-v",
            "quiet",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=90,
        **win_no_window_kwargs(),
    )
    raw = proc.stdout or b""
    if len(raw) < 16000:
        return [], []

    samples_per_sec = 8000
    bytes_per_sec = samples_per_sec * 2
    profile: list[dict[str, float]] = []
    n_secs = len(raw) // bytes_per_sec
    for sec in range(n_secs):
        chunk = raw[sec * bytes_per_sec : (sec + 1) * bytes_per_sec]
        vals = struct.unpack(f"<{samples_per_sec}h", chunk)
        mean_sq = sum(v * v for v in vals) / samples_per_sec
        rms = math.sqrt(mean_sq) / 32768.0
        db = 20.0 * math.log10(max(rms, 1e-6))
        profile.append({"sec": float(sec), "rms": round(rms, 4), "db": round(db, 2)})

    if not profile:
        return [], []
    avg_rms = sum(p["rms"] for p in profile) / len(profile)
    peaks = [p["sec"] for p in profile if p["rms"] >= max(avg_rms * 1.45, 0.05)][:30]
    return profile, peaks


def _whisper_chunk(groq_key: str, chunk_path: Path) -> dict[str, Any]:
    with httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
        with chunk_path.open("rb") as f:
            resp = client.post(
                f"{PROVIDER_BASES['groq']}/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                data={
                    "model": "whisper-large-v3-turbo",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": ["word", "segment"],
                },
                files={"file": (chunk_path.name, f, "audio/mpeg")},
            )
    if resp.status_code >= 400:
        raise RuntimeError(f"Groq Whisper HTTP {resp.status_code}: {resp.text[:260]}")
    return resp.json()


def transcribe_media(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    media_arg = str(payload.get("media_path") or "").strip()
    if not media_arg:
        raise ValueError("Missing required parameter: media_path")
    media_path = resolve_path(media_arg, cwd)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    out_json = resolve_path(str(payload.get("output_json") or "transcript_words.json"), cwd)
    out_txt = resolve_path(str(payload.get("output_txt") or "transcript.txt"), cwd)
    chunk_sec = int(payload.get("chunk_sec") or 480)
    keys = load_keys(cwd)
    groq_key = keys.get("GROQ_API_KEY", "")

    ff = resolve_ffmpeg_bin()
    probe = probe_media(media_path)

    with tempfile.TemporaryDirectory(prefix="clipper_transcribe_") as td:
        tmp = Path(td)
        full_mp3 = tmp / "speech_full.mp3"
        ex = run_cmd(
            [
                ff,
                "-nostdin",
                "-y",
                "-i",
                str(media_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "32k",
                str(full_mp3),
            ],
            timeout=240,
        )
        if ex.returncode != 0 or not full_mp3.exists():
            raise RuntimeError(f"Failed extracting speech audio: {(ex.stderr or '')[-400:]}")

        silences = _detect_silences(full_mp3)
        rms_profile, energy_peaks = _compute_rms_profile(full_mp3)

        seg_pattern = str(tmp / "chunk_%03d.mp3")
        seg_res = run_cmd(
            [
                ff,
                "-nostdin",
                "-y",
                "-i",
                str(full_mp3),
                "-f",
                "segment",
                "-segment_time",
                str(chunk_sec),
                "-reset_timestamps",
                "1",
                "-c",
                "copy",
                seg_pattern,
            ],
            timeout=120,
        )
        chunks = sorted(tmp.glob("chunk_*.mp3"))
        if seg_res.returncode != 0 or not chunks:
            chunks = [full_mp3]

        all_words: list[dict[str, Any]] = []
        all_segments: list[dict[str, Any]] = []
        offset = 0.0
        whisper_error: str | None = None

        if groq_key:
            for ch in chunks:
                ch_dur = probe_media(ch)["duration_sec"]
                try:
                    data = _whisper_chunk(groq_key, ch)
                    for w in data.get("words") or []:
                        wt = str(w.get("word") or "").strip()
                        ws = w.get("start")
                        we = w.get("end")
                        if wt and ws is not None and we is not None:
                            all_words.append(
                                {
                                    "word": wt,
                                    "start": round(offset + float(ws), 3),
                                    "end": round(offset + float(we), 3),
                                }
                            )
                    segs = data.get("segments") or []
                    if segs:
                        for sg in segs:
                            st = str(sg.get("text") or "").strip()
                            ss = sg.get("start")
                            se = sg.get("end")
                            if st and ss is not None and se is not None:
                                all_segments.append(
                                    {
                                        "start": round(offset + float(ss), 2),
                                        "end": round(offset + float(se), 2),
                                        "text": re.sub(r"\s+", " ", st),
                                    }
                                )
                    elif (data.get("text") or "").strip():
                        all_segments.append(
                            {
                                "start": round(offset, 2),
                                "end": round(offset + max(ch_dur, 1.0), 2),
                                "text": re.sub(r"\s+", " ", str(data["text"]).strip()),
                            }
                        )
                except Exception as exc:
                    whisper_error = str(exc)
                    break
                offset += ch_dur if ch_dur > 0.1 else float(chunk_sec)
        else:
            whisper_error = "GROQ_API_KEY not configured"

    total_dur = probe["duration_sec"] if probe["duration_sec"] > 0 else offset
    full_text = " ".join(s["text"] for s in all_segments).strip()

    doc = {
        "media_path": str(media_path),
        "duration_sec": round(total_dur, 3),
        "chunk_count": len(chunks),
        "whisper_warning": whisper_error,
        "full_text": full_text,
        "words": all_words,
        "segments": all_segments,
        "silences": silences,
        "energy_peaks_sec": energy_peaks,
        "rms_profile": rms_profile,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"[{format_clock(s['start'])}-{format_clock(s['end'])} | {int(s['start'])}s-{int(s['end'])}s] {s['text']}"
        for s in all_segments
    ]
    out_txt.write_text("\n".join(lines), encoding="utf-8")

    return {
        "ok": True,
        "transcript_words_path": str(out_json),
        "transcript_txt_path": str(out_txt),
        "duration_sec": round(total_dur, 2),
        "chunks_processed": len(chunks),
        "word_count": len(all_words),
        "segment_count": len(all_segments),
        "silence_count": len(silences),
        "energy_peaks_sec": energy_peaks[:10],
        "whisper_warning": whisper_error,
        "preview_lines": lines[:12],
    }


if __name__ == "__main__":
    run_worker_main(transcribe_media)
