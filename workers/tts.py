"""Unified Free-Tier AI Voiceover Worker (generate_voice).

Single source of truth for both Go (clipper.exe) and Python (clipper/tools.py).
Failover chain (100% free tier, ZERO Windows SAPI):
  1. Groq Orpheus (canopylabs/orpheus-v1-english) — sentence-chunked <= 180 chars, preserves [tags]
  2. Google AI Studio Gemini Native TTS (gemini-3.8-flash-lite-tts -> gemini-3.8-flash-tts -> gemini-2.5-flash-preview-tts)
  3. NVIDIA NIM Magpie TTS (nvidia/magpie-tts-multilingual)
  4. edge-tts (en-US-GuyNeural)

Applies FFmpeg broadcast vocal mastering (highpass=80, acompressor, gentle edge silence trim,
-14 LUFS loudnorm) and outputs a clean 48kHz stereo WAV.
"""

from __future__ import annotations

import asyncio
import base64
import re
import shutil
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

ORPHEUS_VOICES = {"troy", "austin", "daniel", "autumn", "diana", "hannah"}
GEMINI_VOICE_MAP = {
    "troy": "Charon",
    "austin": "Fenrir",
    "daniel": "Puck",
    "autumn": "Kore",
    "diana": "Aoede",
    "hannah": "Leda",
}
EDGE_VOICE_MAP = {
    "troy": "en-US-GuyNeural",
    "austin": "en-US-ChristopherNeural",
    "daniel": "en-US-AndrewNeural",
    "autumn": "en-US-AriaNeural",
    "diana": "en-US-JennyNeural",
    "hannah": "en-US-AvaNeural",
}


def _strip_orpheus_tags(text: str) -> str:
    cleaned = re.sub(r"\[[^\]]{1,28}\]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _chunk_text_for_orpheus(text: str, max_chars: int = 180) -> list[str]:
    """Split text into sentence-aware chunks strictly <= 180 chars while preserving [tags]."""
    raw = re.sub(r"\s+", " ", text).strip()
    if not raw:
        return []
    if len(raw) <= max_chars:
        return [raw]

    sentences = re.split(r"(?<=[.!?।])\s+", raw)
    chunks: list[str] = []
    buf = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_chars:
            if not buf:
                buf = sent
            elif len(buf) + 1 + len(sent) <= max_chars:
                buf = f"{buf} {sent}"
            else:
                chunks.append(buf)
                buf = sent
        else:
            if buf:
                chunks.append(buf)
                buf = ""
            # Split long sentence on clauses/words without breaking [tags]
            tokens = re.findall(r"\[[^\]]+\]|\S+", sent)
            cur = ""
            for tok in tokens:
                if not cur:
                    cur = tok[:max_chars]
                elif len(cur) + 1 + len(tok) <= max_chars:
                    cur = f"{cur} {tok}"
                else:
                    chunks.append(cur)
                    cur = tok[:max_chars]
            if cur:
                chunks.append(cur)

    if buf:
        chunks.append(buf)
    return [c.strip() for c in chunks if c.strip()]


def _concat_wavs(ff: str, wav_paths: list[Path], out_wav: Path) -> None:
    if len(wav_paths) == 1:
        shutil.copy2(wav_paths[0], out_wav)
        return
    inputs: list[str] = []
    for wp in wav_paths:
        inputs += ["-i", str(wp)]
    stream_refs = "".join(f"[{i}:a]" for i in range(len(wav_paths)))
    res = run_cmd(
        [
            ff,
            "-nostdin",
            "-y",
            *inputs,
            "-filter_complex",
            f"{stream_refs}concat=n={len(wav_paths)}:v=0:a=1[aout]",
            "-map",
            "[aout]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_wav),
        ],
        timeout=90,
    )
    if res.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"FFmpeg TTS chunk concat failed: {(res.stderr or '')[-400:]}")


def _master_vocal_wav(ff: str, raw_in: Path, out_wav: Path) -> None:
    """Apply broadcast vocal mastering: highpass=80, acompressor, edge silence trim, -14 LUFS, 48kHz stereo."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    af = (
        "highpass=f=80,"
        "acompressor=threshold=-18dB:ratio=3:attack=10:release=120,"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB:detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB:detection=peak,"
        "areverse,"
        "loudnorm=I=-14:TP=-1.5:LRA=11"
    )
    res = run_cmd(
        [
            ff,
            "-nostdin",
            "-y",
            "-i",
            str(raw_in),
            "-af",
            af,
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_wav),
        ],
        timeout=90,
    )
    if res.returncode != 0 or not out_wav.exists():
        raise RuntimeError(f"FFmpeg vocal mastering failed: {(res.stderr or '')[-400:]}")


def _try_groq_orpheus(
    groq_key: str,
    text: str,
    voice: str,
    ff: str,
    tmp: Path,
    raw_out: Path,
) -> tuple[str, int]:
    v = voice.lower() if voice.lower() in ORPHEUS_VOICES else "troy"
    chunks = _chunk_text_for_orpheus(text, max_chars=180)
    if not chunks:
        raise ValueError("Empty text for Orpheus TTS")

    chunk_files: list[Path] = []
    with httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0)) as client:
        for idx, ch in enumerate(chunks):
            resp = client.post(
                f"{PROVIDER_BASES['groq']}/audio/speech",
                headers={
                    "Authorization": f"Bearer {groq_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "canopylabs/orpheus-v1-english",
                    "voice": v,
                    "input": ch,
                    "response_format": "wav",
                },
            )
            if resp.status_code >= 400 or len(resp.content) < 500:
                raise RuntimeError(f"Groq Orpheus HTTP {resp.status_code}: {resp.text[:220]}")
            cf = tmp / f"orpheus_{idx:02d}.wav"
            cf.write_bytes(resp.content)
            chunk_files.append(cf)

    _concat_wavs(ff, chunk_files, raw_out)
    return "groq/canopylabs/orpheus-v1-english", len(chunks)


def _try_gemini_tts(
    gemini_key: str,
    text: str,
    voice: str,
    ff: str,
    tmp: Path,
    raw_out: Path,
) -> tuple[str, int]:
    clean_text = _strip_orpheus_tags(text)
    if not clean_text:
        raise ValueError("Empty text for Gemini TTS")
    gem_voice = GEMINI_VOICE_MAP.get(voice.lower(), voice if voice and voice[0].isupper() else "Charon")
    models = [
        "gemini-3.8-flash-lite-tts",
        "gemini-3.8-flash-tts",
        "gemini-2.5-flash-preview-tts",
    ]
    last_err = "No Gemini TTS model responded"

    with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body = {
                "contents": [{"parts": [{"text": clean_text}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": gem_voice},
                        }
                    },
                },
            }
            try:
                resp = client.post(url, params={"key": gemini_key}, json=body)
                if resp.status_code >= 400:
                    last_err = f"{model} HTTP {resp.status_code}: {resp.text[:200]}"
                    continue
                data = resp.json()
                parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
                inline = None
                for p in parts:
                    if isinstance(p, dict) and isinstance(p.get("inlineData"), dict) and p["inlineData"].get("data"):
                        inline = p["inlineData"]
                        break
                if not inline:
                    last_err = f"{model} returned no audio inlineData"
                    continue

                audio_bytes = base64.b64decode(inline["data"])
                mime = str(inline.get("mimeType") or "audio/L16;codec=pcm;rate=24000").lower()
                raw_bin = tmp / "gemini_raw.bin"
                raw_bin.write_bytes(audio_bytes)

                if "l16" in mime or "pcm" in mime:
                    m_rate = re.search(r"rate=(\d+)", mime)
                    rate = m_rate.group(1) if m_rate else "24000"
                    cmd = [
                        ff, "-nostdin", "-y",
                        "-f", "s16le", "-ar", rate, "-ac", "1", "-i", str(raw_bin),
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(raw_out),
                    ]
                else:
                    cmd = [
                        ff, "-nostdin", "-y",
                        "-i", str(raw_bin),
                        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(raw_out),
                    ]
                r = run_cmd(cmd, timeout=60)
                if r.returncode != 0 or not raw_out.exists():
                    last_err = f"{model} decode failed: {(r.stderr or '')[-250:]}"
                    continue
                return f"gemini/{model}", 1
            except Exception as exc:
                last_err = f"{model}: {exc}"
                continue

    raise RuntimeError(last_err)


def _try_nvidia_magpie(
    nvidia_key: str,
    text: str,
    voice: str,
    ff: str,
    tmp: Path,
    raw_out: Path,
) -> tuple[str, int]:
    clean_text = _strip_orpheus_tags(text)
    with httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0)) as client:
        resp = client.post(
            f"{PROVIDER_BASES['nvidia']}/audio/speech",
            headers={
                "Authorization": f"Bearer {nvidia_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "nvidia/magpie-tts-multilingual",
                "input": clean_text,
                "voice": voice or "English-US.Male-1",
                "response_format": "wav",
            },
        )
        if resp.status_code >= 400 or len(resp.content) < 500:
            raise RuntimeError(f"NVIDIA Magpie HTTP {resp.status_code}: {resp.text[:220]}")
        raw_bin = tmp / "magpie.wav"
        raw_bin.write_bytes(resp.content)
        r = run_cmd(
            [ff, "-nostdin", "-y", "-i", str(raw_bin), "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(raw_out)],
            timeout=60,
        )
        if r.returncode != 0 or not raw_out.exists():
            raise RuntimeError(f"NVIDIA Magpie decode failed: {(r.stderr or '')[-250:]}")
    return "nvidia/magpie-tts-multilingual", 1


def _try_edge_tts(
    text: str,
    voice: str,
    ff: str,
    tmp: Path,
    raw_out: Path,
) -> tuple[str, int]:
    clean_text = _strip_orpheus_tags(text)
    edge_voice = EDGE_VOICE_MAP.get(voice.lower(), voice if voice.startswith("en-") else "en-US-GuyNeural")
    mp3_path = tmp / "edge.mp3"

    try:
        import edge_tts  # type: ignore

        async def _gen() -> None:
            comm = edge_tts.Communicate(clean_text, edge_voice)
            await comm.save(str(mp3_path))

        asyncio.run(_gen())
    except ImportError:
        edge_bin = shutil.which("edge-tts")
        if not edge_bin:
            raise RuntimeError("edge-tts is not installed")
        r_cli = run_cmd([edge_bin, "--voice", edge_voice, "--text", clean_text, "--write-media", str(mp3_path)], timeout=60)
        if r_cli.returncode != 0 or not mp3_path.exists():
            raise RuntimeError(f"edge-tts CLI failed: {(r_cli.stderr or '')[-250:]}")

    r = run_cmd(
        [ff, "-nostdin", "-y", "-i", str(mp3_path), "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2", str(raw_out)],
        timeout=60,
    )
    if r.returncode != 0 or not raw_out.exists():
        raise RuntimeError(f"edge-tts decode failed: {(r.stderr or '')[-250:]}")
    return f"edge-tts/{edge_voice}", 1


def generate_voice(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    text = str(payload.get("text") or "").strip()
    if not text:
        raise ValueError("Missing required parameter: text")

    voice = str(payload.get("voice") or "troy").strip() or "troy"
    out_arg = str(payload.get("output_wav") or payload.get("output_path") or "voice.wav").strip()
    out_path = resolve_path(out_arg, cwd)

    keys = load_keys(cwd)
    ff = resolve_ffmpeg_bin()
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="clipper_tts_") as td:
        tmp = Path(td)
        raw_wav = tmp / "raw_tts.wav"
        provider_used = ""
        chunks_count = 1

        # 1. Groq Orpheus (<=180-char sentence-chunked)
        if not provider_used and keys.get("GROQ_API_KEY"):
            try:
                provider_used, chunks_count = _try_groq_orpheus(
                    keys["GROQ_API_KEY"], text, voice, ff, tmp, raw_wav
                )
            except Exception as exc:
                errors.append(f"orpheus: {exc}")

        # 2. Google AI Studio Gemini Native TTS
        if not provider_used and keys.get("GEMINI_API_KEY"):
            try:
                provider_used, chunks_count = _try_gemini_tts(
                    keys["GEMINI_API_KEY"], text, voice, ff, tmp, raw_wav
                )
            except Exception as exc:
                errors.append(f"gemini-tts: {exc}")

        # 3. NVIDIA NIM Magpie TTS
        if not provider_used and keys.get("NVIDIA_API_KEY"):
            try:
                provider_used, chunks_count = _try_nvidia_magpie(
                    keys["NVIDIA_API_KEY"], text, voice, ff, tmp, raw_wav
                )
            except Exception as exc:
                errors.append(f"nvidia-magpie: {exc}")

        # 4. edge-tts final neural fallback (never Windows SAPI)
        if not provider_used:
            try:
                provider_used, chunks_count = _try_edge_tts(text, voice, ff, tmp, raw_wav)
            except Exception as exc:
                errors.append(f"edge-tts: {exc}")

        if not provider_used or not raw_wav.exists():
            raise RuntimeError("All free TTS providers failed: " + " | ".join(errors))

        _master_vocal_wav(ff, raw_wav, out_path)

    probe = probe_media(out_path)
    return {
        "ok": True,
        "output_path": str(out_path),
        "provider_used": provider_used,
        "voice": voice,
        "chunks": chunks_count,
        "duration_sec": probe["duration_sec"],
        "fallback_notes": errors,
    }


if __name__ == "__main__":
    run_worker_main(generate_voice)
