"""Shared utilities for JSON stdin/stdout workers: paths, keys, FFmpeg/FFprobe, and free-tier LLM/Vision routing."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

API_KEY_NAMES = ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY")

PROVIDER_BASES = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
}

PROVIDER_KEY_MAP = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}


def home_clipper_dir() -> Path:
    d = Path.home() / ".clipper"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_cache_dir() -> Path:
    d = home_clipper_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_path(raw: str, cwd: str | Path) -> Path:
    clean = str(raw or "").strip().strip('"').strip("'")
    p = Path(clean)
    if p.is_absolute():
        return p
    return (Path(cwd) / clean).resolve()


def win_no_window_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def resolve_ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    shim = home_clipper_dir() / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if shim.exists():
        return str(shim)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def resolve_ffprobe_bin() -> str:
    found = shutil.which("ffprobe")
    if found:
        return found
    ff = Path(resolve_ffmpeg_bin())
    cand = ff.with_name("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
    if cand.exists():
        return str(cand)
    return "ffprobe"


def load_keys(cwd: Optional[str | Path] = None) -> dict[str, str]:
    """Load the 3 free-tier API keys from ~/.clipper/credentials.json, .env, and environment."""
    out: dict[str, str] = {}
    cred = home_clipper_dir() / "credentials.json"
    if cred.exists():
        try:
            data = json.loads(cred.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k in API_KEY_NAMES:
                    v = str(data.get(k, "") or "").strip()
                    if v:
                        out[k] = v
        except Exception:
            pass

    repo_root_env = Path(__file__).resolve().parent.parent / ".env"
    env_candidates = [repo_root_env, Path(".env")]
    if cwd:
        env_candidates.insert(0, Path(cwd) / ".env")
    for env_file in env_candidates:
        if env_file.exists():
            try:
                for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k in API_KEY_NAMES and v and not v.endswith("-here"):
                        out[k] = v
            except Exception:
                pass

    for k in API_KEY_NAMES:
        v = os.environ.get(k, "").strip()
        if v:
            out[k] = v
    return out


def run_cmd(
    args: list[str],
    cwd: Optional[str | Path] = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        **win_no_window_kwargs(),
    )


def probe_media(media_path: Path) -> dict[str, Any]:
    """Return structured FFprobe telemetry for a video or audio file."""
    ffprobe = resolve_ffprobe_bin()
    res = run_cmd(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        timeout=30,
    )
    info: dict[str, Any] = {
        "exists": media_path.exists(),
        "size_bytes": media_path.stat().st_size if media_path.exists() else 0,
        "duration_sec": 0.0,
        "width": 0,
        "height": 0,
        "fps": 30.0,
        "video_streams": 0,
        "audio_streams": 0,
        "video_codec": "",
        "audio_codec": "",
        "pix_fmt": "",
    }
    if res.returncode != 0 or not res.stdout.strip():
        return info
    try:
        parsed = json.loads(res.stdout)
    except Exception:
        return info

    fmt = parsed.get("format") or {}
    try:
        info["duration_sec"] = round(float(fmt.get("duration") or 0.0), 3)
    except Exception:
        pass

    for st in parsed.get("streams") or []:
        ctype = st.get("codec_type")
        if ctype == "video":
            info["video_streams"] += 1
            if info["width"] == 0:
                info["width"] = int(st.get("width") or 0)
                info["height"] = int(st.get("height") or 0)
                info["video_codec"] = str(st.get("codec_name") or "")
                info["pix_fmt"] = str(st.get("pix_fmt") or "")
                rate = str(st.get("avg_frame_rate") or st.get("r_frame_rate") or "30/1")
                if "/" in rate:
                    num, den = rate.split("/", 1)
                    try:
                        d = float(den)
                        if d > 0:
                            info["fps"] = round(float(num) / d, 3)
                    except Exception:
                        pass
        elif ctype == "audio":
            info["audio_streams"] += 1
            if not info["audio_codec"]:
                info["audio_codec"] = str(st.get("codec_name") or "")
    return info


def measure_integrated_lufs(media_path: Path) -> Optional[float]:
    """Measure integrated audio loudness (LUFS) via FFmpeg loudnorm analysis pass."""
    ff = resolve_ffmpeg_bin()
    res = run_cmd(
        [
            ff,
            "-nostdin",
            "-i",
            str(media_path),
            "-vn",
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        timeout=90,
    )
    stderr = res.stderr or ""
    m = re.search(r'"input_i"\s*:\s*"(-?\d+(?:\.\d+)?)"', stderr)
    if m:
        try:
            val = float(m.group(1))
            if -70.0 <= val <= 0.0:
                return round(val, 2)
        except Exception:
            pass
    return None


def extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Extract a JSON object from raw LLM output (handles markdown fences and preamble)."""
    s = (raw_text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    first = s.find("{")
    last = s.rfind("}")
    if first >= 0 and last > first:
        try:
            parsed = json.loads(s[first : last + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def call_free_llm(
    messages: list[dict[str, Any]],
    cwd: Optional[str | Path] = None,
    vision: bool = False,
    max_tokens: int = 2400,
    temperature: float = 0.15,
    timeout_sec: float = 45.0,
) -> tuple[str, str]:
    """Call the 3 free-tier providers with automatic failover. Returns (content, provider/model)."""
    keys = load_keys(cwd)
    if vision:
        targets = [
            ("gemini", "gemini-3.5-flash"),
            ("gemini", "gemini-3.8-flash"),
            ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
            ("gemini", "gemini-3.5-flash-lite"),
        ]
    else:
        targets = [
            ("gemini", "gemini-3.5-flash-lite"),
            ("groq", "openai/gpt-oss-120b"),
            ("gemini", "gemini-3.5-flash"),
            ("groq", "qwen/qwen3.8-27b"),
            ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b"),
            ("gemini", "gemini-3.8-flash"),
        ]

    errors: list[str] = []
    with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=10.0)) as client:
        for provider, model in targets:
            api_key = keys.get(PROVIDER_KEY_MAP[provider], "")
            if not api_key:
                continue
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            try:
                resp = client.post(
                    f"{PROVIDER_BASES[provider]}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code >= 400:
                    errors.append(f"{provider}/{model}: HTTP {resp.status_code}")
                    continue
                data = resp.json()
                msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                txt = (msg.get("content") or "").strip()
                if not txt:
                    txt = (msg.get("reasoning_content") or "").strip()
                if txt:
                    return txt, f"{provider}/{model}"
                errors.append(f"{provider}/{model}: empty response")
            except Exception as exc:
                errors.append(f"{provider}/{model}: {exc}")

    raise RuntimeError("All free-tier LLM targets failed: " + "; ".join(errors or ["no API keys configured"]))


def encode_image_b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("ascii")


def run_worker_main(handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    """Standard JSON stdin -> JSON stdout worker runner."""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            raise ValueError("Worker input must be a JSON object")
        result = handler(payload)
        if not isinstance(result, dict):
            result = {"ok": True, "result": result}
        result.setdefault("ok", True)
        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        sys.stdout.flush()
    except Exception as exc:
        err_payload = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1200:],
        }
        sys.stdout.write(json.dumps(err_payload, ensure_ascii=False))
        sys.stdout.flush()
        sys.exit(1)
