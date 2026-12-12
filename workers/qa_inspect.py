"""Phase 5 Worker: Upgraded Editorial Visual QA & Telemetry Inspector (vision_inspect).

Builds a targeted 3x3 contact sheet capturing key moments (0.5s hook, 2.0s title card, cut points,
motion-beat peaks, final CTA) with optional faint 9:16 safe-zone guide lines, runs pixel black-bar
+ FFprobe + LUFS telemetry checks, and scores strictly via NVIDIA Nemotron VL / Gemini Flash on:
FRAMING, SAFE_ZONES, TYPOGRAPHY, COMPLIANCE, and TECHNICAL_TELEMETRY.
Fails closed if vision QA returns unparseable/truncated JSON after retry.
"""

from __future__ import annotations

import io
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from workers.common import (
    call_free_llm,
    encode_image_b64,
    extract_json_object,
    measure_integrated_lufs,
    probe_media,
    resolve_ffmpeg_bin,
    resolve_path,
    run_cmd,
    run_worker_main,
)

REQUIRED_QA_AXES = ("FRAMING", "SAFE_ZONES", "TYPOGRAPHY", "COMPLIANCE", "TECHNICAL_TELEMETRY")


def _select_targeted_timestamps(
    dur: float,
    start_sec: float,
    end_sec: float,
    plan: dict[str, Any],
) -> list[float]:
    lo = start_sec if 0.0 < start_sec < dur else 0.0
    hi = end_sec if lo < end_sec <= dur else dur
    if hi - lo <= 0.15:
        lo, hi = 0.0, max(0.5, dur)

    if start_sec > 0.0 or end_sec > 0.0 or not plan:
        return [round(lo + (hi - lo) * (i + 0.5) / 9.0, 2) for i in range(9)]

    targets: list[float] = []
    for t in (0.5, 2.0, max(0.2, dur - 0.6)):
        if 0.0 <= t <= dur:
            targets.append(round(t, 2))

    for b in plan.get("motion_beats") or []:
        if isinstance(b, dict):
            s = float(b.get("start_sec") or 0.0)
            e = float(b.get("end_sec") or (s + 1.0))
            mid = round(min(dur - 0.1, max(0.1, (s + e) / 2.0)), 2)
            targets.append(mid)

    cursor = 0.0
    if isinstance(plan.get("cold_open"), dict):
        co = plan["cold_open"]
        cursor += max(0.0, float(co.get("end_sec") or 0.0) - float(co.get("start_sec") or 0.0))
        if 0.1 < cursor < dur - 0.1:
            targets.append(round(cursor + 0.15, 2))
    for seg in (plan.get("segments") or [])[:-1]:
        if isinstance(seg, dict):
            cursor += max(0.0, float(seg.get("end_sec") or 0.0) - float(seg.get("start_sec") or 0.0))
            if 0.1 < cursor < dur - 0.1:
                targets.append(round(cursor + 0.15, 2))

    unique: list[float] = []
    for t in sorted(targets):
        if all(abs(t - u) >= 0.25 for u in unique):
            unique.append(t)
        if len(unique) >= 9:
            break

    i = 0
    while len(unique) < 9 and i < 18:
        cand = round(lo + (hi - lo) * ((i + 0.5) / 9.0), 2)
        if all(abs(cand - u) >= 0.20 for u in unique):
            unique.append(cand)
        i += 1
    while len(unique) < 9:
        unique.append(round(lo + (hi - lo) * (len(unique) + 0.5) / 9.0, 2))

    return sorted(unique[:9])


def _pixel_black_bar_check(frame_paths: list[Path]) -> dict[str, Any]:
    if not frame_paths:
        return {"black_bars": "UNKNOWN", "top_pct": 0, "bottom_pct": 0}
    min_top_pct = 100
    min_bot_pct = 100
    for fp in frame_paths[:5]:
        im = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape[0] < 40:
            continue
        h = im.shape[0]
        means = im.mean(axis=1)
        maxes = im.max(axis=1)
        top = 0
        while top < h // 3 and means[top] < 8.0 and maxes[top] < 18:
            top += 1
        bot = 0
        while bot < h // 3 and means[h - 1 - bot] < 8.0 and maxes[h - 1 - bot] < 18:
            bot += 1
        min_top_pct = min(min_top_pct, int(round(100.0 * top / h)))
        min_bot_pct = min(min_bot_pct, int(round(100.0 * bot / h)))
    if min_top_pct == 100:
        min_top_pct, min_bot_pct = 0, 0
    detected = (min_top_pct >= 5) or (min_bot_pct >= 5)
    return {
        "black_bars": "BLACK_BARS_DETECTED" if detected else "BLACK_BARS=NONE",
        "top_pct": min_top_pct,
        "bottom_pct": min_bot_pct,
    }


def _draw_safe_zone_guides(tile: Image.Image) -> Image.Image:
    """Draw faint 9:16 Reels/Shorts/TikTok safe-zone boundaries (top 14%, bottom 22%, right 15%, left 6%)."""
    overlay = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    w, h = tile.size
    x0 = int(w * 0.06)
    x1 = int(w * 0.85)
    y0 = int(h * 0.14)
    y1 = int(h * 0.78)
    d.rectangle([x0, y0, x1, y1], outline=(245, 197, 66, 115), width=2)
    return Image.alpha_composite(tile.convert("RGBA"), overlay).convert("RGB")


def _is_valid_qa_json(obj: dict[str, Any] | None) -> bool:
    if not isinstance(obj, dict):
        return False
    scores = obj.get("scores")
    if not isinstance(scores, dict):
        return False
    return all(isinstance(scores.get(ax), str) and str(scores.get(ax)).strip() for ax in REQUIRED_QA_AXES)


def qa_inspect(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    media_arg = str(payload.get("media_path") or "").strip()
    if not media_arg:
        raise ValueError("Missing required parameter: media_path")
    media_path = resolve_path(media_arg, cwd)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    question = str(payload.get("question") or "Evaluate visual quality, framing, safe zones, typography, and campaign compliance.").strip()
    start_sec = float(payload.get("start_sec") or 0.0)
    end_sec = float(payload.get("end_sec") or 0.0)
    draw_guides = bool(payload.get("draw_safe_zones", True))

    spec_path = resolve_path(str(payload.get("spec_path") or "campaign_spec.json"), cwd)
    spec: dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    plan_path = resolve_path(str(payload.get("edit_plan_path") or "edit_plan.json"), cwd)
    plan: dict[str, Any] = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}

    ext = media_path.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        img_bytes = media_path.read_bytes()
        raw, model_used = call_free_llm(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Strictly report ONLY visible pixels and literal words.\nQuestion: {question}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image_b64(img_bytes)}"}},
                    ],
                }
            ],
            cwd=cwd,
            vision=True,
            max_tokens=1600,
        )
        return {"ok": True, "model_used": model_used, "verdict": "INFO", "analysis": raw}

    probe = probe_media(media_path)
    lufs = measure_integrated_lufs(media_path) if probe["audio_streams"] > 0 else None
    dur = probe["duration_sec"] or 5.0
    timestamps = _select_targeted_timestamps(dur, start_sec, end_sec, plan)

    ff = resolve_ffmpeg_bin()
    with tempfile.TemporaryDirectory(prefix="clipper_qa_") as td:
        tmp = Path(td)
        extracted: list[tuple[float, Path]] = []
        for idx, ts in enumerate(timestamps):
            fp = tmp / f"qa_{idx:02d}.jpg"
            run_cmd(
                [ff, "-nostdin", "-y", "-ss", f"{ts:.2f}", "-i", str(media_path), "-frames:v", "1", "-q:v", "3", str(fp)],
                timeout=30,
            )
            if fp.exists():
                extracted.append((ts, fp))

        if not extracted:
            raise RuntimeError(f"Failed extracting QA frames from {media_path.name}")

        bb_audit = _pixel_black_bar_check([fp for _, fp in extracted])

        first = Image.open(extracted[0][1]).convert("RGB")
        cw = 360
        ch = max(120, int(round(cw * (first.height / max(1, first.width)))))
        is_vertical = first.height > first.width
        cols = 3
        rows = math.ceil(len(extracted) / cols)
        sheet = Image.new("RGB", (cols * cw, rows * ch), (14, 15, 18))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()

        for i, (ts, fp) in enumerate(extracted):
            r, c = divmod(i, cols)
            x0, y0 = c * cw, r * ch
            tile = Image.open(fp).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
            if draw_guides and is_vertical:
                tile = _draw_safe_zone_guides(tile)
            sheet.paste(tile, (x0, y0))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 82, y0 + 26], fill=(0, 0, 0))
            draw.text((x0 + 12, y0 + 10), f"{ts:.1f}s", fill=(245, 197, 66), font=font)

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=86)
        sheet_bytes = buf.getvalue()
        save_sheet_arg = str(payload.get("save_sheet_path") or "").strip()
        if save_sheet_arg:
            save_sheet_p = resolve_path(save_sheet_arg, cwd)
            save_sheet_p.parent.mkdir(parents=True, exist_ok=True)
            save_sheet_p.write_bytes(sheet_bytes)
        sheet_b64 = encode_image_b64(sheet_bytes)

    tech_issues: list[str] = []
    if bb_audit["black_bars"] != "BLACK_BARS=NONE":
        tech_issues.append(f"Black bars detected (top={bb_audit['top_pct']}%, bottom={bb_audit['bottom_pct']}%)")
    if probe["video_streams"] != 1:
        tech_issues.append(f"Expected 1 video stream, found {probe['video_streams']}")
    if probe["video_codec"] not in {"h264", "libx264"} or probe["pix_fmt"] != "yuv420p":
        tech_issues.append(f"Expected h264 yuv420p, got {probe['video_codec']} {probe['pix_fmt']}")
    bounds = spec.get("duration_bounds") or {}
    if bounds:
        mn, mx = float(bounds.get("min_sec") or 0), float(bounds.get("max_sec") or 9999)
        if not (mn - 0.2 <= dur <= mx + 0.2):
            tech_issues.append(f"Duration {dur:.2f}s outside campaign bounds [{mn}s..{mx}s]")
    if lufs is not None and not (-16.5 <= lufs <= -11.5):
        tech_issues.append(f"Loudness {lufs} LUFS outside -14 LUFS +/-2.5dB target")

    mandatory_texts = [o.get("text") for o in (spec.get("mandatory_overlays") or []) if isinstance(o, dict) and o.get("text")]
    qa_prompt = (
        "You are a strict short-form video QA supervisor inspecting a 3x3 contact sheet "
        "(yellow box = 9:16 platform safe zone). Report ONLY what is visibly rendered in the pixels.\n"
        f"User question: {question}\n"
        f"Mandatory overlays: {mandatory_texts}\n"
        f"Telemetry: {json.dumps({**probe, 'integrated_lufs': lufs, **bb_audit})}\n\n"
        "OUTPUT RULES (STRICT): Output ONLY compact raw JSON starting with { and ending with }. "
        "Zero markdown fences, zero reasoning preamble, keep each value under 14 words.\n"
        '{"verdict":"PASS|FAIL","visible_overlay_text":"exact text or OVERLAY_TEXT=NONE",'
        '"scores":{"FRAMING":"PASS|FAIL - short reason","SAFE_ZONES":"PASS|FAIL - short reason",'
        '"TYPOGRAPHY":"PASS|FAIL - short reason","COMPLIANCE":"PASS|FAIL - short reason",'
        '"TECHNICAL_TELEMETRY":"PASS|FAIL - short reason"},"summary":"concise visual answer","fixes":[]}'
    )

    retry_prompt = (
        "Output ONLY a single-line minified raw JSON object (no markdown, no explanation, start with { end with }) "
        "auditing this 3x3 contact sheet (yellow box = safe zone). "
        f"Mandatory overlays: {mandatory_texts}. Telemetry: {json.dumps({**probe, 'integrated_lufs': lufs, **bb_audit})}. "
        'Exact keys required: {"verdict":"PASS|FAIL","visible_overlay_text":"...","scores":'
        '{"FRAMING":"PASS|FAIL - reason","SAFE_ZONES":"PASS|FAIL - reason","TYPOGRAPHY":"PASS|FAIL - reason",'
        '"COMPLIANCE":"PASS|FAIL - reason","TECHNICAL_TELEMETRY":"PASS|FAIL - reason"},"summary":"...","fixes":[]}'
    )

    model_used = "vision_qa_unavailable"
    qa_parsed: dict[str, Any] | None = None
    raw_ans = ""
    attempts = [
        (qa_prompt, 0.1),
        (retry_prompt, 0.0),
    ]
    for prompt_txt, temp in attempts:
        try:
            raw_ans, model_used = call_free_llm(
                messages=[
                    {
                        "role": "system",
                        "content": "Return ONLY compact raw JSON with zero markdown fences and zero prose.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_txt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{sheet_b64}"}},
                        ],
                    },
                ],
                cwd=cwd,
                vision=True,
                max_tokens=2400,
                temperature=temp,
            )
            cand = extract_json_object(raw_ans)
            if _is_valid_qa_json(cand):
                qa_parsed = cand
                break
        except Exception as exc:
            raw_ans = str(exc)

    if qa_parsed:
        scores = qa_parsed.get("scores") or {}
        axis_failed = any(str(scores.get(ax, "")).strip().upper().startswith("FAIL") for ax in REQUIRED_QA_AXES)
        v_llm = str(qa_parsed.get("verdict") or "FAIL").strip().upper()
        verdict = "FAIL" if (v_llm == "FAIL" or axis_failed or tech_issues) else "PASS"
        fixes = list(qa_parsed.get("fixes") or []) + tech_issues
        return {
            "ok": True,
            "model_used": model_used,
            "verdict": verdict,
            "timestamps_sampled": timestamps,
            "black_bar_audit": bb_audit,
            "telemetry": {**probe, "integrated_lufs": lufs},
            "visible_overlay_text": qa_parsed.get("visible_overlay_text", ""),
            "scores": scores,
            "summary": qa_parsed.get("summary", ""),
            "fixes": fixes,
        }

    # Fail closed: never silently PASS when vision QA returns unparseable/truncated JSON
    fail_fixes = ["Vision QA returned unparseable/truncated JSON"] + tech_issues
    return {
        "ok": True,
        "model_used": model_used,
        "verdict": "FAIL",
        "timestamps_sampled": timestamps,
        "black_bar_audit": bb_audit,
        "telemetry": {**probe, "integrated_lufs": lufs},
        "visible_overlay_text": "",
        "scores": {},
        "summary": raw_ans[:1200],
        "fixes": fail_fixes,
    }


if __name__ == "__main__":
    run_worker_main(qa_inspect)
