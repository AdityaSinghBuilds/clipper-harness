"""Phase 4 Worker: Deterministic Virtual-Clock Playwright/Chromium RGBA Motion Overlay & FFmpeg Compositor.

Renders ONLY the transparent editorial overlay layer (KineticCaptions, HookTitleCard, CalloutCard,
CtaEndCard, ComplianceLayer, Timeline Progress Bar) via headless Chromium using strict virtual-clock
stepping (1000/fps ms per frame) and omit_background=True RGBA PNG capture, then composites cleanly
onto the FFmpeg base video in a single pass using overlay=format=auto:eof_action=pass.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from workers.common import (
    probe_media,
    resolve_ffmpeg_bin,
    resolve_path,
    run_cmd,
    run_worker_main,
)


def _remap_words_to_assembled_timeline(
    words: list[dict[str, Any]],
    plan: dict[str, Any],
) -> list[dict[str, Any]]:
    """Remap source-media word timestamps onto the assembled video timeline with cut-boundary tags."""
    if not words:
        return []

    timeline_entries = plan.get("assembled_timeline")
    if isinstance(timeline_entries, list) and timeline_entries:
        remapped: list[dict[str, Any]] = []
        for seg_idx, entry in enumerate(timeline_entries):
            if not isinstance(entry, dict):
                continue
            s_cut = float(entry.get("source_start") or 0.0)
            e_cut = float(entry.get("source_end") or s_cut)
            out_s = float(entry.get("out_start") or 0.0)
            seg_dur = max(0.0, float(entry.get("out_end") or (out_s + (e_cut - s_cut))) - out_s)
            first_in_seg = True
            for w in words:
                ws = float(w.get("start") or 0.0)
                we = float(w.get("end") or ws)
                if we <= s_cut or ws >= e_cut:
                    continue
                txt = str(w.get("word") or "").strip()
                if not txt:
                    continue
                ns = max(0.0, ws - s_cut) + out_s
                ne = min(seg_dur, max(ws - s_cut + 0.08, we - s_cut)) + out_s
                remapped.append(
                    {
                        "word": txt,
                        "start": round(ns, 3),
                        "end": round(ne, 3),
                        "segment_idx": seg_idx,
                        "break_before": first_in_seg,
                    }
                )
                first_in_seg = False
        return remapped

    cuts: list[tuple[float, float]] = []
    if isinstance(plan.get("cold_open"), dict):
        co = plan["cold_open"]
        cuts.append((float(co.get("start_sec") or 0.0), float(co.get("end_sec") or 2.0)))
    for seg in plan.get("segments") or []:
        if isinstance(seg, dict):
            cuts.append((float(seg.get("start_sec") or 0.0), float(seg.get("end_sec") or 5.0)))

    if not cuts:
        out: list[dict[str, Any]] = []
        for idx, w in enumerate(words):
            txt = str(w.get("word") or "").strip()
            if not txt:
                continue
            out.append(
                {
                    "word": txt,
                    "start": round(float(w.get("start") or 0.0), 3),
                    "end": round(float(w.get("end") or 0.0), 3),
                    "segment_idx": 0,
                    "break_before": idx == 0,
                }
            )
        return out

    remapped = []
    cursor = 0.0
    for seg_idx, (s_cut, e_cut) in enumerate(cuts):
        seg_dur = max(0.0, e_cut - s_cut)
        first_in_seg = True
        for w in words:
            ws = float(w.get("start") or 0.0)
            we = float(w.get("end") or ws)
            if we <= s_cut or ws >= e_cut:
                continue
            txt = str(w.get("word") or "").strip()
            if not txt:
                continue
            ns = max(0.0, ws - s_cut) + cursor
            ne = min(seg_dur, max(ws - s_cut + 0.08, we - s_cut)) + cursor
            remapped.append(
                {
                    "word": txt,
                    "start": round(ns, 3),
                    "end": round(ne, 3),
                    "segment_idx": seg_idx,
                    "break_before": first_in_seg,
                }
            )
            first_in_seg = False
        cursor += seg_dur
    return remapped


def _anchor_motion_beats(
    raw_beats: list[dict[str, Any]],
    duration_sec: float,
) -> list[dict[str, Any]]:
    """Anchor cta_end_card cleanly to the final 2.0-2.4s of actual assembled duration_sec."""
    anchored: list[dict[str, Any]] = []
    cta_window = min(2.4, max(2.0, duration_sec * 0.20)) if duration_sec >= 4.0 else max(1.2, duration_sec * 0.35)
    cta_start = round(max(0.0, duration_sec - cta_window), 3)
    cta_end = round(duration_sec, 3)

    for b in raw_beats:
        if not isinstance(b, dict):
            continue
        item = dict(b)
        if item.get("type") == "cta_end_card":
            item["start_sec"] = cta_start
            item["end_sec"] = cta_end
        else:
            s = max(0.0, float(item.get("start_sec") or 0.0))
            e = min(duration_sec, float(item.get("end_sec") or (s + 2.0)))
            if e <= s + 0.15:
                continue
            item["start_sec"] = round(s, 3)
            item["end_sec"] = round(e, 3)
        anchored.append(item)
    return anchored


def render_motion_overlay(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    base_arg = str(payload.get("base_video_path") or payload.get("video_path") or "assembled_base.mp4").strip()
    base_path = resolve_path(base_arg, cwd)
    if not base_path.exists():
        raise FileNotFoundError(f"Base video not found: {base_path}")

    plan_path = resolve_path(str(payload.get("edit_plan_path") or "edit_plan.json"), cwd)
    plan: dict[str, Any] = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else {}

    words_path = resolve_path(str(payload.get("transcript_path") or "transcript_words.json"), cwd)
    words_raw: list[dict[str, Any]] = []
    if words_path.exists():
        try:
            wdoc = json.loads(words_path.read_text(encoding="utf-8"))
            words_raw = wdoc.get("words") or [] if isinstance(wdoc, dict) else (wdoc if isinstance(wdoc, list) else [])
        except Exception:
            words_raw = []

    spec_path = resolve_path(str(payload.get("spec_path") or "campaign_spec.json"), cwd)
    spec: dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}

    quality = str(payload.get("quality") or "final").strip().lower()
    if quality == "draft":
        render_w, render_h = 540, 960
        fps = int(payload.get("fps") or 15)
        scale = 0.5
    else:
        render_w, render_h = 1080, 1920
        fps = int(payload.get("fps") or 30)
        scale = 1.0
    fps = max(10, min(60, fps))

    show_safe_guides = bool(payload.get("show_safe_guides", False))
    enable_captions = bool(payload.get("enable_captions", not (spec.get("audio_policy") or {}).get("mute_original", False)))
    out_path = resolve_path(str(payload.get("output_path") or "final_clip.mp4"), cwd)

    base_probe = probe_media(base_path)
    duration_sec = float(payload.get("duration_sec") or base_probe["duration_sec"] or 5.0)
    total_frames = max(1, int(round(duration_sec * fps)))

    remapped_words = _remap_words_to_assembled_timeline(words_raw, plan) if enable_captions else []
    motion_beats = _anchor_motion_beats(plan.get("motion_beats") or [], duration_sec)

    # Merge compliance overlays from both edit_plan and campaign_spec (deduplicated by text)
    seen_ov: set[str] = set()
    compliance_overlays: list[dict[str, Any]] = []
    for src_list in (plan.get("compliance_overlays") or [], spec.get("mandatory_overlays") or []):
        for item in src_list:
            if isinstance(item, dict):
                txt = str(item.get("text") or "").strip()
                if txt and txt.lower() not in seen_ov:
                    seen_ov.add(txt.lower())
                    compliance_overlays.append(item)

    template_path = Path(__file__).resolve().parent / "templates" / "overlay.html"
    if not template_path.exists():
        raise FileNotFoundError(f"Overlay template missing: {template_path}")

    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory(prefix="clipper_overlay_") as td:
        frames_dir = Path(td)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page(
                viewport={"width": render_w, "height": render_h},
                device_scale_factor=1,
            )
            page.goto(template_path.as_uri(), wait_until="load")
            page.evaluate(
                "window.__initOverlay",
                {
                    "scale": scale,
                    "show_safe_guides": show_safe_guides,
                    "total_duration_sec": round(duration_sec, 3),
                    "words": remapped_words,
                    "motion_beats": motion_beats,
                    "compliance_overlays": compliance_overlays,
                },
            )

            step_ms = 1000.0 / float(fps)
            for f_idx in range(total_frames):
                t_ms = f_idx * step_ms
                page.evaluate("window.__setTimeMs", t_ms)
                frame_file = frames_dir / f"frame_{f_idx:05d}.png"
                page.screenshot(path=str(frame_file), type="png", omit_background=True)

            browser.close()

        ff = resolve_ffmpeg_bin()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ov_filter = "[1:v]scale=1080:1920:flags=lanczos[ov];[0:v][ov]overlay=0:0:format=auto:eof_action=pass[vout]"
        if render_w == 1080 and render_h == 1920:
            ov_filter = "[0:v][1:v]overlay=0:0:format=auto:eof_action=pass[vout]"

        cmd = [
            ff,
            "-nostdin",
            "-y",
            "-i",
            str(base_path),
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%05d.png"),
            "-filter_complex",
            ov_filter,
            "-map",
            "[vout]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "fast" if quality == "final" else "ultrafast",
            "-crf",
            "18" if quality == "final" else "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        res = run_cmd(cmd, timeout=300)
        if res.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg overlay composite failed: {(res.stderr or '')[-600:]}")

    out_probe = probe_media(out_path)
    return {
        "ok": True,
        "output_path": str(out_path),
        "quality": quality,
        "overlay_resolution": f"{render_w}x{render_h}",
        "overlay_fps": fps,
        "frames_rendered": total_frames,
        "caption_words_used": len(remapped_words),
        "motion_beats_rendered": len(motion_beats),
        "compliance_overlays_rendered": [o.get("text") for o in compliance_overlays],
        "telemetry": out_probe,
    }


if __name__ == "__main__":
    run_worker_main(render_motion_overlay)
