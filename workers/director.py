"""Phase 2 Worker: Windowed Map-Reduce Highlight Director -> Word-Boundary-Snapped edit_plan.json.

Scans full transcripts (any length) against campaign_spec.json, finds top standalone hooks or
multi-part mergeable stories (setup -> tension -> payoff), snaps every cut to exact Whisper word
boundaries, schedules J-cuts, pause compression, motion_beats every 3-5s, and compliance overlays.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from workers.common import (
    call_free_llm,
    extract_json_object,
    resolve_path,
    run_worker_main,
)
from workers.subtitles import format_clock


def _snap_to_word_boundary(ts: float, words: list[dict[str, Any]], is_start: bool) -> float:
    """Snap a cut timestamp to the nearest Whisper word start/end so cuts never slice mid-word."""
    if not words:
        return round(max(0.0, ts), 3)
    best_t = ts
    best_dist = 1e9
    for w in words:
        cand = float(w["start"] if is_start else w["end"])
        dist = abs(cand - ts)
        if dist < best_dist:
            best_dist = dist
            best_t = cand
    if best_dist <= 1.2:
        pad = -0.04 if is_start else 0.05
        return round(max(0.0, best_t + pad), 3)
    return round(max(0.0, ts), 3)


def _normalize_sfx_cues(raw_cues: Any) -> list[dict[str, Any]]:
    """Standardize LLM or fallback SFX cues to {type, time_sec, volume_db}."""
    if not isinstance(raw_cues, list):
        return []
    out: list[dict[str, Any]] = []
    for cue in raw_cues:
        if not isinstance(cue, dict):
            continue
        t_raw = cue.get("time_sec")
        if t_raw is None:
            t_raw = cue.get("at_sec")
        if t_raw is None:
            t_raw = cue.get("start_sec")
        t_sec = round(max(0.0, float(t_raw if t_raw is not None else 0.0)), 3)

        if cue.get("volume_db") is not None:
            vol_db = float(cue["volume_db"])
        elif cue.get("volume") is not None:
            lin = max(0.01, min(1.0, float(cue["volume"])))
            vol_db = round(20.0 * math.log10(lin), 1)
        else:
            vol_db = -15.0
        vol_db = round(max(-30.0, min(-6.0, vol_db)), 1)

        out.append(
            {
                "type": str(cue.get("type") or "whoosh_subtle").strip() or "whoosh_subtle",
                "time_sec": t_sec,
                "volume_db": vol_db,
            }
        )
    return out


def _load_transcript_data(cwd: Path, transcript_arg: str) -> tuple[dict[str, Any], list[str]]:
    p = resolve_path(transcript_arg, cwd)
    if not p.exists():
        alt = resolve_path("transcript.txt" if p.suffix == ".json" else "transcript_words.json", cwd)
        if alt.exists():
            p = alt
        else:
            raise FileNotFoundError(f"Transcript file not found: {p}")

    if p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        segs = doc.get("segments") or []
        lines = [
            f"[{format_clock(s['start'])}-{format_clock(s['end'])} | {int(s['start'])}s-{int(s['end'])}s] {s['text']}"
            for s in segs
            if str(s.get("text") or "").strip()
        ]
        return doc, lines

    raw_lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    return {
        "media_path": "",
        "duration_sec": 0.0,
        "words": [],
        "segments": [],
        "silences": [],
        "energy_peaks_sec": [],
    }, raw_lines


def _build_default_motion_beats(
    total_dur: float,
    hook_text: str,
    cta_text: str,
) -> list[dict[str, Any]]:
    beats: list[dict[str, Any]] = [
        {
            "type": "hook_title_card",
            "start_sec": 0.0,
            "end_sec": min(2.4, max(1.5, total_dur * 0.25)),
            "title": hook_text[:48] or "Watch closely",
            "subtitle": "",
            "placement": "upper_safe_zone",
        }
    ]
    t = 4.0
    toggle = 0
    while t + 1.8 < total_dur - 1.5:
        if toggle % 2 == 0:
            beats.append(
                {
                    "type": "zoom_punch",
                    "start_sec": round(t, 2),
                    "end_sec": round(min(t + 1.6, total_dur - 0.5), 2),
                    "scale": 1.06,
                }
            )
        else:
            beats.append(
                {
                    "type": "stat_callout",
                    "start_sec": round(t, 2),
                    "end_sec": round(min(t + 2.2, total_dur - 0.5), 2),
                    "label": "KEY MOMENT",
                    "text": hook_text[:34] or "Key Beat",
                    "placement": "upper_safe_zone",
                }
            )
        t += 4.2
        toggle += 1

    if cta_text and total_dur >= 4.0:
        beats.append(
            {
                "type": "cta_end_card",
                "start_sec": round(max(0.0, total_dur - 2.2), 2),
                "end_sec": round(total_dur, 2),
                "title": cta_text[:48],
                "placement": "lower_safe_zone",
            }
        )
    return beats


def _fallback_edit_plan(
    doc: dict[str, Any],
    spec: dict[str, Any],
    media_path: str,
    target_dur: float,
) -> dict[str, Any]:
    dur = float(doc.get("duration_sec") or 0.0)
    words = doc.get("words") or []
    segs = doc.get("segments") or []
    peaks = doc.get("energy_peaks_sec") or []

    bounds = spec.get("duration_bounds") or {}
    min_s = float(bounds.get("min_sec") or 8.0)
    max_s = float(bounds.get("max_sec") or 60.0)
    want = max(min_s, min(max_s, target_dur))
    if dur > 0:
        want = min(want, dur)

    start_s = 0.0
    if peaks and dur > want + 2.0:
        cand = max(0.0, float(peaks[0]) - 2.0)
        start_s = min(cand, max(0.0, dur - want))
    end_s = min(dur if dur > 0 else want, start_s + want)
    start_s = _snap_to_word_boundary(start_s, words, is_start=True)
    end_s = _snap_to_word_boundary(end_s, words, is_start=False)
    if end_s - start_s < 2.0:
        end_s = round(start_s + max(2.0, want), 2)

    hook_text = (segs[0]["text"][:42] if segs else spec.get("campaign_name") or "Watch This")
    mandatory = spec.get("mandatory_overlays") or []
    cta_text = mandatory[0]["text"] if mandatory else ""
    total_out = round(end_s - start_s, 2)

    return {
        "source_media": media_path or str(doc.get("media_path") or ""),
        "editing_profile": spec.get("editing_profile") or "clean_editorial",
        "story_title": hook_text,
        "cold_open": None,
        "segments": [
            {
                "source_media": media_path or str(doc.get("media_path") or ""),
                "start_sec": start_s,
                "end_sec": end_s,
                "role": "main",
                "j_cut_ms": 0,
            }
        ],
        "pacing": {
            "compress_silences": True,
            "max_pause_sec": 0.35,
            "target_breath_sec": 0.12,
        },
        "motion_beats": _build_default_motion_beats(total_out, hook_text, cta_text),
        "sfx_cues": [{"type": "whoosh_subtle", "time_sec": 0.0, "volume_db": -15.0}],
        "compliance_overlays": mandatory,
        "top_candidates": [
            {
                "rank": 1,
                "title": hook_text,
                "start_sec": start_s,
                "end_sec": end_s,
                "reason": "Highest audio energy / clean continuous segment",
            }
        ],
    }


def analyze_transcript(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    transcript_arg = str(payload.get("transcript_path") or "transcript_words.json").strip()
    spec_arg = str(payload.get("spec_path") or "campaign_spec.json").strip()
    out_plan_arg = str(payload.get("output_plan") or "edit_plan.json").strip()
    media_override = str(payload.get("media_path") or "").strip()
    focus = str(payload.get("focus") or "viral high-retention hooks, emotional peaks, and clean narrative arcs").strip()

    doc, lines = _load_transcript_data(cwd, transcript_arg)
    words = doc.get("words") or []
    media_path = media_override or str(doc.get("media_path") or "")

    spec: dict[str, Any] = {}
    spec_path = resolve_path(spec_arg, cwd)
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))

    bounds = spec.get("duration_bounds") or {}
    min_s = float(bounds.get("min_sec") or 8.0)
    max_s = float(bounds.get("max_sec") or 60.0)
    target_dur = float(payload.get("target_duration_sec") or bounds.get("target_sec") or min(30.0, max_s))
    banned = (spec.get("prohibited") or {}).get("banned_words") or []

    plan = _fallback_edit_plan(doc, spec, media_path, target_dur)
    model_used = "deterministic_fallback"

    if lines:
        windows: list[str] = []
        cur_buf: list[str] = []
        cur_len = 0
        for ln in lines:
            if cur_len + len(ln) + 1 > 12_000 and cur_buf:
                windows.append("\n".join(cur_buf))
                cur_buf = []
                cur_len = 0
            cur_buf.append(ln)
            cur_len += len(ln) + 1
        if cur_buf:
            windows.append("\n".join(cur_buf))

        sys_prompt = (
            "You are a senior short-form viral video director. Analyze timestamped transcripts and produce a "
            "tight, story-driven edit_plan JSON (setup -> tension -> payoff) strictly obeying duration bounds "
            "and prohibited words."
        )

        transcript_for_final = windows[0]
        if len(windows) > 1:
            collected: list[str] = []
            for idx, wtxt in enumerate(windows[:10], 1):
                try:
                    ans, model_used = call_free_llm(
                        messages=[
                            {"role": "system", "content": sys_prompt},
                            {
                                "role": "user",
                                "content": (
                                    f"Section {idx}/{min(len(windows), 10)}. Extract the 2 strongest ~{int(target_dur)}s "
                                    f"moments for focus '{focus}'. Banned words: {banned}. "
                                    f"Cite exact seconds from lines.\n\n{wtxt}"
                                ),
                            },
                        ],
                        cwd=cwd,
                        max_tokens=900,
                    )
                    collected.append(f"=== Section {idx} ===\n{ans}")
                except Exception:
                    continue
            if collected:
                transcript_for_final = "\n\n".join(collected)[:14_000]

        director_prompt = f"""Build an editor-grade short-form edit_plan JSON from the transcript below.
Constraints:
- Focus: {focus}
- Duration bounds: min={min_s}s, max={max_s}s, target~={target_dur}s
- Editing profile: {spec.get('editing_profile', 'clean_editorial')}
- Banned words (NEVER include segments containing these): {banned}
- Mandatory campaign overlays: {[o.get('text') for o in (spec.get('mandatory_overlays') or [])]}

Return ONLY valid JSON matching this schema:
{{
  "story_title": "short catchy title <= 42 chars",
  "cold_open": {{"start_sec": 0.0, "end_sec": 2.0, "reason": "optional high-tension tease"}} or null,
  "segments": [
    {{"start_sec": 12.0, "end_sec": 24.5, "role": "setup|tension|payoff", "j_cut_ms": 100}}
  ],
  "pacing": {{
    "compress_silences": true,
    "max_pause_sec": 0.35,
    "target_breath_sec": 0.12
  }},
  "motion_beats": [
    {{"type": "hook_title_card|stat_callout|quote_pop|zoom_punch|cta_end_card", "start_sec": 0.0, "end_sec": 2.4, "title": "short text", "subtitle": "", "scale": 1.06}}
  ],
  "sfx_cues": [{{"type": "whoosh_subtle|pop_subtle|riser_subtle", "time_sec": 0.0, "volume_db": -15.0}}],
  "top_candidates": [
    {{"rank": 1, "title": "...", "start_sec": 12.0, "end_sec": 24.5, "reason": "..."}}
  ]
}}

Transcript / Section Highlights:
{transcript_for_final}"""

        try:
            raw_reply, model_used = call_free_llm(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": director_prompt},
                ],
                cwd=cwd,
                max_tokens=2000,
                temperature=0.2,
            )
            parsed = extract_json_object(raw_reply)
            if parsed and isinstance(parsed.get("segments"), list) and parsed["segments"]:
                snapped_segs: list[dict[str, Any]] = []
                total_len = 0.0
                for idx, sg in enumerate(parsed["segments"]):
                    if not isinstance(sg, dict):
                        continue
                    s_raw = float(sg.get("start_sec") or 0.0)
                    e_raw = float(sg.get("end_sec") or (s_raw + 5.0))
                    if e_raw <= s_raw + 0.5:
                        continue
                    s_snap = _snap_to_word_boundary(s_raw, words, is_start=True)
                    e_snap = _snap_to_word_boundary(e_raw, words, is_start=False)
                    if e_snap <= s_snap + 0.5:
                        s_snap, e_snap = round(s_raw, 3), round(e_raw, 3)
                    jcut = int(sg.get("j_cut_ms") or (100 if idx > 0 else 0))
                    jcut = max(0, min(150, jcut)) if idx > 0 else 0
                    snapped_segs.append(
                        {
                            "source_media": str(sg.get("source_media") or media_path),
                            "start_sec": s_snap,
                            "end_sec": e_snap,
                            "role": str(sg.get("role") or "main"),
                            "j_cut_ms": jcut,
                        }
                    )
                    total_len += e_snap - s_snap

                if snapped_segs:
                    cold = parsed.get("cold_open")
                    clean_cold = None
                    if isinstance(cold, dict) and cold.get("end_sec") is not None:
                        cs = _snap_to_word_boundary(float(cold.get("start_sec") or 0.0), words, True)
                        ce = _snap_to_word_boundary(float(cold.get("end_sec") or (cs + 2.0)), words, False)
                        if 1.0 <= (ce - cs) <= 3.0:
                            clean_cold = {
                                "source_media": media_path,
                                "start_sec": cs,
                                "end_sec": ce,
                                "reason": str(cold.get("reason") or "High-tension tease"),
                            }
                            total_len += ce - cs

                    beats = parsed.get("motion_beats") if isinstance(parsed.get("motion_beats"), list) else []
                    if not beats:
                        mandatory = spec.get("mandatory_overlays") or []
                        cta = mandatory[0]["text"] if mandatory else ""
                        beats = _build_default_motion_beats(total_len, str(parsed.get("story_title") or "Watch This"), cta)
                    else:
                        cta_win = min(2.4, max(2.0, total_len * 0.20)) if total_len >= 4.0 else max(1.2, total_len * 0.35)
                        for b in beats:
                            if isinstance(b, dict) and b.get("type") == "cta_end_card":
                                b["start_sec"] = round(max(0.0, total_len - cta_win), 2)
                                b["end_sec"] = round(total_len, 2)

                    raw_pacing = parsed.get("pacing") if isinstance(parsed.get("pacing"), dict) else {}
                    max_pause = float(
                        raw_pacing.get("max_pause_sec")
                        or raw_pacing.get("compress_silences_over_sec")
                        or 0.35
                    )
                    target_breath = float(raw_pacing.get("target_breath_sec") or 0.12)

                    plan = {
                        "source_media": media_path,
                        "editing_profile": spec.get("editing_profile") or "clean_editorial",
                        "story_title": str(parsed.get("story_title") or "Highlight Clip")[:64],
                        "cold_open": clean_cold,
                        "segments": snapped_segs,
                        "pacing": {
                            "compress_silences": bool(raw_pacing.get("compress_silences", True)),
                            "max_pause_sec": round(max(0.25, max_pause), 2),
                            "target_breath_sec": round(max(0.06, target_breath), 2),
                        },
                        "motion_beats": beats,
                        "sfx_cues": _normalize_sfx_cues(parsed.get("sfx_cues")),
                        "compliance_overlays": spec.get("mandatory_overlays") or [],
                        "top_candidates": parsed.get("top_candidates") if isinstance(parsed.get("top_candidates"), list) else [],
                    }
        except Exception as exc:
            model_used = f"deterministic_fallback ({exc})"

    out_plan = resolve_path(out_plan_arg, cwd)
    out_plan.parent.mkdir(parents=True, exist_ok=True)
    out_plan.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    est_dur = round(
        sum(float(s["end_sec"]) - float(s["start_sec"]) for s in plan["segments"])
        + ((float(plan["cold_open"]["end_sec"]) - float(plan["cold_open"]["start_sec"])) if plan.get("cold_open") else 0.0),
        2,
    )
    return {
        "ok": True,
        "edit_plan_path": str(out_plan),
        "model_used": model_used,
        "story_title": plan["story_title"],
        "estimated_duration_sec": est_dur,
        "segment_count": len(plan["segments"]),
        "has_cold_open": plan.get("cold_open") is not None,
        "motion_beats_count": len(plan["motion_beats"]),
        "top_candidates": plan.get("top_candidates", [])[:5],
    }


if __name__ == "__main__":
    run_worker_main(analyze_transcript)
