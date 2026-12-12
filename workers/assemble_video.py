"""Phase 3 Worker: Editorial Base Video Assembler & Audio Master (assemble_base_video).

Executes edit_plan.json in FFmpeg with zero lip-sync or caption drift:
- Cuts & merges optional cold_open + ordered segments (supporting pre-reframed per-segment clips).
- Honors edit_plan.json pacing (compresses dead pauses >0.35s down to ~0.12s breaths using
  transcript_words.json silences) and writes the exact assembled_timeline back into edit_plan.json
  so motion_overlay.py keeps captions locked to the millisecond.
- Implements true duration-preserving J-cuts: video stays at exact [start_sec, end_sec] while
  incoming audio pulls j_cut_ms of pre-roll and crossfades under the previous tail via adelay+amix
  so total audio duration == total video duration (zero cumulative lip-sync drift).
- Synthesizes and mixes subtle procedural local FFmpeg lavfi SFX (whoosh_subtle, pop_subtle,
  riser_subtle) at edit_plan.json sfx_cues timestamps (supporting time_sec/at_sec/start_sec and
  volume_db or linear volume).
- Applies subtle emphasis punch-in zooms (1.0x -> 1.07x) on zoom_punch motion beats and masters
  audio in a single clean filtergraph (highpass=80, acompressor, -14 LUFS loudnorm, BGM ducking).
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

from workers.common import (
    measure_integrated_lufs,
    probe_media,
    resolve_ffmpeg_bin,
    resolve_path,
    run_cmd,
    run_worker_main,
)


def _build_zoom_vf(motion_beats: list[dict[str, Any]], width: int = 1080, height: int = 1920) -> str:
    """Build an FFmpeg scale+crop punch-in zoom expression (1.0x -> 1.07x) on zoom_punch beats."""
    zoom_beats = [b for b in motion_beats if isinstance(b, dict) and b.get("type") == "zoom_punch"]
    if not zoom_beats:
        return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps=30,setsar=1"

    expr_parts: list[str] = []
    for b in zoom_beats[:6]:
        s = float(b.get("start_sec") or 0.0)
        e = float(b.get("end_sec") or (s + 1.5))
        sc = max(1.02, min(1.10, float(b.get("scale") or 1.07)))
        delta = round(sc - 1.0, 3)
        dur = max(0.2, round(e - s, 3))
        expr_parts.append(f"if(between(t,{s:.2f},{e:.2f}),{delta}*sin(PI*(t-{s:.2f})/{dur:.2f}),0)")

    zoom_expr = "1+" + "+".join(expr_parts)
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
        f"scale=w='trunc({width}*({zoom_expr})/2)*2':h='trunc({height}*({zoom_expr})/2)*2':eval=frame,"
        f"crop={width}:{height},fps=30,setsar=1"
    )


def _apply_silence_compression(
    raw_cuts: list[dict[str, Any]],
    silences: list[dict[str, Any]],
    pacing: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Split cuts around internal dead pauses > max_pause_sec, leaving natural ~0.12s breaths."""
    compress = bool(pacing.get("compress_silences", True))
    if not compress or not silences:
        return raw_cuts, 0

    max_pause = max(
        0.25,
        float(
            pacing.get("max_pause_sec")
            or pacing.get("compress_silences_over_sec")
            or 0.35
        ),
    )
    target_breath = max(0.06, min(max_pause * 0.7, float(pacing.get("target_breath_sec") or 0.12)))
    half_breath = target_breath / 2.0

    clean_sil: list[tuple[float, float]] = []
    for s in silences:
        if not isinstance(s, dict):
            continue
        ss = float(s.get("start") or 0.0)
        se = float(s.get("end") or ss)
        if se - ss > max_pause:
            clean_sil.append((ss, se))
    clean_sil.sort(key=lambda x: x[0])

    if not clean_sil:
        return raw_cuts, 0

    out_cuts: list[dict[str, Any]] = []
    compressed_count = 0

    for cut in raw_cuts:
        os_s = float(cut["orig_start"])
        os_e = float(cut["orig_end"])
        offset = float(cut["clip_start"]) - os_s

        interior: list[tuple[float, float]] = [
            (ss, se)
            for ss, se in clean_sil
            if ss > os_s + 0.12 and se < os_e - 0.12 and (se - ss) > max_pause
        ]
        if not interior:
            out_cuts.append(cut)
            continue

        cur_orig = os_s
        first_sub = True
        for ss, se in interior:
            keep_end = ss + half_breath
            next_start = se - half_breath
            if keep_end - cur_orig >= 0.25 and next_start > keep_end + 0.08:
                out_cuts.append(
                    {
                        **cut,
                        "orig_start": round(cur_orig, 3),
                        "orig_end": round(keep_end, 3),
                        "clip_start": round(cur_orig + offset, 3),
                        "clip_end": round(keep_end + offset, 3),
                        "j_cut_ms": cut["j_cut_ms"] if first_sub else 0,
                    }
                )
                first_sub = False
                cur_orig = next_start
                compressed_count += 1

        if os_e - cur_orig >= 0.25:
            out_cuts.append(
                {
                    **cut,
                    "orig_start": round(cur_orig, 3),
                    "orig_end": round(os_e, 3),
                    "clip_start": round(cur_orig + offset, 3),
                    "clip_end": round(os_e + offset, 3),
                    "j_cut_ms": cut["j_cut_ms"] if first_sub else 0,
                }
            )
        elif first_sub:
            out_cuts.append(cut)

    return out_cuts, compressed_count


def _parse_sfx_cue(cue: dict[str, Any]) -> tuple[float, str, float | None]:
    """Parse SFX cue timestamp (time_sec > at_sec > start_sec > 0.0) and loudness (volume_db or linear volume)."""
    t_raw = cue.get("time_sec")
    if t_raw is None:
        t_raw = cue.get("at_sec")
    if t_raw is None:
        t_raw = cue.get("start_sec")
    t_sec = float(t_raw) if t_raw is not None else 0.0

    ctype = str(cue.get("type") or "whoosh_subtle")

    vdb: float | None = None
    if cue.get("volume_db") is not None:
        vdb = float(cue["volume_db"])
    elif cue.get("volume") is not None:
        lin = max(0.01, min(1.0, float(cue["volume"])))
        vdb = round(20.0 * math.log10(lin), 2)

    return t_sec, ctype, vdb


def _synthesize_sfx_wav(ff: str, cue_type: str, out_wav: Path, volume_db: float | None = None) -> bool:
    """Synthesize a clean, subtle procedural SFX WAV locally via FFmpeg lavfi."""
    kind = cue_type.strip().lower()
    vol = volume_db if volume_db is not None else -16.0
    vol = max(-30.0, min(-6.0, float(vol)))

    if "pop" in kind or "click" in kind or "ding" in kind:
        src = "sine=frequency=540:sample_rate=48000:duration=0.09"
        af = f"afade=t=in:st=0:d=0.01,afade=t=out:st=0.02:d=0.07,volume={vol:.1f}dB,aformat=channel_layouts=stereo"
    elif "riser" in kind or "swell" in kind:
        src = "anoisesrc=color=pink:sample_rate=48000:duration=0.65:amplitude=0.18"
        af = (
            f"bandpass=f=1100:width_type=h:w=850,afade=t=in:st=0:d=0.55,"
            f"afade=t=out:st=0.55:d=0.10,volume={vol - 2.0:.1f}dB,aformat=channel_layouts=stereo"
        )
    else:
        src = "anoisesrc=color=pink:sample_rate=48000:duration=0.30:amplitude=0.22"
        af = (
            f"bandpass=f=850:width_type=h:w=650,afade=t=in:st=0:d=0.12,"
            f"afade=t=out:st=0.12:d=0.18,volume={vol:.1f}dB,aformat=channel_layouts=stereo"
        )

    r = run_cmd(
        [
            ff,
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            src,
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
        timeout=30,
    )
    return r.returncode == 0 and out_wav.exists()


def _build_sfx_bus(
    ff: str,
    sfx_cues: list[dict[str, Any]],
    total_dur: float,
    tmp: Path,
) -> tuple[Path | None, int]:
    """Generate and time-align all procedural SFX cues into a single stereo WAV bus."""
    valid_cues: list[tuple[float, Path]] = []
    for idx, cue in enumerate(sfx_cues[:12]):
        if not isinstance(cue, dict):
            continue
        t_sec, ctype, vdb = _parse_sfx_cue(cue)
        if t_sec < 0.0 or t_sec >= max(0.1, total_dur - 0.05):
            continue
        wav_path = tmp / f"sfx_{idx:02d}.wav"
        if _synthesize_sfx_wav(ff, ctype, wav_path, vdb):
            valid_cues.append((t_sec, wav_path))

    if not valid_cues:
        return None, 0

    bus_path = tmp / "sfx_bus.wav"
    inputs: list[str] = [
        "-f",
        "lavfi",
        "-t",
        f"{total_dur:.3f}",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=48000",
    ]
    filter_parts: list[str] = []
    mix_labels = ["[0:a]"]
    for i, (t_sec, wpath) in enumerate(valid_cues, start=1):
        inputs += ["-i", str(wpath)]
        delay_ms = max(0, int(round(t_sec * 1000.0)))
        lbl = f"[sf{i}]"
        filter_parts.append(f"[{i}:a]adelay={delay_ms}|{delay_ms}{lbl}")
        mix_labels.append(lbl)

    fc = (
        ";".join(filter_parts)
        + f";{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,"
        + f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS[sfxout]"
    )
    res = run_cmd(
        [
            ff,
            "-nostdin",
            "-y",
            *inputs,
            "-filter_complex",
            fc,
            "-map",
            "[sfxout]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(bus_path),
        ],
        timeout=60,
    )
    if res.returncode != 0 or not bus_path.exists():
        return None, 0
    return bus_path, len(valid_cues)


def assemble_base_video(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    plan_path = resolve_path(str(payload.get("edit_plan_path") or "edit_plan.json"), cwd)
    if not plan_path.exists():
        raise FileNotFoundError(f"edit_plan.json not found: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    spec_path = resolve_path(str(payload.get("spec_path") or "campaign_spec.json"), cwd)
    spec: dict[str, Any] = {}
    if spec_path.exists():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except Exception:
            spec = {}

    transcript_path = resolve_path(str(payload.get("transcript_path") or "transcript_words.json"), cwd)
    silences: list[dict[str, Any]] = []
    if transcript_path.exists():
        try:
            tdoc = json.loads(transcript_path.read_text(encoding="utf-8"))
            if isinstance(tdoc, dict):
                silences = tdoc.get("silences") or []
        except Exception:
            silences = []

    video_override = str(payload.get("video_path") or payload.get("source_video") or "").strip()
    bgm_arg = str(payload.get("bgm_path") or "").strip()
    voice_arg = str(payload.get("voiceover_path") or "").strip()
    out_path = resolve_path(str(payload.get("output_path") or "assembled_base.mp4"), cwd)

    bgm_path = resolve_path(bgm_arg, cwd) if bgm_arg else None
    if bgm_path and not bgm_path.exists():
        bgm_path = None
    voice_path = resolve_path(voice_arg, cwd) if voice_arg else None
    if voice_path and not voice_path.exists():
        voice_path = None

    mute_original = bool((spec.get("audio_policy") or {}).get("mute_original", False))
    ff = resolve_ffmpeg_bin()

    raw_cuts: list[dict[str, Any]] = []

    def _append_cut(entry: dict[str, Any], default_end: float, default_j_ms: int) -> None:
        orig_s = float(entry.get("start_sec") or 0.0)
        orig_e = float(entry.get("end_sec") or default_end)
        ref_media = str(entry.get("reframed_media") or "").strip()
        if not video_override and ref_media and resolve_path(ref_media, cwd).exists():
            src_media = ref_media
            clip_s = float(entry.get("reframed_start_sec") or 0.0)
            clip_e = float(entry.get("reframed_end_sec") or (clip_s + max(0.4, orig_e - orig_s)))
        else:
            src_media = video_override or str(entry.get("source_media") or plan.get("source_media") or "")
            clip_s = orig_s
            clip_e = orig_e
        raw_cuts.append(
            {
                "source_media": src_media,
                "orig_start": orig_s,
                "orig_end": orig_e,
                "clip_start": clip_s,
                "clip_end": clip_e,
                "j_cut_ms": int(entry.get("j_cut_ms") if entry.get("j_cut_ms") is not None else default_j_ms),
            }
        )

    if isinstance(plan.get("cold_open"), dict):
        _append_cut(plan["cold_open"], 2.0, 0)
    for idx, seg in enumerate(plan.get("segments") or []):
        if isinstance(seg, dict):
            _append_cut(seg, 5.0, 100 if (idx > 0 or raw_cuts) else 0)

    if not raw_cuts:
        raise ValueError("edit_plan.json contains no segments to assemble")

    pacing_cfg = plan.get("pacing") if isinstance(plan.get("pacing"), dict) else {}
    ordered_cuts, pauses_compressed = _apply_silence_compression(raw_cuts, silences, pacing_cfg)

    probe_cache: dict[str, dict[str, Any]] = {}
    resolved_cuts: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, cut in enumerate(ordered_cuts):
        src = resolve_path(str(cut["source_media"]), cwd)
        if not src.exists():
            raise FileNotFoundError(f"Segment source media not found: {src}")
        key = str(src)
        if key not in probe_cache:
            probe_cache[key] = probe_media(src)
        p_src = probe_cache[key]
        src_dur = float(p_src["duration_sec"] or 0.0)

        cs = max(0.0, float(cut["clip_start"]))
        ce = float(cut["clip_end"])
        if src_dur > 0:
            cs = min(cs, max(0.0, src_dur - 0.35))
            ce = min(ce, src_dur)
        dur = max(0.25, round(ce - cs, 3))
        ce = round(cs + dur, 3)

        orig_s = float(cut["orig_start"])
        orig_e = round(orig_s + dur, 3)

        resolved_cuts.append(
            {
                "src": src,
                "probe": p_src,
                "clip_start": cs,
                "clip_end": ce,
                "orig_start": orig_s,
                "orig_end": orig_e,
                "dur": dur,
                "out_start": round(cursor, 3),
                "out_end": round(cursor + dur, 3),
                "j_cut_ms": max(0, min(180, int(cut.get("j_cut_ms") or 0))) if idx > 0 else 0,
            }
        )
        cursor = round(cursor + dur, 3)

    total_dur = cursor

    assembled_timeline = [
        {
            "source_start": c["orig_start"],
            "source_end": c["orig_end"],
            "out_start": c["out_start"],
            "out_end": c["out_end"],
            "j_cut_ms": c["j_cut_ms"],
        }
        for c in resolved_cuts
    ]
    plan["assembled_timeline"] = assembled_timeline
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="clipper_asm_") as td:
        tmp = Path(td)
        v_files: list[Path] = []
        a_entries: list[tuple[Path, float]] = []
        has_any_audio = False

        j_prerolls: list[float] = [0.0] * len(resolved_cuts)
        for i in range(1, len(resolved_cuts)):
            req_j = resolved_cuts[i]["j_cut_ms"] / 1000.0
            if req_j > 0.0:
                prev_dur = resolved_cuts[i - 1]["dur"]
                avail_pre = resolved_cuts[i]["clip_start"]
                j_prerolls[i] = round(min(req_j, prev_dur * 0.4, avail_pre), 3)

        for idx, c in enumerate(resolved_cuts):
            v_seg = tmp / f"v_{idx:02d}.mp4"
            v_res = run_cmd(
                [
                    ff,
                    "-nostdin",
                    "-y",
                    "-ss",
                    f"{c['clip_start']:.3f}",
                    "-t",
                    f"{c['dur']:.3f}",
                    "-i",
                    str(c["src"]),
                    "-an",
                    "-vf",
                    "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(v_seg),
                ],
                timeout=180,
            )
            if v_res.returncode != 0 or not v_seg.exists():
                raise RuntimeError(f"Video segment {idx} trim failed: {(v_res.stderr or '')[-500:]}")
            v_files.append(v_seg)

            j_pre = j_prerolls[idx]
            next_j = j_prerolls[idx + 1] if idx + 1 < len(resolved_cuts) else 0.0
            a_start = max(0.0, round(c["clip_start"] - j_pre, 3))
            a_dur = round(c["dur"] + j_pre, 3)
            fade_in = max(0.015, j_pre) if idx > 0 else 0.015
            fade_out = max(0.015, next_j) if idx + 1 < len(resolved_cuts) else 0.02
            fade_out_st = max(0.0, round(a_dur - fade_out, 3))

            a_seg = tmp / f"a_{idx:02d}.wav"
            if c["probe"]["audio_streams"] > 0 and not mute_original:
                has_any_audio = True
                a_cmd = [
                    ff,
                    "-nostdin",
                    "-y",
                    "-ss",
                    f"{a_start:.3f}",
                    "-t",
                    f"{a_dur:.3f}",
                    "-i",
                    str(c["src"]),
                    "-vn",
                    "-af",
                    f"afade=t=in:st=0:d={fade_in:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(a_seg),
                ]
            else:
                a_cmd = [
                    ff,
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-t",
                    f"{a_dur:.3f}",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(a_seg),
                ]
            a_res = run_cmd(a_cmd, timeout=120)
            if a_res.returncode != 0 or not a_seg.exists():
                raise RuntimeError(f"Audio segment {idx} extract failed: {(a_res.stderr or '')[-500:]}")
            delay_sec = max(0.0, round(c["out_start"] - j_pre, 3))
            a_entries.append((a_seg, delay_sec))

        merged_v = tmp / "merged_v.mp4"
        if len(v_files) == 1:
            merged_v = v_files[0]
        else:
            v_inputs: list[str] = []
            for vf in v_files:
                v_inputs += ["-i", str(vf)]
            v_in_str = "".join(f"[{i}:v]" for i in range(len(v_files)))
            mv_res = run_cmd(
                [
                    ff,
                    "-nostdin",
                    "-y",
                    *v_inputs,
                    "-filter_complex",
                    f"{v_in_str}concat=n={len(v_files)}:v=1:a=0[vcat]",
                    "-map",
                    "[vcat]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(merged_v),
                ],
                timeout=240,
            )
            if mv_res.returncode != 0 or not merged_v.exists():
                raise RuntimeError(f"Video concat failed: {(mv_res.stderr or '')[-500:]}")

        merged_a = tmp / "merged_a.wav"
        if len(a_entries) == 1 and a_entries[0][1] == 0.0:
            merged_a = a_entries[0][0]
        else:
            a_inputs: list[str] = []
            a_filters: list[str] = []
            mix_labels: list[str] = []
            for i, (ap, d_sec) in enumerate(a_entries):
                a_inputs += ["-i", str(ap)]
                d_ms = int(round(d_sec * 1000.0))
                lbl = f"[ad{i}]"
                a_filters.append(f"[{i}:a]adelay={d_ms}|{d_ms}{lbl}")
                mix_labels.append(lbl)
            afc = (
                ";".join(a_filters)
                + f";{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,"
                + f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS[acat]"
            )
            ma_res = run_cmd(
                [
                    ff,
                    "-nostdin",
                    "-y",
                    *a_inputs,
                    "-filter_complex",
                    afc,
                    "-map",
                    "[acat]",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(merged_a),
                ],
                timeout=180,
            )
            if ma_res.returncode != 0 or not merged_a.exists():
                raise RuntimeError(f"J-cut audio mix failed: {(ma_res.stderr or '')[-500:]}")

        sfx_bus, sfx_mixed_count = _build_sfx_bus(ff, plan.get("sfx_cues") or [], total_dur, tmp)

        vf_zoom = _build_zoom_vf(plan.get("motion_beats") or [])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        inputs_final: list[str] = ["-i", str(merged_v), "-i", str(merged_a)]
        next_idx = 2
        vo_idx: int | None = None
        bgm_idx: int | None = None
        sfx_idx: int | None = None

        if voice_path:
            inputs_final += ["-i", str(voice_path)]
            vo_idx = next_idx
            next_idx += 1
        if bgm_path:
            inputs_final += ["-stream_loop", "-1", "-i", str(bgm_path)]
            bgm_idx = next_idx
            next_idx += 1
        if sfx_bus:
            inputs_final += ["-i", str(sfx_bus)]
            sfx_idx = next_idx
            next_idx += 1

        fc_parts: list[str] = [f"[0:v]{vf_zoom}[vout]"]

        if vo_idx is not None and bgm_idx is not None:
            fc_parts.append(
                f"[{vo_idx}:a]highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=10:release=120[vo]"
            )
            fc_parts.append(f"[{bgm_idx}:a]volume=0.26[bg]")
            fc_parts.append("[bg][vo]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=250[ducked]")
            fc_parts.append("[vo][ducked]amix=inputs=2:duration=first:normalize=0[main_a]")
            needs_loudnorm = True
        elif bgm_idx is not None and mute_original:
            fc_parts.append(f"[{bgm_idx}:a]atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS[main_a]")
            needs_loudnorm = True
        elif bgm_idx is not None and has_any_audio:
            fc_parts.append(
                "[1:a]highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=10:release=120[speech]"
            )
            fc_parts.append(f"[{bgm_idx}:a]volume=0.24[bg]")
            fc_parts.append("[bg][speech]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=250[ducked]")
            fc_parts.append("[speech][ducked]amix=inputs=2:duration=first:normalize=0[main_a]")
            needs_loudnorm = True
        elif vo_idx is not None:
            fc_parts.append(
                f"[{vo_idx}:a]highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=10:release=120[main_a]"
            )
            needs_loudnorm = True
        elif has_any_audio:
            fc_parts.append(
                "[1:a]highpass=f=80,acompressor=threshold=-18dB:ratio=3:attack=10:release=120[main_a]"
            )
            needs_loudnorm = True
        else:
            fc_parts.append("[1:a]anull[main_a]")
            needs_loudnorm = False

        if sfx_idx is not None:
            fc_parts.append(f"[main_a][{sfx_idx}:a]amix=inputs=2:duration=first:normalize=0[pre_norm]")
            pre_lbl = "[pre_norm]"
            needs_loudnorm = True
        else:
            pre_lbl = "[main_a]"

        if needs_loudnorm:
            fc_parts.append(
                f"{pre_lbl}loudnorm=I=-14:TP=-1.5:LRA=11,atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS[aout]"
            )
        else:
            fc_parts.append(f"{pre_lbl}atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS[aout]")

        final_cmd = [
            ff,
            "-nostdin",
            "-y",
            *inputs_final,
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

        f_res = run_cmd(final_cmd, timeout=240)
        if f_res.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"Final assembly failed: {(f_res.stderr or '')[-600:]}")

    out_probe = probe_media(out_path)
    lufs = measure_integrated_lufs(out_path)
    return {
        "ok": True,
        "output_path": str(out_path),
        "segments_merged": len(resolved_cuts),
        "pauses_compressed": pauses_compressed,
        "sfx_cues_mixed": sfx_mixed_count,
        "j_cuts_applied": sum(1 for j in j_prerolls if j > 0.0),
        "expected_duration_sec": round(total_dur, 3),
        "integrated_lufs": lufs,
        "telemetry": out_probe,
    }


if __name__ == "__main__":
    run_worker_main(assemble_base_video)
