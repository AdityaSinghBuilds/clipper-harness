"""Phase 1 Worker: Whop Content Rewards PDF Rulebook Compiler & Pre-Export Compliance Gate.

Actions:
- compile_campaign_pdf: Extracts text, tables, hyperlinks, and key visual pages via PyMuPDF,
  compiles schema-validated campaign_spec.json via Gemini Flash / NVIDIA Nemotron VL
  (with deterministic offline fallback), and returns a compact summary.
- validate_compliance: Hard pre-export gate verifying duration, resolution, single video stream,
  loudness (-14 LUFS target), prohibited words, and mandatory verbatim overlays against campaign_spec.json.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from workers.common import (
    call_free_llm,
    encode_image_b64,
    extract_json_object,
    measure_integrated_lufs,
    probe_media,
    resolve_path,
    run_worker_main,
)

VALID_EDITING_PROFILES = {
    "clean_editorial",
    "fast_podcast",
    "split_screen_gameplay",
    "montage_merge",
}


def _extract_pdf_bundle(pdf_path: Path, max_visual_pages: int = 4) -> dict[str, Any]:
    import fitz

    doc = fitz.open(str(pdf_path))
    pages_text: list[str] = []
    tables_text: list[str] = []
    links: list[str] = []
    visual_page_indices: list[int] = []

    for idx, page in enumerate(doc):
        txt = (page.get_text("text") or "").strip()
        if txt:
            pages_text.append(f"--- Page {idx + 1} ---\n{txt}")

        # Extract tables when PyMuPDF >= 1.23 supports find_tables()
        try:
            tf = page.find_tables()
            for t_idx, tbl in enumerate(getattr(tf, "tables", []) or []):
                rows = tbl.extract() or []
                clean_rows = [
                    " | ".join((c or "").replace("\n", " ").strip() for c in r)
                    for r in rows
                    if any((c or "").strip() for c in r)
                ]
                if clean_rows:
                    tables_text.append(f"[Page {idx + 1} Table {t_idx + 1}]\n" + "\n".join(clean_rows))
        except Exception:
            pass

        for lk in page.get_links() or []:
            uri = (lk.get("uri") or "").strip()
            if uri and uri not in links:
                links.append(uri)

        # Also extract plain URLs from text
        for url in re.findall(r"https?://[^\s)\]>\"']+", txt):
            clean_u = url.rstrip(".,;:")
            if clean_u not in links:
                links.append(clean_u)

        has_images = len(page.get_images(full=False)) > 0
        has_drawings = len(page.get_drawings()) > 4
        if has_images or has_drawings or idx < 2:
            visual_page_indices.append(idx)

    # Deduplicate and cap visual pages
    chosen_pages = list(dict.fromkeys(visual_page_indices))[:max_visual_pages]
    rendered_jpegs: list[bytes] = []
    for p_idx in chosen_pages:
        try:
            page = doc[p_idx]
            pix = page.get_pixmap(dpi=140, alpha=False)
            im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            if im.width > 1200:
                h = max(200, int(im.height * 1200 / im.width))
                im = im.resize((1200, h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            rendered_jpegs.append(buf.getvalue())
        except Exception:
            pass

    page_count = len(doc)
    doc.close()
    return {
        "page_count": page_count,
        "text": "\n\n".join(pages_text),
        "tables": "\n\n".join(tables_text),
        "links": links,
        "rendered_jpegs": rendered_jpegs,
    }


def _heuristic_spec_fallback(pdf_name: str, bundle: dict[str, Any]) -> dict[str, Any]:
    """Deterministic fallback compiler when all LLM endpoints are unreachable."""
    text = bundle.get("text", "")
    low = text.lower()
    links: list[str] = bundle.get("links", [])

    # Duration bounds heuristic
    min_sec = 8.0
    max_sec = 60.0
    m_min = re.search(r"(?:at least|minimum|min|>=|≥)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)", low)
    if m_min:
        min_sec = float(m_min.group(1))
    m_max = re.search(r"(?:max|maximum|under|up to|<=|≤)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds)", low)
    if m_max:
        max_sec = float(m_max.group(1))
    if max_sec < min_sec:
        max_sec = max(min_sec + 10.0, 30.0)
    target_sec = round(min(max_sec, max(min_sec, min(min_sec + 7.0, (min_sec + max_sec) / 2.0))), 1)

    # Hashtags
    hashtags = list(dict.fromkeys(re.findall(r"#[A-Za-z0-9_]+", text)))

    # Editing profile
    if "split" in low and ("gameplay" in low or "gta" in low or "subway" in low):
        profile = "split_screen_gameplay"
    elif "podcast" in low or "interview" in low:
        profile = "fast_podcast"
    elif "montage" in low or "compilation" in low:
        profile = "montage_merge"
    else:
        profile = "clean_editorial"

    mute_orig = ("mute original" in low) or ("music only" in low) or ("music-only" in low)
    vo_allowed = not mute_orig

    # Extract quoted CTA/overlay examples
    mandatory_overlays: list[dict[str, Any]] = []
    for m in re.finditer(r'(?:cta|overlay|watermark|must include|must display|hook)[^.\n]{0,60}["“]([^"”]{3,80})["”]', text, re.I):
        mandatory_overlays.append(
            {
                "text": m.group(1).strip(),
                "type": "cta_or_hook",
                "placement": "upper_safe_zone",
                "required_verbatim": True,
                "notes": "Extracted from PDF rule text",
            }
        )

    banned_words: list[str] = []
    for m in re.finditer(r'(?:do not|never|banned|prohibited|must not)[^.\n]{0,50}["“]([^"”]{2,60})["”]', text, re.I):
        banned_words.append(m.group(1).strip())

    return {
        "campaign_name": Path(pdf_name).stem,
        "source_pdf": pdf_name,
        "approved_sources": {
            "channels": [],
            "urls": links,
            "search_queries": [],
        },
        "duration_bounds": {
            "min_sec": min_sec,
            "max_sec": max_sec,
            "target_sec": target_sec,
        },
        "mandatory_overlays": mandatory_overlays,
        "prohibited": {
            "banned_words": list(dict.fromkeys(banned_words)),
            "banned_topics": [],
            "banned_watermarks": [],
        },
        "editing_profile": profile,
        "audio_policy": {
            "mute_original": mute_orig,
            "required_tracks": [],
            "voiceover_allowed": vo_allowed,
        },
        "hashtags": hashtags,
        "deliverable_checks": [
            f"Duration between {min_sec}s and {max_sec}s",
            "Vertical 1080x1920 (9:16), zero black bars, single H.264 yuv420p stream",
            "All overlays and watermarks inside 9:16 platform safe zones",
        ],
    }


def _normalize_spec(raw: dict[str, Any], pdf_name: str, fallback: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict schema compliance regardless of minor LLM JSON variations."""
    spec: dict[str, Any] = {
        "campaign_name": str(raw.get("campaign_name") or fallback["campaign_name"]).strip(),
        "source_pdf": pdf_name,
    }

    # approved_sources
    src = raw.get("approved_sources") if isinstance(raw.get("approved_sources"), dict) else {}
    urls = list(dict.fromkeys([*(src.get("urls") or []), *(fallback["approved_sources"]["urls"] or [])]))
    spec["approved_sources"] = {
        "channels": [str(x).strip() for x in (src.get("channels") or []) if str(x).strip()],
        "urls": [str(x).strip() for x in urls if str(x).strip()],
        "search_queries": [str(x).strip() for x in (src.get("search_queries") or []) if str(x).strip()],
    }

    # duration_bounds
    dur = raw.get("duration_bounds") if isinstance(raw.get("duration_bounds"), dict) else {}
    min_s = float(dur.get("min_sec") or fallback["duration_bounds"]["min_sec"])
    max_s = float(dur.get("max_sec") or fallback["duration_bounds"]["max_sec"])
    if max_s < min_s:
        max_s = max(min_s + 10.0, 30.0)
    tgt_s = float(dur.get("target_sec") or min(max_s, max(min_s, (min_s + max_s) / 2.0)))
    tgt_s = max(min_s, min(max_s, tgt_s))
    spec["duration_bounds"] = {
        "min_sec": round(min_s, 2),
        "max_sec": round(max_s, 2),
        "target_sec": round(tgt_s, 2),
    }

    # mandatory_overlays
    ov_list: list[dict[str, Any]] = []
    for item in raw.get("mandatory_overlays") or []:
        if isinstance(item, str) and item.strip():
            ov_list.append(
                {
                    "text": item.strip(),
                    "type": "overlay",
                    "placement": "upper_safe_zone",
                    "required_verbatim": True,
                    "notes": "",
                }
            )
        elif isinstance(item, dict) and str(item.get("text") or "").strip():
            ov_list.append(
                {
                    "text": str(item.get("text")).strip(),
                    "type": str(item.get("type") or "overlay").strip(),
                    "placement": str(item.get("placement") or "upper_safe_zone").strip(),
                    "required_verbatim": bool(item.get("required_verbatim", True)),
                    "notes": str(item.get("notes") or "").strip(),
                }
            )
    spec["mandatory_overlays"] = ov_list

    # prohibited
    proh = raw.get("prohibited") if isinstance(raw.get("prohibited"), dict) else {}
    spec["prohibited"] = {
        "banned_words": [str(x).strip() for x in (proh.get("banned_words") or []) if str(x).strip()],
        "banned_topics": [str(x).strip() for x in (proh.get("banned_topics") or []) if str(x).strip()],
        "banned_watermarks": [str(x).strip() for x in (proh.get("banned_watermarks") or []) if str(x).strip()],
    }

    # editing_profile
    prof = str(raw.get("editing_profile") or fallback["editing_profile"]).strip().lower()
    if prof not in VALID_EDITING_PROFILES:
        prof = fallback["editing_profile"]
    spec["editing_profile"] = prof

    # audio_policy
    ap = raw.get("audio_policy") if isinstance(raw.get("audio_policy"), dict) else {}
    spec["audio_policy"] = {
        "mute_original": bool(ap.get("mute_original", fallback["audio_policy"]["mute_original"])),
        "required_tracks": [str(x).strip() for x in (ap.get("required_tracks") or []) if str(x).strip()],
        "voiceover_allowed": bool(ap.get("voiceover_allowed", fallback["audio_policy"]["voiceover_allowed"])),
    }

    # hashtags & deliverable_checks
    spec["hashtags"] = [str(x).strip() for x in (raw.get("hashtags") or fallback["hashtags"]) if str(x).strip()]
    checks = [str(x).strip() for x in (raw.get("deliverable_checks") or []) if str(x).strip()]
    spec["deliverable_checks"] = checks or fallback["deliverable_checks"]
    return spec


def compile_campaign_pdf(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    pdf_arg = str(payload.get("pdf_path") or payload.get("path") or "").strip()
    if not pdf_arg:
        raise ValueError("Missing required parameter: pdf_path")
    pdf_path = resolve_path(pdf_arg, cwd)
    if not pdf_path.exists():
        raise FileNotFoundError(f"Campaign PDF not found: {pdf_path}")

    out_name = str(payload.get("output_spec") or "campaign_spec.json").strip()
    out_path = resolve_path(out_name, cwd)

    bundle = _extract_pdf_bundle(pdf_path, max_visual_pages=4)
    fallback = _heuristic_spec_fallback(pdf_path.name, bundle)

    schema_prompt = """You are a Whop Content Rewards campaign compliance analyst.
Extract EVERY rule, visual watermark/overlay requirement, source link, duration limit, prohibited claim/word, and editing style from the provided PDF text, tables, hyperlinks, and rendered page images.

Return ONLY valid JSON matching this exact schema (no markdown fences or commentary):
{
  "campaign_name": "string",
  "approved_sources": {
    "channels": ["string"],
    "urls": ["string"],
    "search_queries": ["string"]
  },
  "duration_bounds": {
    "min_sec": 8,
    "max_sec": 60,
    "target_sec": 15
  },
  "mandatory_overlays": [
    {
      "text": "exact verbatim CTA, promo code, or required banner text",
      "type": "watermark|cta|hook|promo_code|logo",
      "placement": "upper_safe_zone|lower_safe_zone|top_left_safe|bottom_center_safe",
      "required_verbatim": true,
      "notes": "visual placement or styling rule"
    }
  ],
  "prohibited": {
    "banned_words": ["exact banned phrase or claim"],
    "banned_topics": ["nsfw", "politics", etc],
    "banned_watermarks": ["tiktok watermark", etc]
  },
  "editing_profile": "clean_editorial|fast_podcast|split_screen_gameplay|montage_merge",
  "audio_policy": {
    "mute_original": false,
    "required_tracks": ["track name if music campaign"],
    "voiceover_allowed": true
  },
  "hashtags": ["#tag"],
  "deliverable_checks": ["machine-verifiable checklist item"]
}"""

    text_block = f"PDF Filename: {pdf_path.name} ({bundle['page_count']} pages)\n"
    if bundle["links"]:
        text_block += "\nExtracted Hyperlinks:\n" + "\n".join(f"- {u}" for u in bundle["links"][:40]) + "\n"
    if bundle["tables"]:
        text_block += "\nExtracted Tables:\n" + bundle["tables"][:8000] + "\n"
    text_block += "\nExtracted Text:\n" + bundle["text"][:14000]

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": schema_prompt + "\n\n" + text_block}]
    for jpg in bundle["rendered_jpegs"]:
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{encode_image_b64(jpg)}"},
            }
        )

    model_used = "heuristic_fallback"
    spec = fallback
    try:
        raw_reply, model_used = call_free_llm(
            messages=[{"role": "user", "content": content_parts}],
            cwd=cwd,
            vision=len(bundle["rendered_jpegs"]) > 0,
            max_tokens=2200,
            temperature=0.1,
        )
        parsed = extract_json_object(raw_reply)
        if parsed:
            spec = _normalize_spec(parsed, pdf_path.name, fallback)
    except Exception as exc:
        model_used = f"heuristic_fallback ({exc})"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "ok": True,
        "spec_path": str(out_path),
        "model_used": model_used,
        "pages_scanned": bundle["page_count"],
        "visual_pages_analyzed": len(bundle["rendered_jpegs"]),
        "summary": {
            "campaign_name": spec["campaign_name"],
            "editing_profile": spec["editing_profile"],
            "duration_bounds": spec["duration_bounds"],
            "approved_urls_count": len(spec["approved_sources"]["urls"]),
            "mandatory_overlays": [o["text"] for o in spec["mandatory_overlays"]],
            "banned_words": spec["prohibited"]["banned_words"],
            "mute_original": spec["audio_policy"]["mute_original"],
            "required_tracks": spec["audio_policy"]["required_tracks"],
            "hashtags": spec["hashtags"],
        },
    }


def validate_compliance(payload: dict[str, Any]) -> dict[str, Any]:
    """Hard pre-export compliance gate checking technical telemetry, duration, loudness, banned words, and overlays."""
    cwd = Path(payload.get("cwd") or ".").resolve()
    video_arg = str(payload.get("video_path") or "").strip()
    if not video_arg:
        raise ValueError("Missing required parameter: video_path")
    video_path = resolve_path(video_arg, cwd)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    spec_arg = str(payload.get("spec_path") or "campaign_spec.json").strip()
    spec_path = resolve_path(spec_arg, cwd)
    spec: dict[str, Any] = {}
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))

    transcript_arg = str(payload.get("transcript_path") or "transcript_words.json").strip()
    edit_plan_arg = str(payload.get("edit_plan_path") or "edit_plan.json").strip()

    probe = probe_media(video_path)
    lufs = measure_integrated_lufs(video_path) if probe["audio_streams"] > 0 else None

    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str, fix: str = "") -> None:
        item = {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}
        if not passed and fix:
            item["fix"] = fix
        checks.append(item)

    # 1. Resolution & aspect ratio (1080x1920 9:16)
    w, h = probe["width"], probe["height"]
    add_check(
        "resolution_9x16",
        w == 1080 and h == 1920,
        f"{w}x{h}",
        "Re-encode/scale output strictly to 1080x1920 (9:16).",
    )

    # 2. Single clean H.264 yuv420p video stream
    add_check(
        "video_stream_health",
        probe["video_streams"] == 1 and probe["video_codec"] in {"h264", "libx264"} and probe["pix_fmt"] == "yuv420p",
        f"streams={probe['video_streams']} codec={probe['video_codec']} pix_fmt={probe['pix_fmt']}",
        "Encode with -c:v libx264 -pix_fmt yuv420p and map exactly one video stream.",
    )

    # 3. Duration bounds against campaign_spec.json
    dur = probe["duration_sec"]
    bounds = spec.get("duration_bounds") or {}
    min_s = float(bounds.get("min_sec") or 5.0)
    max_s = float(bounds.get("max_sec") or 180.0)
    add_check(
        "duration_bounds",
        min_s - 0.15 <= dur <= max_s + 0.15,
        f"duration={dur:.2f}s (required {min_s}s..{max_s}s)",
        f"Trim or adjust edit_plan.json segments so total duration is within {min_s}s..{max_s}s.",
    )

    # 4. Audio loudness (-14 LUFS +/- 2.5 dB tolerance)
    if probe["audio_streams"] == 0:
        add_check("audio_loudness", False, "No audio stream detected", "Include mastered audio track (-14 LUFS).")
    elif lufs is None:
        add_check("audio_loudness", True, "Audio present (LUFS unavailable / silent track)")
    else:
        add_check(
            "audio_loudness",
            -16.5 <= lufs <= -11.5,
            f"integrated={lufs} LUFS (target -14 LUFS ±2.5dB)",
            "Master audio with loudnorm=I=-14:TP=-1.5:LRA=11.",
        )

    # 5. Gather transcript + edit_plan text for banned words & mandatory overlay verification
    searchable_parts: list[str] = []
    overlay_texts_present: list[str] = []

    t_path = resolve_path(transcript_arg, cwd)
    if t_path.exists():
        try:
            tdata = json.loads(t_path.read_text(encoding="utf-8"))
            if isinstance(tdata, dict):
                searchable_parts.append(str(tdata.get("full_text") or ""))
                for w_item in tdata.get("words") or []:
                    if isinstance(w_item, dict):
                        searchable_parts.append(str(w_item.get("word") or ""))
        except Exception:
            searchable_parts.append(t_path.read_text(encoding="utf-8", errors="ignore"))

    ep_path = resolve_path(edit_plan_arg, cwd)
    if ep_path.exists():
        try:
            ep = json.loads(ep_path.read_text(encoding="utf-8"))
            if isinstance(ep, dict):
                for beat in ep.get("motion_beats") or []:
                    if isinstance(beat, dict):
                        for field in ("text", "title", "subtitle", "label"):
                            val = str(beat.get(field) or "").strip()
                            if val:
                                overlay_texts_present.append(val)
                                searchable_parts.append(val)
                for ov in ep.get("compliance_overlays") or []:
                    if isinstance(ov, dict) and ov.get("text"):
                        overlay_texts_present.append(str(ov["text"]).strip())
        except Exception:
            pass

    # Also allow caller to pass explicit overlay_texts list
    for extra in payload.get("overlay_texts") or []:
        if str(extra).strip():
            overlay_texts_present.append(str(extra).strip())
            searchable_parts.append(str(extra).strip())

    corpus_low = " ".join(searchable_parts).lower()

    # 5a. Prohibited words check (word-boundary regex to prevent false substring hits)
    banned = (spec.get("prohibited") or {}).get("banned_words") or []
    found_banned = [
        bw
        for bw in banned
        if bw and re.search(rf"(?<!\w){re.escape(bw.lower())}(?!\w)", corpus_low) is not None
    ]
    add_check(
        "prohibited_words",
        len(found_banned) == 0,
        "None found" if not found_banned else f"Detected banned terms: {found_banned}",
        "Remove or bleep/cut segments containing prohibited terms.",
    )

    # 5b. Mandatory verbatim overlays check
    mandatory = spec.get("mandatory_overlays") or []
    if mandatory:
        ov_corpus = " ".join(overlay_texts_present).lower()
        missing_ov = [
            m.get("text", "")
            for m in mandatory
            if isinstance(m, dict)
            and m.get("required_verbatim", True)
            and str(m.get("text") or "").strip()
            and str(m.get("text")).strip().lower() not in ov_corpus
        ]
        add_check(
            "mandatory_overlays",
            len(missing_ov) == 0,
            "All required overlays scheduled" if not missing_ov else f"Missing verbatim overlays: {missing_ov}",
            "Include all mandatory_overlays from campaign_spec.json in render_motion_overlay / edit_plan.json.",
        )

    passed_all = all(c["status"] == "PASS" for c in checks)
    report = {
        "verdict": "PASS" if passed_all else "FAIL",
        "video_path": str(video_path),
        "spec_path": str(spec_path) if spec_path.exists() else None,
        "telemetry": {**probe, "integrated_lufs": lufs},
        "checks": checks,
    }
    report_path = cwd / "compliance_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "ok": True,
        "verdict": report["verdict"],
        "report_path": str(report_path),
        "telemetry": report["telemetry"],
        "checks": checks,
    }


def dispatch(payload: dict[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action") or "compile_campaign_pdf").strip()
    if action == "compile_campaign_pdf":
        return compile_campaign_pdf(payload)
    if action == "validate_compliance":
        return validate_compliance(payload)
    raise ValueError(f"Unknown action in campaign_pdf worker: {action}")


if __name__ == "__main__":
    run_worker_main(dispatch)
