"""Phase 3 Worker: Scene-Aware 9:16 Smart Reframing (PySceneDetect + MediaPipe Tasks FaceDetector + OpenCV Fallback).

Features:
- Automatic PySceneDetect hard shot boundary detection.
- MediaPipe Tasks Python API (mediapipe.tasks.python.vision.FaceDetector, RunningMode.VIDEO)
  with auto-downloaded & cached ~/.clipper/models/blaze_face_short_range.tflite.
- Graceful automatic fallback to OpenCV Haar face detector + frame-difference motion saliency when offline.
- Auto-detects genuine black letterbox bars (no blind 20% crop on clean footage).
- Dead-zone temporal smoothing inside each shot (zero micro-jitter) + clean snap on hard cuts.
- Auto 2-panel 9:16 split-screen for 2 active speakers or explicit gameplay/B-roll bottom layer.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import httpx
import numpy as np

from workers.common import (
    models_cache_dir,
    probe_media,
    resolve_ffmpeg_bin,
    resolve_path,
    run_cmd,
    run_worker_main,
    win_no_window_kwargs,
)

BLAZE_FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)
OUT_W = 1080
OUT_H = 1920


def _ensure_mediapipe_model() -> Optional[Path]:
    target = models_cache_dir() / "blaze_face_short_range.tflite"
    if target.exists() and target.stat().st_size > 10_000:
        return target
    try:
        with httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0), follow_redirects=True) as client:
            resp = client.get(BLAZE_FACE_URL)
            if resp.status_code == 200 and len(resp.content) > 10_000:
                tmp = target.with_suffix(".tmp")
                tmp.write_bytes(resp.content)
                tmp.replace(target)
                return target
    except Exception:
        pass
    return None


def _detect_shots(video_path: Path, total_frames: int) -> list[tuple[int, int]]:
    if total_frames <= 0:
        return [(0, 1)]
    try:
        from scenedetect import ContentDetector, SceneManager, open_video

        video = open_video(str(video_path))
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=27.0, min_scene_len=12))
        sm.detect_scenes(video=video, show_progress=False)
        scenes = sm.get_scene_list()
        if scenes:
            out: list[tuple[int, int]] = []
            for s, e in scenes:
                sf = int(s.get_frames())
                ef = int(e.get_frames())
                if ef > sf:
                    out.append((sf, ef))
            if out:
                return out
    except Exception:
        pass
    return [(0, total_frames)]


def _detect_letterbox_band(cap: cv2.VideoCapture, total_frames: int, src_h: int) -> tuple[int, int]:
    """Sample up to 5 frames to detect genuine top/bottom black letterbox bars."""
    if total_frames <= 0 or src_h < 60:
        return 0, src_h
    min_top = src_h
    min_bot = src_h
    for frac in (0.15, 0.35, 0.55, 0.75, 0.90):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        row_mean = gray.mean(axis=1)
        row_max = gray.max(axis=1)
        top = 0
        while top < src_h // 4 and row_mean[top] < 10.0 and row_max[top] < 24:
            top += 1
        bot = 0
        while bot < src_h // 4 and row_mean[src_h - 1 - bot] < 10.0 and row_max[src_h - 1 - bot] < 24:
            bot += 1
        min_top = min(min_top, top)
        min_bot = min(min_bot, bot)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if min_top == src_h or min_bot == src_h:
        return 0, src_h
    # Only strip if bars are at least 3% of frame height
    if min_top < int(src_h * 0.03):
        min_top = 0
    if min_bot < int(src_h * 0.03):
        min_bot = 0
    y0 = min_top
    y1 = src_h - min_bot
    if y1 - y0 < int(src_h * 0.5):
        return 0, src_h
    return y0, y1


class _FaceTracker:
    """MediaPipe Tasks FaceDetector (RunningMode.VIDEO) with OpenCV Haar + motion saliency fallback."""

    def __init__(self) -> None:
        self.mode = "opencv_fallback"
        self.mp_detector = None
        self.haar = None
        self._last_ts_ms = -1

        model_path = _ensure_mediapipe_model()
        if model_path is not None:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                opts = mp_vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    min_detection_confidence=0.45,
                )
                self.mp_detector = mp_vision.FaceDetector.create_from_options(opts)
                self._mp = mp
                self.mode = "mediapipe_tasks_blaze_face"
            except Exception:
                self.mp_detector = None

        if self.mp_detector is None:
            try:
                xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
                if xml.exists():
                    self.haar = cv2.CascadeClassifier(str(xml))
            except Exception:
                self.haar = None

    def detect_faces(self, bgr: np.ndarray, ts_ms: int) -> list[tuple[float, float, float]]:
        """Return list of (cx_norm, cy_norm, area_norm) sorted largest-first."""
        h, w = bgr.shape[:2]
        if w <= 0 or h <= 0:
            return []

        if self.mp_detector is not None:
            try:
                safe_ts = max(ts_ms, self._last_ts_ms + 1)
                self._last_ts_ms = safe_ts
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
                res = self.mp_detector.detect_for_video(mp_img, safe_ts)
                faces: list[tuple[float, float, float]] = []
                for det in res.detections or []:
                    bb = det.bounding_box
                    cx = (bb.origin_x + bb.width * 0.5) / float(w)
                    cy = (bb.origin_y + bb.height * 0.5) / float(h)
                    area = (bb.width * bb.height) / float(w * h)
                    faces.append((max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)), area))
                faces.sort(key=lambda t: t[2], reverse=True)
                return faces
            except Exception:
                pass

        if self.haar is not None:
            try:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                rects = self.haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
                faces = []
                for x, y, rw, rh in rects:
                    cx = (x + rw * 0.5) / float(w)
                    cy = (y + rh * 0.5) / float(h)
                    area = (rw * rh) / float(w * h)
                    faces.append((cx, cy, area))
                faces.sort(key=lambda t: t[2], reverse=True)
                return faces
            except Exception:
                pass
        return []

    def close(self) -> None:
        if self.mp_detector is not None:
            try:
                self.mp_detector.close()
            except Exception:
                pass


def _motion_centroid_x(prev_gray: Optional[np.ndarray], cur_gray: np.ndarray) -> Optional[float]:
    if prev_gray is None or prev_gray.shape != cur_gray.shape:
        return None
    diff = cv2.absdiff(prev_gray, cur_gray)
    _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    total = float(thresh.sum())
    if total < 255.0 * 40:
        return None
    cols = thresh.sum(axis=0).astype(np.float64)
    xs = np.arange(cols.shape[0], dtype=np.float64)
    cx = float((cols * xs).sum() / max(cols.sum(), 1.0))
    return cx / float(cur_gray.shape[1])


def _crop_vertical_frame(bgr: np.ndarray, cx_norm: float, out_w: int = OUT_W, out_h: int = OUT_H) -> np.ndarray:
    h, w = bgr.shape[:2]
    target_ar = out_w / float(out_h)
    cur_ar = w / float(max(h, 1))
    if cur_ar > target_ar:
        crop_w = max(2, int(round(h * target_ar)))
        cx = int(round(cx_norm * w))
        x0 = max(0, min(w - crop_w, cx - crop_w // 2))
        cropped = bgr[:, x0 : x0 + crop_w]
    else:
        crop_h = max(2, int(round(w / target_ar)))
        y0 = max(0, (h - crop_h) // 2)
        cropped = bgr[y0 : y0 + crop_h, :]
    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)


def _compose_two_panel(top_bgr: np.ndarray, top_cx: float, bot_bgr: np.ndarray, bot_cx: float) -> np.ndarray:
    panel_h = OUT_H // 2
    top_panel = _crop_vertical_frame(top_bgr, top_cx, out_w=OUT_W, out_h=panel_h)
    bot_panel = _crop_vertical_frame(bot_bgr, bot_cx, out_w=OUT_W, out_h=panel_h)
    canvas = np.vstack([top_panel, bot_panel])
    # Crisp 2px editorial divider
    canvas[panel_h - 1 : panel_h + 1, :] = (24, 20, 20)
    return canvas


def _reframe_single_clip(
    video_path: Path,
    out_path: Path,
    broll_path: Optional[Path],
    force_split_broll: bool,
) -> dict[str, Any]:
    probe = probe_media(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or probe["width"] or 1920)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or probe["height"] or 1080)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or probe["fps"] or 30.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max(1, int(probe["duration_sec"] * fps)))

    y0, y1 = _detect_letterbox_band(cap, total_frames, src_h)
    shots = _detect_shots(video_path, total_frames)

    shot_starts = {s for s, _ in shots}
    shot_by_frame: dict[int, int] = {}
    for s_idx, (sf, ef) in enumerate(shots):
        for f_i in range(sf, min(ef, total_frames + 1)):
            shot_by_frame[f_i] = s_idx

    tracker = _FaceTracker()
    sample_stride = max(2, int(round(fps / 6.0)))
    shot_two_speaker_votes: dict[int, int] = {i: 0 for i in range(len(shots))}
    shot_sample_counts: dict[int, int] = {i: 0 for i in range(len(shots))}
    sampled_centers: dict[int, list[tuple[float, float, float]]] = {}

    prev_gray: Optional[np.ndarray] = None
    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if f_idx % sample_stride == 0:
            cropped = frame[y0:y1, :]
            ts_ms = int(round((f_idx * 1000.0) / fps))
            faces = tracker.detect_faces(cropped, ts_ms)
            s_idx = shot_by_frame.get(f_idx, 0)
            shot_sample_counts[s_idx] = shot_sample_counts.get(s_idx, 0) + 1
            if faces:
                sampled_centers[f_idx] = faces
                if len(faces) >= 2 and abs(faces[0][0] - faces[1][0]) >= 0.28:
                    shot_two_speaker_votes[s_idx] = shot_two_speaker_votes.get(s_idx, 0) + 1
            else:
                gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
                mcx = _motion_centroid_x(prev_gray, gray)
                prev_gray = gray
                if mcx is not None:
                    sampled_centers[f_idx] = [(mcx, 0.5, 0.01)]
        f_idx += 1

    tracker.close()
    actual_frames = f_idx

    two_speaker_shots: set[int] = set()
    if broll_path is None:
        for s_idx, cnt in shot_sample_counts.items():
            if cnt >= 2 and (shot_two_speaker_votes.get(s_idx, 0) / float(cnt)) >= 0.40:
                two_speaker_shots.add(s_idx)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    broll_cap = cv2.VideoCapture(str(broll_path)) if broll_path is not None else None

    ff = resolve_ffmpeg_bin()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff_cmd = [
        ff,
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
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
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_path),
    ]

    stderr_log = tempfile.TemporaryFile(mode="w+b")
    proc = subprocess.Popen(
        ff_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_log,
        **win_no_window_kwargs(),
    )

    cur_cx = 0.5
    cur_left_cx = 0.28
    cur_right_cx = 0.72
    deadzone = 0.04
    alpha = 0.14
    written = 0

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            cropped = frame[y0:y1, :]
            s_idx = shot_by_frame.get(idx, 0)
            is_cut = idx in shot_starts

            sample_key = (idx // sample_stride) * sample_stride
            faces = sampled_centers.get(sample_key)

            if faces:
                target_cx = faces[0][0]
                if is_cut:
                    cur_cx = target_cx
                elif abs(target_cx - cur_cx) > deadzone:
                    cur_cx = cur_cx + alpha * (target_cx - cur_cx)

                if len(faces) >= 2:
                    ordered = sorted(faces[:2], key=lambda t: t[0])
                    if is_cut:
                        cur_left_cx, cur_right_cx = ordered[0][0], ordered[1][0]
                    else:
                        if abs(ordered[0][0] - cur_left_cx) > deadzone:
                            cur_left_cx += alpha * (ordered[0][0] - cur_left_cx)
                        if abs(ordered[1][0] - cur_right_cx) > deadzone:
                            cur_right_cx += alpha * (ordered[1][0] - cur_right_cx)
            elif is_cut:
                cur_cx = 0.5

            if broll_cap is not None and (force_split_broll or broll_path is not None):
                bok, bframe = broll_cap.read()
                if not bok or bframe is None:
                    broll_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    bok, bframe = broll_cap.read()
                if bok and bframe is not None:
                    out_frame = _compose_two_panel(cropped, cur_cx, bframe, 0.5)
                else:
                    out_frame = _crop_vertical_frame(cropped, cur_cx)
            elif s_idx in two_speaker_shots:
                out_frame = _compose_two_panel(cropped, cur_left_cx, cropped, cur_right_cx)
            else:
                out_frame = _crop_vertical_frame(cropped, cur_cx)

            assert proc.stdin is not None
            proc.stdin.write(out_frame.tobytes())
            written += 1
            idx += 1
    finally:
        cap.release()
        if broll_cap is not None:
            broll_cap.release()
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait(timeout=180)
        stderr_log.seek(0)
        stderr_out = stderr_log.read().decode("utf-8", errors="replace")
        stderr_log.close()
        if rc != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg smart_reframe encode failed (rc={rc}): {stderr_out[-600:]}")

    out_probe = probe_media(out_path)
    return {
        "ok": True,
        "output_path": str(out_path),
        "detector_used": tracker.mode,
        "shots_detected": len(shots),
        "split_screen_shots": len(two_speaker_shots),
        "broll_split_enabled": broll_path is not None,
        "letterbox_cropped_px": {"top": y0, "bottom": src_h - y1},
        "frames_written": written,
        "source_frames": actual_frames,
        "telemetry": out_probe,
    }


def _fast_extract_window(ff: str, src: Path, start_sec: float, dur_sec: float, dst: Path) -> None:
    """Fast-seek extract only the selected VOD window so OpenCV/MediaPipe skips unused hours."""
    r = run_cmd(
        [
            ff,
            "-nostdin",
            "-y",
            "-ss",
            f"{max(0.0, start_sec):.3f}",
            "-i",
            str(src),
            "-t",
            f"{max(0.3, dur_sec):.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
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
            str(dst),
        ],
        timeout=120,
    )
    if r.returncode != 0 or not dst.exists():
        raise RuntimeError(f"Fast window extract failed: {(r.stderr or '')[-500:]}")


def smart_reframe(payload: dict[str, Any]) -> dict[str, Any]:
    cwd = Path(payload.get("cwd") or ".").resolve()
    video_arg = str(payload.get("video_path") or "").strip()
    plan_arg = str(payload.get("edit_plan_path") or "").strip()
    start_sec = float(payload.get("start_sec") or 0.0)
    end_sec = float(payload.get("end_sec") or 0.0)

    out_path = resolve_path(str(payload.get("output_path") or "reframed_9x16.mp4"), cwd)
    broll_arg = str(payload.get("split_screen_broll_path") or "").strip()
    broll_path = resolve_path(broll_arg, cwd) if broll_arg else None
    if broll_path and not broll_path.exists():
        broll_path = None

    spec_path = resolve_path(str(payload.get("spec_path") or "campaign_spec.json"), cwd)
    force_split_broll = False
    if spec_path.exists():
        try:
            sp = json.loads(spec_path.read_text(encoding="utf-8"))
            if sp.get("editing_profile") == "split_screen_gameplay" and broll_path is not None:
                force_split_broll = True
        except Exception:
            pass

    ff = resolve_ffmpeg_bin()

    # Mode 1: Segment-scoped reframing from edit_plan.json (fast on 30-60 min VODs!)
    if plan_arg:
        plan_path = resolve_path(plan_arg, cwd)
        if not plan_path.exists():
            raise FileNotFoundError(f"edit_plan.json not found: {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))

        targets: list[dict[str, Any]] = []
        if isinstance(plan.get("cold_open"), dict):
            targets.append(plan["cold_open"])
        for seg in plan.get("segments") or []:
            if isinstance(seg, dict):
                targets.append(seg)
        if not targets:
            raise ValueError("edit_plan.json has no segments to reframe")

        reframed_dir = cwd / "reframed_clips"
        reframed_dir.mkdir(parents=True, exist_ok=True)
        seg_summaries: list[dict[str, Any]] = []
        total_sec_processed = 0.0
        total_frames_written = 0
        detector_used = "unknown"

        with tempfile.TemporaryDirectory(prefix="clipper_reframe_seg_") as td:
            tmp = Path(td)
            for idx, entry in enumerate(targets):
                src_raw = str(entry.get("source_media") or video_arg or plan.get("source_media") or "").strip()
                if not src_raw:
                    raise ValueError(f"Segment {idx} missing source_media and no video_path fallback provided")
                src_path = resolve_path(src_raw, cwd)
                if not src_path.exists():
                    raise FileNotFoundError(f"Segment {idx} source not found: {src_path}")

                s0 = max(0.0, float(entry.get("start_sec") or 0.0))
                e0 = max(s0 + 0.4, float(entry.get("end_sec") or (s0 + 3.0)))
                # Pad 0.25s before start_sec so assemble_base_video has J-cut pre-roll audio
                ext_s = max(0.0, round(s0 - 0.25, 3))
                pad_before = round(s0 - ext_s, 3)
                ext_dur = round((e0 - s0) + pad_before + 0.08, 3)

                win_raw = tmp / f"win_{idx:02d}.mp4"
                _fast_extract_window(ff, src_path, ext_s, ext_dur, win_raw)

                seg_out = reframed_dir / f"seg_{idx:02d}_9x16.mp4"
                res = _reframe_single_clip(win_raw, seg_out, broll_path, force_split_broll)
                detector_used = res["detector_used"]
                total_sec_processed += ext_dur
                total_frames_written += int(res["frames_written"])

                entry["reframed_media"] = str(seg_out)
                entry["reframed_start_sec"] = pad_before
                entry["reframed_end_sec"] = round(pad_before + (e0 - s0), 3)
                seg_summaries.append(
                    {
                        "index": idx,
                        "window": [s0, e0],
                        "reframed_media": str(seg_out),
                        "frames_written": res["frames_written"],
                        "shots_detected": res["shots_detected"],
                    }
                )

        plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "ok": True,
            "mode": "edit_plan_segments",
            "edit_plan_path": str(plan_path),
            "reframed_dir": str(reframed_dir),
            "segments_reframed": len(seg_summaries),
            "total_seconds_processed": round(total_sec_processed, 2),
            "frames_written": total_frames_written,
            "detector_used": detector_used,
            "segments": seg_summaries,
        }

    # Mode 2 / Mode 3: Single clip (optionally fast-extracted to [start_sec, end_sec])
    if not video_arg:
        raise ValueError("Missing required parameter: video_path (or edit_plan_path)")
    video_path = resolve_path(video_arg, cwd)
    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    if end_sec > start_sec + 0.2:
        with tempfile.TemporaryDirectory(prefix="clipper_reframe_win_") as td:
            win_raw = Path(td) / "window.mp4"
            _fast_extract_window(ff, video_path, start_sec, end_sec - start_sec, win_raw)
            res = _reframe_single_clip(win_raw, out_path, broll_path, force_split_broll)
            res["mode"] = "window_extract"
            res["window_sec"] = [start_sec, end_sec]
            return res

    res = _reframe_single_clip(video_path, out_path, broll_path, force_split_broll)
    res["mode"] = "full_video"
    return res


if __name__ == "__main__":
    run_worker_main(smart_reframe)
