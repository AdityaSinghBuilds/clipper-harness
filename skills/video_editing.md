# Video Editing Playbook (Editor-Grade 9:16 Pipeline)

Load this skill via `read_file` before producing or editing any short-form clip. **Always use the structured `workers/` tools below instead of hand-writing raw FFmpeg `drawtext`, static center crops, or frozen `.ass` lines in `shell`.**

---

## Standard End-to-End Editorial Workflow

1. **Compile Campaign Rules (`compile_campaign_pdf`)**
   - If a Whop Content Rewards or campaign brief PDF is provided, run `compile_campaign_pdf(pdf_path=...)` first.
   - Outputs schema-validated `campaign_spec.json` (`duration_bounds`, `mandatory_overlays`, `prohibited`, `editing_profile`, `audio_policy`, `approved_sources`).

2. **Source Media Cleanly**
   - For YouTube VODs, run `fetch_subtitles(url_or_query=...)` first (~2s) to inspect timestamps before downloading heavy files.
   - When downloading via `yt-dlp`, **never** pass `--download-sections` (it delegates raw GoogleVideo URLs to external FFmpeg and triggers HTTP 403). Use native `yt-dlp`:
     ```bash
     yt-dlp --restrict-filenames --no-playlist --socket-timeout 15 \
       -f "bv*[height<=720][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b" \
       --merge-output-format mp4 -o "%(id)s.%(ext)s" "<url_or_ytsearch>"
     ```
   - Normalize any filenames containing spaces, emojis, or `&` using `rename_file`.

3. **Transcribe & Map Pacing (`transcribe_media`)**
   - Run `transcribe_media(media_path=...)` on local video/audio (handles any length via 8-min `16kHz` mono MP3 chunks -> Groq `whisper-large-v3-turbo`).
   - Writes global word timestamps (`transcript_words.json`), silence intervals (`silencedetect`), and RMS energy peaks without truncating tool output.

4. **Direct the Edit (`analyze_transcript`)**
   - Run `analyze_transcript(transcript_path="transcript_words.json", spec_path="campaign_spec.json", media_path=...)`.
   - Outputs `edit_plan.json` with optional `cold_open`, word-boundary-snapped `segments`, `j_cut_ms` (80–150ms), natural pause compression, purposeful `motion_beats` every 3–5s, and `compliance_overlays`.

5. **Segment-Scoped 9:16 Smart Reframing (`smart_reframe`)**
   - **Never reframe an entire 30–60 min VOD.** Pass `edit_plan_path="edit_plan.json"` (or `start_sec`/`end_sec`):
     `smart_reframe(edit_plan_path="edit_plan.json", video_path=..., split_screen_broll_path=...)`.
   - Fast-extracts ONLY the selected segments (with 0.25s J-cut audio pre-roll padding), detects letterbox bars, finds shot cuts (PySceneDetect), tracks faces smoothly (MediaPipe Tasks `FaceDetector` + dead-zone smoothing + OpenCV saliency fallback), and writes per-segment `reframed_media` paths straight into `edit_plan.json`.

6. **Assemble & Master Audio (`assemble_base_video`)**
   - Run `assemble_base_video(edit_plan_path="edit_plan.json", bgm_path=..., voiceover_path=...)` (automatically uses the per-segment reframed clips from Step 5).
   - Merges cuts with **duration-preserving J-cuts** (zero lip-sync drift), compresses dead pauses >0.35s to ~0.12s breaths (`assembled_timeline` synced with captions), mixes procedural `sfx_cues`, applies emphasis punch-in zooms (`1.0x -> 1.07x`), and masters audio (`highpass=80`, `acompressor`, `-14 LUFS` `loudnorm`, sidechain BGM ducking).

7. **Render Motion Overlays & Kinetic Captions (`render_motion_overlay`)**
   - Run `render_motion_overlay(base_video_path="assembled_base.mp4", quality="final", output_path="final_clip.mp4")`.
   - Use `quality="draft"` (`540x960`, 15fps) for rapid iteration before final `1080x1920` 30fps export.

8. **Hard Compliance Gate & Visual QA (`validate_compliance` -> `vision_inspect`)**
   - Run `validate_compliance(video_path="final_clip.mp4")` to verify duration bounds, `1080x1920`, single H.264 `yuv420p` stream, `-14 LUFS`, banned words, and mandatory overlays.
   - Run `vision_inspect(media_path="final_clip.mp4", question="Verify framing, safe zones, typography, and verbatim campaign overlays.")` and fix any reported `FAIL` items before delivering.
