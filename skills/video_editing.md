# Video Editing Skill (FFmpeg 9:16 + Audio Mix + Subtitles)

Load this skill via `read_file` ONLY when editing, cropping, mixing, or burning text/subtitles onto video.

## 1. Inspect Duration & Visual Timestamps First
1. Run `ffmpeg -nostdin -i input.mp4` (or `ffprobe`).
2. Run `vision_inspect(input.mp4, "List what happens at each yellow timestamp label and identify the cleanest continuous >=10s segment that strictly matches the hook (e.g. active driving only, no standing/smoking/menus).")` BEFORE trimming! Keep Reel cuts tight (8–15s unless another duration is requested) and NEVER blindly cut from `-ss 0`.

## 2. Remove Letterbox Black Bars + Full-Bleed 9:16 Vertical Crop (1080x1920, 30fps)
- **NEVER use `force_original_aspect_ratio=decrease` or `pad=1080:1920`** (that shrinks 16:9 inside 9:16 and leaves giant black bars top and bottom).
- Widescreen YouTube clips (21:9 inside 16:9) often have built-in horizontal black bars: **crop `iw:ih*0.80` BEFORE scaling to `1080:1920`** so the final 9:16 frame is 100% edge-to-edge full-bleed with `BLACK_BARS=NONE`:
```bash
ffmpeg -nostdin -y -ss START -t DURATION -i input.mp4 \
  -vf "crop=iw:ih*0.80,scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,eq=contrast=1.06:saturation=1.12" \
  -c:v libx264 -preset fast -crf 19 -pix_fmt yuv420p -an clip_9x16.mp4
```

## 3. Music-Only / Mute Original Audio Mix
When brief says **music-only** or **mute original audio** (do NOT add TTS or subtitles unless asked):
```bash
ffmpeg -nostdin -y -i clip_9x16.mp4 -ss BGM_START -t DURATION -i music.mp3 \
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -af "loudnorm=I=-14:TP=-1.5:LRA=11" -shortest final.mp4
```

## 4. Sidechain Audio Ducking (Voiceover + BGM)
Only use when voiceover is explicitly requested:
```bash
ffmpeg -nostdin -y -i voice.wav -i music.mp3 \
  -filter_complex "[1:a]volume=0.28[bg];[bg][0:a]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=250[ducked];[0:a][ducked]amix=inputs=2:duration=first[a]" \
  -map "[a]" -c:a aac -b:a 192k mixed_audio.m4a
```

## 5. Clean Upper-Band `.ass` Text Overlays (9:16 Reels)
- **ONE short hook line only** (`<= 42` chars, NO surrounding `"` quotes, NEVER smash two hooks together).
- **Keep `Fontsize=52` (max `58`), `Alignment=8`, `MarginV=320`** — crisp, readable in the upper 18–25% safe band so the center car/subject stays 100% visible (NEVER huge 100px text across the middle of the screen).
```ini
[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,Arial,52,&H00FFFFFF,&H000000FF,&H00000000,&HC0000000,-1,0,0,0,100,100,0,0,3,16,0,8,90,90,320,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:15.00,Hook,,0,0,0,,pov: night drive in vice city with this beat on
```
- Pass relative `ass=overlay.ass` inside the workspace on Windows, and make sure the `Dialogue` end time matches the exact trimmed video duration (e.g., `0:00:12.00` for a `12s` clip) so text stays visible on every frame.
- Always run `ffprobe` AND `vision_inspect` on `final.mp4` verifying `BLACK_BARS=NONE`, clean upper-band text, and 100% visual match on every frame.
