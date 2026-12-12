# Motion Graphics Skill (HTML5 + Anime.js + Playwright)

Load this skill via `read_file` ONLY when generating motion graphics scenes.

## 1. Design Rules
- Clean Swiss/editorial typography (`Inter`, `Space Grotesk`), crisp contrast, zero neon glow/bloom AI slop.
- Canvas: `1080x1920` (`9:16` vertical), `30fps`.
- Easing: smooth `cubicBezier(0.16, 1, 0.3, 1)` spring/deceleration curves.

## 2. Deterministic Frame-by-Frame Render Recipe
Write an HTML file (`scene.html`) using Anime.js (`https://cdnjs.cloudflare.com/ajax/libs/animejs/3.2.2/anime.min.js`) with `autoplay: false` and expose `window.seekTo(ms)` calling `tl.seek(ms)`.

Then run a small Python script via `shell` using Playwright + FFmpeg pipe:
```python
from playwright.sync_api import sync_playwright
import subprocess, imageio_ffmpeg

ff = imageio_ffmpeg.get_ffmpeg_exe()
proc = subprocess.Popen([
    ff, "-nostdin", "-y", "-f", "image2pipe", "-vcodec", "png", "-r", "30",
    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "motion.mp4"
], stdin=subprocess.PIPE)

with sync_playwright() as pw:
    b = pw.chromium.launch()
    p = b.new_page(viewport={"width": 1080, "height": 1920})
    p.goto("file:///.../scene.html", wait_until="networkidle")
    for f in range(int(duration_sec * 30)):
        p.evaluate(f"window.seekTo({f * (1000 / 30):.2f})")
        proc.stdin.write(p.screenshot(type="png"))
    b.close()
proc.stdin.close()
proc.wait()
```
