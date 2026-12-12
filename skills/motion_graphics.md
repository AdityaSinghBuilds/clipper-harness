# Motion Graphics & Kinetic Captions Playbook (Playwright Virtual-Clock RGBA)

Load this skill via `read_file` when customizing titles, kinetic captions, callout cards, or Whop compliance overlays.

## 1. Use `render_motion_overlay` (Never Hand-Code Opaque Screenshot Scripts)
- Do **not** hand-write throwaway Playwright/Python screenshot scripts or external-CDN Anime.js pages in `shell`.
- `render_motion_overlay` drives the 100% offline, zero-CDN template (`workers/templates/overlay.html`) with a deterministic virtual clock (`performance.now`, `Date.now`, `requestAnimationFrame`, `document.getAnimations()`) advancing exactly `1000/fps` ms per frame.
- Transparent RGBA frames (`omit_background=True`) are composited in one FFmpeg pass (`overlay=format=auto:eof_action=pass`) onto the crisp base video.

## 2. Editorial Design & Platform Safe Zones
- **Aesthetic:** Crisp Swiss/editorial sans-serif typography, subtle dark legibility scrims, warm amber active-word emphasis (`#F5C542`), smooth spring/cubic-bezier easing—zero neon RGB glow or plastic 3D bloat.
- **Strict 9:16 Safe Box:** All components stay strictly clear of:
  - Top `14%` (status bar / Reels & Shorts headers)
  - Bottom `22%` (caption/audio drawer)
  - Right `15%` (like/comment/share rail)
  - Left `6%` (edge breathing room)

## 3. Supported `edit_plan.json` Motion Beats
Populate `motion_beats` in `edit_plan.json` (every 3–5 seconds for natural pattern interrupts):
- `hook_title_card`: `{ "type": "hook_title_card", "start_sec": 0.0, "end_sec": 2.4, "label": "HIGHLIGHT", "title": "...", "subtitle": "..." }`
- `stat_callout`: `{ "type": "stat_callout", "start_sec": 4.2, "end_sec": 6.4, "label": "KEY STAT", "text": "..." }`
- `quote_pop`: `{ "type": "quote_pop", "start_sec": 8.5, "end_sec": 10.8, "label": "KEY QUOTE", "text": "..." }`
- `zoom_punch`: `{ "type": "zoom_punch", "start_sec": 4.0, "end_sec": 5.5, "scale": 1.07 }` (executed in `assemble_base_video`)
- `cta_end_card`: `{ "type": "cta_end_card", "start_sec": 12.5, "end_sec": 14.8, "title": "..." }`

## 4. Draft vs. Final Modes
- `quality="draft"` (`540x960`, `15fps`): Fast visual iteration & layout verification.
- `quality="final"` (`1080x1920`, `30fps` or `60fps`): Delivery-grade crisp compositing (`H.264`, `yuv420p`, `+faststart`).
