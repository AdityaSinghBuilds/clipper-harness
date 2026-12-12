# clipper-harness

Autonomous standalone PC video-creation and clipping agent (`1080x1920`, 9:16) powered by **free-tier AI models** and local media tooling (`FFmpeg`, `yt-dlp`, WebView2 / Playwright).

## Features

- **Two PC Runtimes Included:**
  - **Go Standalone Desktop + CLI (`main.go` -> `clipper.exe`):** Native Windows WebView2 UI + single-binary CLI (`clipper`, `clipper run "..."`, `clipper debug`).
  - **Python CLI + FastAPI Web UI (`clipper/`):** Cross-platform Python package (`clipper ui`, `clipper debug --auto-install`, `clipper run "..."`).
- **3 Free-Tier API Keys Only:**
  - `GROQ_API_KEY` — Fast JSON/LLM routing, Orpheus TTS, Whisper Large v3 Turbo
  - `GEMINI_API_KEY` — Multimodal PDF & orchestration (`gemini-3.8-flash` / `gemini-3.5-flash`)
  - `NVIDIA_API_KEY` — Vision QA (`nvidia/nemotron-3.5-super-vl-120b-a12b`)
- **Zero-Key Local Tooling:** FFmpeg processing, `yt-dlp` sourcing, `.ass` safe-zone caption burning, and automated visual QA inspection.

---

## Quick Start (Windows Release Binary)

1. Download `clipper-v0.2.0-windows-amd64.zip` from **Releases** and extract it.
2. Run `clipper.exe` (opens the Desktop WebView2 UI) or copy `.env.example` to `.env` and add your keys.
3. Ensure `ffmpeg` and `yt-dlp` are on your `PATH` (or run `clipper debug`).

---

## Build from Source

### Go Standalone Binary (Windows)

```powershell
go build -trimpath -ldflags="-s -w" -o clipper.exe .
```

### Python Package

```bash
pip install -e .
clipper ui
```

Save your 3 API keys in the UI (stored locally in `.env` and `~/.clipper/credentials.json`—never committed to Git).
