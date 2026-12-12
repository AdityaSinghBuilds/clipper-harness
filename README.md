<div align="center">
  <img src="assets/logo.png" alt="Clipbot / clipper-harness Logo" width="210" />

  <h1>clipper-harness</h1>

  <p>
    <strong>Autonomous PC Video-Creation &amp; 9:16 Clipping Agent Harness</strong><br />
    Powered exclusively by free-tier AI models &amp; local media tooling (FFmpeg, yt-dlp, WebView2 / Playwright).
  </p>

  <p>
    <a href="https://github.com/AdityaSinghBuilds/clipper-harness/releases/tag/v0.2.0">
      <img src="https://img.shields.io/badge/release-v0.2.0-e04f3e?style=for-the-badge&logo=github" alt="Release v0.2.0" />
    </a>
    <img src="https://img.shields.io/badge/Go-1.27+-00ADD8?style=for-the-badge&logo=go&logoColor=white" alt="Go 1.27+" />
    <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/License-MIT-18181b?style=for-the-badge" alt="MIT License" />
    </a>
  </p>

  <p>
    <a href="https://github.com/AdityaSinghBuilds/clipper-harness/releases/tag/v0.2.0">Download Windows Release</a> •
    <a href="#-quick-start-windows-binary">Quick Start</a> •
    <a href="#-build-from-source">Build from Source</a> •
    <a href="#-free-tier-model-stack">Free-Tier Stack</a>
  </p>
</div>

---

## Highlights

| Capability | Details |
| :--- | :--- |
| **Dual PC Runtimes** | Standalone **Go + WebView2 Desktop &amp; CLI** (`clipper.exe`) plus full **Python CLI &amp; FastAPI Web UI** (`clipper/`). |
| **9:16 Vertical Pipeline** | Automated sourcing (`yt-dlp`), letterbox removal, smart vertical crop/scale (`1080x1920`), and `.ass` safe-zone caption burning (`FFmpeg`). |
| **3 Free-Tier Keys Only** | Uses **Groq**, **Google AI Studio (Gemini)**, and **NVIDIA NIM**—zero paid subscriptions required. |
| **Automated Vision QA** | Inspects contact-sheet frames and stream metadata before final delivery to catch black bars or cut-off text. |
| **Local Credential Vault** | Keys stay strictly local in `.env` and `~/.clipper/credentials.json` (never committed). |

---

## Quick Start (Windows Binary)

1. Download **`clipper-v0.2.0-windows-amd64.zip`** from the [v0.2.0 Release](https://github.com/AdityaSinghBuilds/clipper-harness/releases/tag/v0.2.0) and extract it.
2. Launch **`clipper.exe`** to open the native Desktop WebView2 UI, or use the CLI:
   ```powershell
   .\clipper.exe debug
   .\clipper.exe run "Cut an 8s 9:16 night-drive clip with captions"
   ```
3. Add your 3 free API keys in the UI (or copy `.env.example` to `.env`).
4. Ensure `ffmpeg` and `yt-dlp` are available on your `PATH`.

---

## Build from Source

### Go Standalone Desktop &amp; CLI (`clipper.exe`)

```powershell
go build -trimpath -ldflags="-s -w" -o clipper.exe .
```

### Python Package &amp; Web UI

```bash
pip install -e .

# Launch the local API Key Manager & Debug Console (http://127.0.0.1:8765)
clipper ui

# Verify dependencies and API connectivity
clipper debug --auto-install
```

---

## Free-Tier Model Stack

| Role | Provider | Model |
| :--- | :--- | :--- |
| **Orchestrator &amp; PDF Parser** | Google AI Studio | `gemini-3.8-flash` / `gemini-3.5-flash` |
| **Fast JSON &amp; Script Hooks** | Groq | `qwen/qwen3.8-27b`, `openai/gpt-oss-120b` |
| **Expressive Voiceover** | Groq / Gemini | `canopylabs/orpheus-v1-english`, `gemini-3.8-flash-lite-tts` |
| **Word-Level Subtitles** | Groq | `whisper-large-v3-turbo` |
| **Vision Frame QA** | NVIDIA NIM | `nvidia/nemotron-3.5-super-vl-120b-a12b` |

Configure keys via `.env` (see [`.env.example`](.env.example)) or directly in the UI.

---

## Project Layout

```text
clipper-harness/
├── assets/logo.png        # Repository logo
├── main.go / *.go         # Go Desktop WebView2 + CLI entrypoint & agent tools
├── ui.html                # Embedded monochrome desktop UI
├── clipper/               # Python CLI, model router, diagnostics & FastAPI UI
├── skills/                # Specialized editing, voice-acting & motion-graphics guides
├── .env.example           # Template configuration (no secrets)
└── LICENSE                # MIT License
```

---

<div align="center">
  <sub>Released under the <a href="LICENSE">MIT License</a> • Built for autonomous local media workflows</sub>
</div>
