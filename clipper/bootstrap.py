"""OS-aware auto-installer for FFmpeg, Playwright Chromium, and Python dependencies."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

LogCallback = Optional[Callable[[str], None]]

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("fastapi", "fastapi>=0.115.0"),
    ("uvicorn", "uvicorn[standard]>=0.30.0"),
    ("multipart", "python-multipart>=0.0.9"),
    ("mcp", "mcp>=1.1.0,<2.0.0"),
    ("openai", "openai>=1.50.0"),
    ("google.genai", "google-genai>=0.5.0"),
    ("fitz", "pymupdf>=1.24.10"),
    ("pydantic", "pydantic>=2.8.0"),
    ("typer", "typer>=0.12.5"),
    ("rich", "rich>=13.8.0"),
    ("httpx", "httpx>=0.27.2"),
    ("PIL", "Pillow>=10.4.0"),
    ("playwright", "playwright>=1.47.0"),
    ("imageio_ffmpeg", "imageio-ffmpeg>=0.5.1"),
    ("edge_tts", "edge-tts>=6.1.12"),
    ("faster_whisper", "faster-whisper>=1.0.3"),
    ("yt_dlp", "yt-dlp>=2024.8.6"),
    ("cv2", "opencv-python>=4.10.0"),
    ("mediapipe", "mediapipe>=0.10.14"),
    ("scenedetect", "scenedetect>=0.6.4"),
]


def _emit(log_cb: LogCallback, msg: str) -> None:
    if log_cb:
        log_cb(msg)


def detect_environment() -> dict[str, Any]:
    """Detect host OS, Termux/Android, and available system package manager."""
    sys_name = platform.system()
    is_termux = bool(os.environ.get("TERMUX_VERSION")) or Path("/data/data/com.termux").exists()

    pkg_mgr: Optional[str] = None
    if is_termux and shutil.which("pkg"):
        pkg_mgr = "pkg"
    elif sys_name == "Windows":
        if shutil.which("winget"):
            pkg_mgr = "winget"
        elif shutil.which("choco"):
            pkg_mgr = "choco"
    elif sys_name == "Darwin":
        if shutil.which("brew"):
            pkg_mgr = "brew"
    elif sys_name == "Linux":
        for candidate in ("apt-get", "pacman", "dnf", "apk"):
            if shutil.which(candidate):
                pkg_mgr = candidate
                break

    return {
        "os": "Android/Termux" if is_termux else sys_name,
        "arch": platform.machine(),
        "python": platform.python_version(),
        "package_manager": pkg_mgr,
    }


def resolve_ffmpeg_bin() -> Optional[str]:
    """Return path to ffmpeg binary from PATH or imageio-ffmpeg fallback."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _win_no_window_kwargs() -> dict[str, Any]:
    if platform.system() == "Windows":
        return {"stdin": subprocess.DEVNULL, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {"stdin": subprocess.DEVNULL}


def ensure_python_packages(log_cb: LogCallback = None) -> dict[str, Any]:
    """Check all required Python packages and pip-install any missing ones."""
    if _is_frozen():
        _emit(log_cb, "[OK] Running in bundled desktop app (Python dependencies pre-packaged).")
        return {"ok": True, "installed": [], "missing_before": [], "frozen": True}

    missing = [pip_spec for mod_name, pip_spec in REQUIRED_PACKAGES if importlib.util.find_spec(mod_name) is None]
    if not missing:
        _emit(log_cb, f"[OK] All {len(REQUIRED_PACKAGES)} Python packages are installed.")
        return {"ok": True, "installed": [], "missing_before": []}

    _emit(log_cb, f"[INSTALL] Installing missing Python packages: {', '.join(missing)}")
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", *missing]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, **_win_no_window_kwargs())
    if res.returncode != 0:
        _emit(log_cb, f"[ERROR] pip install failed: {res.stderr[-300:]}")
        return {"ok": False, "error": res.stderr[-400:], "attempted": missing}

    _emit(log_cb, f"[OK] Successfully installed {len(missing)} Python package(s).")
    return {"ok": True, "installed": missing}


def ensure_ffmpeg(log_cb: LogCallback = None) -> dict[str, Any]:
    """Ensure ffmpeg & ffprobe are available, installing via OS package manager or imageio-ffmpeg."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        _emit(log_cb, "[OK] ffmpeg and ffprobe already present on PATH.")
        return {"ok": True, "ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe")}

    env = detect_environment()
    mgr = env.get("package_manager")
    _emit(log_cb, f"[INSTALL] FFmpeg missing on PATH. Detected OS={env['os']}, pkg_mgr={mgr}")

    install_cmds: dict[str, list[str]] = {
        "winget": ["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--accept-source-agreements", "--accept-package-agreements"],
        "choco": ["choco", "install", "ffmpeg", "-y"],
        "brew": ["brew", "install", "ffmpeg"],
        "apt-get": ["apt-get", "update", "&&", "apt-get", "install", "-y", "ffmpeg"],
        "pacman": ["pacman", "-S", "--noconfirm", "ffmpeg"],
        "dnf": ["dnf", "install", "-y", "ffmpeg"],
        "pkg": ["pkg", "install", "-y", "ffmpeg"],
    }

    if mgr and mgr in install_cmds:
        cmd = install_cmds[mgr]
        if mgr == "apt-get":
            subprocess.run(["apt-get", "update"], capture_output=True, check=False, **_win_no_window_kwargs())
            res = subprocess.run(["apt-get", "install", "-y", "ffmpeg"], capture_output=True, text=True, check=False, **_win_no_window_kwargs())
        else:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, **_win_no_window_kwargs())
        if res.returncode == 0 and shutil.which("ffmpeg"):
            _emit(log_cb, "[OK] FFmpeg installed via OS package manager.")
            return {"ok": True, "ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe")}

    # Fallback: imageio-ffmpeg (already bundled when frozen)
    if not _is_frozen():
        _emit(log_cb, "[INSTALL] Falling back to imageio-ffmpeg bundled binary...")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "imageio-ffmpeg"], capture_output=True, check=False, **_win_no_window_kwargs())
    fallback_exe = resolve_ffmpeg_bin()
    if fallback_exe:
        _emit(log_cb, f"[OK] FFmpeg available via imageio-ffmpeg: {fallback_exe}")
        return {"ok": True, "ffmpeg": fallback_exe, "ffprobe": shutil.which("ffprobe")}

    _emit(log_cb, "[FAIL] Could not install FFmpeg automatically. Install manually and add to PATH.")
    return {"ok": False, "error": "FFmpeg installation failed"}


def ensure_playwright_chromium(log_cb: LogCallback = None) -> dict[str, Any]:
    """Verify Playwright Chromium binary exists; install automatically if missing."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            exe = Path(pw.chromium.executable_path)
            if exe.exists():
                _emit(log_cb, f"[OK] Playwright Chromium found at {exe}")
                return {"ok": True, "executable": str(exe)}
    except Exception:
        pass

    _emit(log_cb, "[INSTALL] Installing Playwright Chromium browser...")
    if _is_frozen():
        # Never invoke sys.executable -m playwright in frozen .exe (would re-spawn the app).
        from playwright._impl._driver import compute_driver_executable, get_driver_env

        driver_exec, driver_cli = compute_driver_executable()
        cmd = [str(driver_exec), str(driver_cli), "install", "chromium"]
        res = subprocess.run(cmd, env=get_driver_env(), capture_output=True, text=True, check=False, **_win_no_window_kwargs())
    else:
        res = subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            capture_output=True,
            text=True,
            check=False,
            **_win_no_window_kwargs(),
        )
    if res.returncode != 0:
        _emit(log_cb, f"[ERROR] playwright install chromium failed: {res.stderr[-300:]}")
        return {"ok": False, "error": res.stderr[-400:]}

    if platform.system() == "Linux" and not _is_frozen():
        subprocess.run(
            [sys.executable, "-m", "playwright", "install-deps", "chromium"],
            capture_output=True,
            check=False,
            **_win_no_window_kwargs(),
        )

    _emit(log_cb, "[OK] Playwright Chromium installed successfully.")
    return {"ok": True, "installed": True}


def run_auto_install(log_cb: LogCallback = None) -> dict[str, Any]:
    """Run full OS-aware auto-installer sequence."""
    env = detect_environment()
    _emit(log_cb, f"[ENV] OS={env['os']} ({env['arch']}) | Python={env['python']} | PkgMgr={env['package_manager']}")
    pkg_res = ensure_python_packages(log_cb=log_cb)
    ff_res = ensure_ffmpeg(log_cb=log_cb)
    pw_res = ensure_playwright_chromium(log_cb=log_cb)
    ok = bool(pkg_res.get("ok") and ff_res.get("ok") and pw_res.get("ok"))
    return {
        "ok": ok,
        "environment": env,
        "python_packages": pkg_res,
        "ffmpeg": ff_res,
        "playwright": pw_res,
    }
