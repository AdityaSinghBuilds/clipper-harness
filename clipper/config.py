"""Configuration and dual credential persistence (.env + ~/.clipper/credentials.json)."""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values, set_key
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

API_KEY_NAMES = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "NVIDIA_API_KEY",
)


def _default_project_root() -> Path:
    if getattr(sys, "frozen", False):
        home_root = Path.home() / ".clipper"
        home_root.mkdir(parents=True, exist_ok=True)
        return home_root
    return Path(__file__).resolve().parent.parent


def _credentials_file() -> Path:
    cfg_dir = Path.home() / ".clipper"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir / "credentials.json"


def _reject_paid_gemini4(model_name: str) -> str:
    lowered = model_name.strip().lower()
    if "gemini-4" in lowered or "hydrogen" in lowered:
        raise ValueError(
            f"Model '{model_name}' is disallowed. Only verified free-tier models are permitted."
        )
    return model_name


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables, `.env`, and `~/.clipper/credentials.json`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Strictly 3 AI API Keys
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    nvidia_api_key: Optional[str] = Field(default=None, alias="NVIDIA_API_KEY")

    # Provider OpenAI-Compatible Base URLs
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROQ_BASE_URL",
    )
    gemini_openai_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai/",
        alias="GEMINI_OPENAI_BASE_URL",
    )
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        alias="NVIDIA_BASE_URL",
    )

    # Verified Free-Tier Models
    orchestrator_model: str = Field(default="gemini-3.8-flash", alias="ORCHESTRATOR_MODEL")
    fast_json_model: str = Field(default="qwen/qwen3.8-27b", alias="FAST_JSON_MODEL")
    vision_model: str = Field(
        default="nvidia/nemotron-3.5-super-vl-120b-a12b", alias="VISION_MODEL"
    )
    motion_coder_model: str = Field(
        default="deepseek-ai/deepseek-v3.2", alias="MOTION_CODER_MODEL"
    )
    groq_tts_model: str = Field(
        default="canopylabs/orpheus-v1-english", alias="GROQ_TTS_MODEL"
    )
    groq_tts_voice: str = Field(default="troy", alias="GROQ_TTS_VOICE")
    gemini_tts_model: str = Field(
        default="gemini-3.8-flash-lite-tts", alias="GEMINI_TTS_MODEL"
    )
    groq_whisper_model: str = Field(
        default="whisper-large-v3-turbo", alias="GROQ_WHISPER_MODEL"
    )
    whisper_model_size: str = Field(default="base.en", alias="WHISPER_MODEL_SIZE")

    # Execution & Retry Limits
    max_agent_iterations: int = Field(default=25, ge=1, le=100, alias="MAX_AGENT_ITERATIONS")
    max_qa_retries: int = Field(default=3, ge=1, le=10, alias="MAX_QA_RETRIES")
    api_max_retries: int = Field(default=4, ge=1, le=10, alias="API_MAX_RETRIES")
    api_timeout_sec: float = Field(default=120.0, gt=5.0, alias="API_TIMEOUT_SEC")

    # Video Defaults
    default_width: int = Field(default=1080, alias="DEFAULT_WIDTH")
    default_height: int = Field(default=1920, alias="DEFAULT_HEIGHT")
    default_fps: int = Field(default=30, alias="DEFAULT_FPS")

    project_root: Path = Field(default_factory=_default_project_root)

    @field_validator(
        "orchestrator_model",
        "fast_json_model",
        "vision_model",
        "motion_coder_model",
        "gemini_tts_model",
    )
    @classmethod
    def _validate_free_tier_model(cls, value: str) -> str:
        return _reject_paid_gemini4(value)

    @property
    def skills_dir(self) -> Path:
        local = self.project_root / "skills"
        if local.exists():
            return local
        for base in (getattr(sys, "_MEIPASS", None), Path(sys.executable).parent / "_internal", Path(sys.executable).parent):
            if base:
                cand = Path(base) / "skills"
                if cand.exists():
                    return cand
        return local

    @property
    def runs_dir(self) -> Path:
        path = self.project_root / "runs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def env_path(self) -> Path:
        return self.project_root / ".env"


def _load_credentials_overlay() -> dict[str, str]:
    """Read saved keys from ~/.clipper/credentials.json and .env without failing."""
    merged: dict[str, str] = {}
    cred_path = _credentials_file()
    if cred_path.exists():
        try:
            raw = json.loads(cred_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if k in API_KEY_NAMES and isinstance(v, str) and v.strip():
                        merged[k] = v.strip()
        except Exception:
            pass

    env_file = _default_project_root() / ".env"
    if env_file.exists():
        for k, v in dotenv_values(env_file).items():
            if k in API_KEY_NAMES and isinstance(v, str) and v.strip():
                merged[k] = v.strip()

    return merged


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance, hydrated from credentials.json + .env."""
    overlay = _load_credentials_overlay()
    for k, v in overlay.items():
        if not os.environ.get(k):
            os.environ[k] = v
    return Settings()


def reload_settings() -> Settings:
    """Clear cache and reload Settings from disk and environment."""
    get_settings.cache_clear()
    return get_settings()


def save_credentials(updates: dict[str, str]) -> dict[str, str]:
    """Persist API keys to both project `.env` and `~/.clipper/credentials.json`, then reload."""
    settings = get_settings()
    env_file = settings.env_path
    if not env_file.exists():
        env_file.write_text("", encoding="utf-8")

    cred_path = _credentials_file()
    existing_json: dict[str, str] = {}
    if cred_path.exists():
        try:
            existing_json = json.loads(cred_path.read_text(encoding="utf-8"))
        except Exception:
            existing_json = {}

    for key_name in API_KEY_NAMES:
        if key_name in updates:
            val = (updates[key_name] or "").strip()
            if val:
                os.environ[key_name] = val
                set_key(str(env_file), key_name, val)
                existing_json[key_name] = val
            else:
                os.environ.pop(key_name, None)
                existing_json.pop(key_name, None)

    cred_path.write_text(json.dumps(existing_json, indent=2), encoding="utf-8")
    reload_settings()
    return load_masked_credentials()


def mask_key(value: Optional[str]) -> str:
    """Return a compact, safely masked representation of an API key."""
    if not value:
        return ""
    v = value.strip()
    if len(v) <= 8:
        return "•" * len(v)
    return f"{v[:4]}••••{v[-4:]}"


def load_masked_credentials() -> dict[str, str]:
    """Return masked status for all supported API keys."""
    s = get_settings()
    raw = {
        "GROQ_API_KEY": s.groq_api_key,
        "GEMINI_API_KEY": s.gemini_api_key,
        "NVIDIA_API_KEY": s.nvidia_api_key,
    }
    return {k: mask_key(v) for k, v in raw.items()}
