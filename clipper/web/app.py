"""Minimal localhost Key Vault FastAPI app (`clipper keys`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from clipper.config import API_KEY_NAMES, load_masked_credentials, save_credentials
from clipper.router import ClipperModelRouter

app = FastAPI(title="clipper-keys", version="0.5.0")
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_router = ClipperModelRouter()


class KeyTestPayload(BaseModel):
    provider: str
    env_key: str
    api_key: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
async def serve_vault() -> HTMLResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/keys")
async def get_keys() -> dict[str, Any]:
    masked = load_masked_credentials()
    return {"masked": masked, "configured": {k: bool(masked.get(k)) for k in API_KEY_NAMES}}


@app.post("/api/keys/save-test")
async def save_and_test_key(payload: KeyTestPayload) -> dict[str, Any]:
    provider = payload.provider.lower().strip()
    if provider not in {"groq", "gemini", "nvidia"}:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider}")
    if payload.api_key and payload.api_key.strip():
        save_credentials({payload.env_key: payload.api_key.strip()})
        _router.reload()
    res = await _router.discover_models(provider)  # type: ignore[arg-type]
    masked = load_masked_credentials()
    return {"provider": provider, "masked": masked.get(payload.env_key, ""), **res}
