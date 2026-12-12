"""3-provider free-tier LLM/VLM router (Gemini 3.8 Flash + Groq + NVIDIA NIM) with live /models discovery."""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from clipper.config import Settings, get_settings, reload_settings

RouterRole = Literal["orchestrator", "pdf_parser", "fast_json", "vision_qa", "motion_coder"]


@dataclass
class EndpointTarget:
    """Concrete provider endpoint and verified free-tier model."""

    provider: Literal["gemini", "groq", "nvidia"]
    model: str
    client: AsyncOpenAI


def _assert_free_model(model_id: str) -> str:
    lowered = model_id.strip().lower()
    if "gemini-4" in lowered or "hydrogen" in lowered:
        raise ValueError(f"Disallowed paid/Gemini-4 model requested: {model_id}")
    return model_id


class ClipperModelRouter:
    """Routes chat, tool-calling, JSON, motion coding, and vision QA across verified free-tier endpoints."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._clients: dict[str, AsyncOpenAI] = {}
        self._discovered_models: dict[str, list[str]] = {}
        self._last_call_ts: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._provider_locks: dict[str, asyncio.Lock] = {}
        self._min_interval_sec: dict[str, float] = {"nvidia": 1.6, "groq": 1.2, "gemini": 1.2}
        self._orchestrator_override: Optional[tuple[Literal["gemini", "groq", "nvidia"], str]] = None
        self._init_clients()

    def set_orchestrator_override(self, model_spec: str) -> None:
        """Pin primary orchestrator model (e.g. 'gemini-3.8-flash', 'groq/openai/gpt-oss-120b')."""
        spec = _assert_free_model(model_spec.strip())
        if spec.startswith("groq/"):
            self._orchestrator_override = ("groq", spec[len("groq/"):])
        elif spec.startswith("gemini/"):
            self._orchestrator_override = ("gemini", spec[len("gemini/"):])
        elif spec.startswith("gemini-"):
            self._orchestrator_override = ("gemini", spec)
        elif spec.startswith("nvidia/"):
            self._orchestrator_override = ("nvidia", spec)
        else:
            self._orchestrator_override = ("nvidia", spec)

    def _init_clients(self) -> None:
        self._clients.clear()
        if self.settings.gemini_api_key:
            self._clients["gemini"] = AsyncOpenAI(
                api_key=self.settings.gemini_api_key,
                base_url=self.settings.gemini_openai_base_url,
                timeout=self.settings.api_timeout_sec,
            )
        if self.settings.groq_api_key:
            self._clients["groq"] = AsyncOpenAI(
                api_key=self.settings.groq_api_key,
                base_url=self.settings.groq_base_url,
                timeout=self.settings.api_timeout_sec,
            )
        if self.settings.nvidia_api_key:
            self._clients["nvidia"] = AsyncOpenAI(
                api_key=self.settings.nvidia_api_key,
                base_url=self.settings.nvidia_base_url,
                timeout=self.settings.api_timeout_sec,
            )

    def reload(self) -> None:
        """Hot-reload settings and re-initialize OpenAI clients after API keys change."""
        self.settings = reload_settings()
        self._discovered_models.clear()
        self._init_clients()

    def _role_chain(self, role: RouterRole) -> list[tuple[Literal["gemini", "groq", "nvidia"], str]]:
        if role == "orchestrator":
            base = [
                ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b"),
                ("nvidia", _assert_free_model(self.settings.vision_model)),
                ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
                ("groq", "openai/gpt-oss-120b"),
                ("gemini", "gemini-2.5-flash"),
            ]
            if self._orchestrator_override:
                return [self._orchestrator_override] + [x for x in base if x != self._orchestrator_override]
            return base
        if role == "pdf_parser":
            return [
                ("gemini", "gemini-2.5-flash"),
                ("gemini", "gemini-3.5-flash-lite"),
                ("nvidia", _assert_free_model(self.settings.vision_model)),
            ]
        if role == "fast_json":
            return [
                ("groq", _assert_free_model(self.settings.fast_json_model)),
                ("groq", "openai/gpt-oss-120b"),
                ("gemini", _assert_free_model(self.settings.orchestrator_model)),
            ]
        if role == "vision_qa":
            return [
                ("nvidia", _assert_free_model(self.settings.vision_model)),
                ("gemini", _assert_free_model(self.settings.orchestrator_model)),
                ("gemini", "gemini-3.6-flash"),
                ("gemini", "gemini-3.5-flash-lite"),
            ]
        if role == "motion_coder":
            top_ds = self._pick_dynamic_deepseek() or _assert_free_model(self.settings.motion_coder_model)
            return [
                ("nvidia", top_ds),
                ("gemini", _assert_free_model(self.settings.orchestrator_model)),
                ("groq", "openai/gpt-oss-120b"),
            ]
        raise ValueError(f"Unknown router role: {role}")

    def _pick_dynamic_deepseek(self) -> Optional[str]:
        nvidia_models = self._discovered_models.get("nvidia", [])
        for candidate in ("deepseek-ai/deepseek-v3.2", "deepseek-ai/deepseek-v3.1", "deepseek-ai/deepseek-r1"):
            if candidate in nvidia_models:
                return candidate
        for m in nvidia_models:
            if "deepseek" in m.lower():
                return m
        return None

    def _targets_for_role(self, role: RouterRole) -> list[EndpointTarget]:
        targets: list[EndpointTarget] = []
        for provider, model in self._role_chain(role):
            client = self._clients.get(provider)
            if client is not None:
                targets.append(EndpointTarget(provider=provider, model=model, client=client))
        if not targets:
            raise RuntimeError(
                f"No configured API keys available for role='{role}'. "
                "Add GEMINI_API_KEY, GROQ_API_KEY, or NVIDIA_API_KEY via `clipper ui` or `.env`."
            )
        return targets

    async def discover_models(
        self, provider: Literal["gemini", "groq", "nvidia"]
    ) -> dict[str, Any]:
        """Query the provider's live `/models` endpoint to verify key validity and available models."""
        if provider == "gemini":
            key = self.settings.gemini_api_key
            url = f"{self.settings.gemini_openai_base_url.rstrip('/')}/models"
        elif provider == "groq":
            key = self.settings.groq_api_key
            url = f"{self.settings.groq_base_url.rstrip('/')}/models"
        elif provider == "nvidia":
            key = self.settings.nvidia_api_key
            url = f"{self.settings.nvidia_base_url.rstrip('/')}/models"
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        if not key:
            return {"ok": False, "status_code": None, "models": [], "error": f"{provider.upper()} API key not set"}

        headers = {"Authorization": f"Bearer {key}"}
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(url, headers=headers)
            rate_headers = {
                k: v for k, v in resp.headers.items()
                if "ratelimit" in k.lower() or "retry-after" in k.lower()
            }
            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "status_code": resp.status_code,
                    "models": [],
                    "rate_limit": rate_headers,
                    "error": resp.text[:400],
                }
            data = resp.json()
            ids = [
                m.get("id", "").replace("models/", "")
                for m in data.get("data", [])
                if m.get("id")
            ]
            self._discovered_models[provider] = ids
            return {
                "ok": True,
                "status_code": resp.status_code,
                "models": ids,
                "rate_limit": rate_headers,
            }

    async def _pace_provider(self, provider: str) -> None:
        """Enforce gentle per-provider spacing to prevent RPM/TPM bursts."""
        lock = self._provider_locks.setdefault(provider, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            cd = self._cooldown_until.get(provider, 0.0)
            if cd > now:
                wait_cd = min(cd - now, 10.0)
                if cd - now > 10.0:
                    raise RuntimeError(f"{provider} in rate-limit cooldown ({cd - now:.1f}s remaining)")
                await asyncio.sleep(wait_cd)
            min_gap = self._min_interval_sec.get(provider, 1.0)
            elapsed = time.monotonic() - self._last_call_ts.get(provider, 0.0)
            if elapsed < min_gap:
                await asyncio.sleep(min_gap - elapsed)
            self._last_call_ts[provider] = time.monotonic()

    async def _call_with_backoff(self, target: EndpointTarget, request_kwargs: dict[str, Any]) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(self.settings.api_max_retries):
            await self._pace_provider(target.provider)
            try:
                return await target.client.chat.completions.create(
                    model=target.model,
                    **request_kwargs,
                )
            except RateLimitError as exc:
                last_exc = exc
                self._cooldown_until[target.provider] = time.monotonic() + 8.0
                break  # Fail over immediately to next provider instead of hammering 429
            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
            except APIStatusError as exc:
                if exc.status_code == 429:
                    last_exc = exc
                    self._cooldown_until[target.provider] = time.monotonic() + 8.0
                    break
                if exc.status_code in {408, 409, 500, 502, 503, 504}:
                    last_exc = exc
                else:
                    raise

            if attempt < min(self.settings.api_max_retries, 2) - 1:
                await asyncio.sleep(0.6 + random.uniform(0.1, 0.4))
            else:
                break

        raise RuntimeError(f"{target.provider}/{target.model} failed: {last_exc}")

    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        role: RouterRole = "orchestrator",
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> tuple[Any, str]:
        """Execute a chat/tool-calling turn with automatic free-tier failover."""
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        errors: list[str] = []
        for target in self._targets_for_role(role):
            try:
                resp = await self._call_with_backoff(target, kwargs)
                return resp, f"{target.provider}/{target.model}"
            except Exception as exc:
                errors.append(f"{target.provider}/{target.model}: {exc}")

        raise RuntimeError(f"All targets for role='{role}' failed:\n" + "\n".join(errors))

    async def stream_chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        role: RouterRole = "orchestrator",
        temperature: float = 0.3,
        max_tokens: int = 4096,
        on_token: Optional[Any] = None,
        on_reasoning: Optional[Any] = None,
    ) -> tuple[dict[str, Any], str]:
        """Stream an orchestrator turn token-by-token, returning normalized message dict + model_used."""
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        errors: list[str] = []
        for target in self._targets_for_role(role):
            try:
                stream = await self._call_with_backoff(target, kwargs)
                content_parts: list[str] = []
                tc_map: dict[int, dict[str, Any]] = {}

                async for chunk in stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = choices[0].delta

                    reasoning = getattr(delta, "reasoning_content", None)
                    if reasoning and on_reasoning:
                        on_reasoning(reasoning)

                    txt = getattr(delta, "content", None)
                    if txt:
                        content_parts.append(txt)
                        if on_token:
                            on_token(txt)

                    delta_tcs = getattr(delta, "tool_calls", None) or []
                    for tc_delta in delta_tcs:
                        idx = getattr(tc_delta, "index", 0) or 0
                        entry = tc_map.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if getattr(tc_delta, "id", None):
                            entry["id"] = tc_delta.id
                        fn = getattr(tc_delta, "function", None)
                        if fn:
                            if getattr(fn, "name", None):
                                entry["function"]["name"] += fn.name
                            if getattr(fn, "arguments", None):
                                entry["function"]["arguments"] += fn.arguments
                        # Preserve Gemini 3.x extra_content / thought_signature if present on delta
                        dumped = tc_delta.model_dump(exclude_none=True) if hasattr(tc_delta, "model_dump") else {}
                        if "extra_content" in dumped:
                            entry["extra_content"] = dumped["extra_content"]

                tool_calls_list = [tc_map[k] for k in sorted(tc_map.keys())]
                full_content = "".join(content_parts)
                msg_dict: dict[str, Any] = {
                    "role": "assistant",
                    "content": full_content if not tool_calls_list else (full_content or None),
                }
                if tool_calls_list:
                    msg_dict["tool_calls"] = tool_calls_list
                return msg_dict, f"{target.provider}/{target.model}"
            except Exception as exc:
                errors.append(f"{target.provider}/{target.model}: {exc}")

        raise RuntimeError(f"All streaming targets for role='{role}' failed:\n" + "\n".join(errors))

    async def generate_json(
        self,
        prompt: str,
        role: RouterRole = "fast_json",
        temperature: float = 0.15,
        max_tokens: int = 2048,
    ) -> tuple[dict[str, Any], str]:
        """Generate a strict JSON object using `qwen/qwen3.8-27b` -> `openai/gpt-oss-120b` -> `gemini-3.8-flash`."""
        kwargs: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        errors: list[str] = []
        for target in self._targets_for_role(role):
            try:
                resp = await self._call_with_backoff(target, kwargs)
                text = resp.choices[0].message.content or "{}"
                return extract_json_payload(text), f"{target.provider}/{target.model}"
            except Exception as exc:
                errors.append(f"{target.provider}/{target.model}: {exc}")
        raise RuntimeError(f"All JSON targets for role='{role}' failed:\n" + "\n".join(errors))

    async def analyze_images(
        self,
        prompt: str,
        image_base64_list: list[str],
        mime_type: str = "image/jpeg",
        role: RouterRole = "vision_qa",
        response_json: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 8192,
    ) -> tuple[str, str]:
        """Send base64-encoded images to `vision_qa` (Nemotron-VL -> Gemini 3.8 Flash) or `pdf_parser`."""
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for b64 in image_base64_list:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                }
            )

        kwargs: dict[str, Any] = {
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_json:
            kwargs["response_format"] = {"type": "json_object"}

        errors: list[str] = []
        for target in self._targets_for_role(role):
            try:
                resp = await self._call_with_backoff(target, kwargs)
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise RuntimeError(f"Empty content returned by {target.provider}/{target.model}")
                return text, f"{target.provider}/{target.model}"
            except Exception as exc:
                if response_json and "response_format" in str(exc).lower():
                    try:
                        no_fmt = dict(kwargs)
                        no_fmt.pop("response_format", None)
                        resp = await self._call_with_backoff(target, no_fmt)
                        text = (resp.choices[0].message.content or "").strip()
                        if not text:
                            raise RuntimeError(f"Empty content returned by {target.provider}/{target.model}")
                        return text, f"{target.provider}/{target.model}"
                    except Exception as inner_exc:
                        errors.append(f"{target.provider}/{target.model}: {inner_exc}")
                else:
                    errors.append(f"{target.provider}/{target.model}: {exc}")

        raise RuntimeError(f"All vision targets for role='{role}' failed:\n" + "\n".join(errors))


ModelRouter = ClipperModelRouter


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from model output, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])

    raise ValueError(f"Could not parse JSON object from model output: {raw_text[:300]}")
