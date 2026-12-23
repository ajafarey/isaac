"""Provider-independent LLM abstraction (Gemini default, plus OpenAI, Anthropic, Ollama, and deterministic fallback).
Enforces P0 #12 privacy: every outbound payload passes through the centralized PII/secret/raw-row sanitizer
before transmission, API credentials come strictly from backend environment variables, and a transmission
manifest is returned with every call."""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

from backend.core.config import settings
from backend.core.privacy import sanitize_outbound_payload
from backend.storage.database import db


GEMINI_RECOMMENDED_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-helium",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
]

GEMINI_FALLBACK_CHAIN = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]


class LLMClient:
    def get_active_config(self) -> dict[str, Any]:
        saved = db.get_setting("llm_config", {}) or {}
        provider = saved.get("provider") or os.getenv("ISAAC_LLM_PROVIDER") or settings.llm_provider
        model = saved.get("model") or os.getenv("ISAAC_LLM_MODEL") or settings.llm_model
        # Auto-upgrade legacy 2.5 default to Gemini 3.8 Flash
        if provider == "gemini" and model in ("gemini-2.5-flash", "gemini-2.0-flash", ""):
            model = settings.llm_model

        # P0 #12: Read API credentials exclusively from backend environment variables / secrets manager
        api_key: str | None = None
        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or settings.gemini_api_key
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY") or settings.openai_api_key
        elif provider == "anthropic":
            api_key = os.getenv("ANTHROPIC_API_KEY") or settings.anthropic_api_key

        return {
            "provider": provider,
            "model": model,
            "has_api_key": bool(api_key and str(api_key).strip()),
            "api_key": api_key,
            "credential_source": "backend_env" if (api_key and str(api_key).strip()) else "not_configured",
            "ollama_base_url": saved.get("ollama_base_url") or settings.ollama_base_url,
            "allow_raw_rows": False,  # Hard §16 / P0 #12 privacy default
        }

    def generate_json_with_manifest(
        self,
        system_prompt: str,
        user_payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
        """Sanitize outbound payload, invoke configured LLM provider, and return (parsed_json, manifest, reasoning_mode)."""
        cfg = self.get_active_config()
        provider = cfg["provider"]
        api_key = cfg["api_key"]

        # P0 #12: Centralized outbound privacy filter runs BEFORE any external transmission
        sanitized_payload, manifest = sanitize_outbound_payload(user_payload)
        manifest["provider"] = provider
        manifest["model"] = cfg["model"]
        manifest["transmitted_externally"] = False

        if provider == "deterministic" or (provider in ("gemini", "openai", "anthropic") and not api_key):
            manifest["reason"] = "No external API key configured in backend environment; using deterministic fallback."
            return None, manifest, "deterministic_fallback"

        prompt_text = json.dumps(sanitized_payload, ensure_ascii=False)
        manifest["transmitted_externally"] = True

        try:
            parsed = self._dispatch_provider(provider, cfg["model"], api_key, cfg["ollama_base_url"], system_prompt, prompt_text)
            if parsed is not None:
                mode = "gemini_assisted" if provider == "gemini" else f"{provider}_assisted"
                return parsed, manifest, mode
        except Exception as exc:
            manifest["error"] = f"{type(exc).__name__}"
            manifest["transmitted_externally"] = False
            return None, manifest, "deterministic_fallback"

        return None, manifest, "deterministic_fallback"

    def _dispatch_provider(
        self,
        provider: str,
        model: str,
        api_key: str | None,
        ollama_base_url: str,
        system_prompt: str,
        prompt_text: str,
    ) -> dict[str, Any] | None:
        if provider == "gemini":
            from google import genai
            from google.genai import types

            use_vertex = os.getenv("ISAAC_GEMINI_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
            client = genai.Client(vertexai=True, api_key=api_key) if use_vertex else genai.Client(api_key=api_key)
            candidates = list(dict.fromkeys([model or settings.llm_model] + GEMINI_FALLBACK_CHAIN))
            last_exc: Exception | None = None
            for cand_model in candidates:
                try:
                    resp = client.models.generate_content(
                        model=cand_model,
                        contents=prompt_text,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                            temperature=0.1,
                        ),
                    )
                    return json.loads(resp.text)
                except Exception as exc:
                    last_exc = exc
                    # Don't spam retries on billing/auth errors (401/402/403)
                    err_str = str(exc)
                    if any(code in err_str for code in ("401", "402", "403", "RESOURCE_EXHAUSTED", "PERMISSION_DENIED")):
                        raise
            if last_exc:
                raise last_exc

        if provider == "openai":
            with httpx.Client(timeout=25.0) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model or "gpt-4o-mini",
                        "response_format": {"type": "json_object"},
                        "temperature": 0.1,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt_text},
                        ],
                    },
                )
                r.raise_for_status()
                return json.loads(r.json()["choices"][0]["message"]["content"])

        if provider == "anthropic":
            with httpx.Client(timeout=25.0) as client:
                r = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model or "claude-3-5-sonnet-latest",
                        "max_tokens": 1200,
                        "temperature": 0.1,
                        "system": system_prompt + " Return strictly valid JSON.",
                        "messages": [{"role": "user", "content": prompt_text}],
                    },
                )
                r.raise_for_status()
                txt = r.json()["content"][0]["text"]
                return json.loads(txt)

        if provider == "ollama":
            with httpx.Client(timeout=30.0) as client:
                r = client.post(
                    f"{ollama_base_url.rstrip('/')}/api/chat",
                    json={
                        "model": model or "llama3.1",
                        "format": "json",
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt_text},
                        ],
                    },
                )
                r.raise_for_status()
                return json.loads(r.json()["message"]["content"])

        return None

    def list_available_models(self) -> list[str]:
        """Return live Gemini 3.5+ / 4.x models from the API when reachable, or curated presets offline."""
        cfg = self.get_active_config()
        if cfg["provider"] == "gemini" and cfg["has_api_key"]:
            try:
                from google import genai

                use_vertex = os.getenv("ISAAC_GEMINI_VERTEXAI", "").strip().lower() in ("1", "true", "yes")
                client = genai.Client(vertexai=True, api_key=cfg["api_key"]) if use_vertex else genai.Client(api_key=cfg["api_key"])
                discovered = []
                for m in client.models.list():
                    nm = getattr(m, "name", "").replace("models/", "")
                    if any(nm.startswith(p) for p in ("gemini-3.5", "gemini-3.6", "gemini-3.7", "gemini-3.8", "gemini-3.9", "gemini-4")):
                        if "image" not in nm and "embedding" not in nm:
                            discovered.append(nm)
                if discovered:
                    return list(dict.fromkeys([cfg["model"]] + sorted(discovered, reverse=True)))
            except Exception:
                pass
        return list(GEMINI_RECOMMENDED_MODELS)

    def generate_json(self, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any] | None:
        """Backward-compatible wrapper returning only the parsed JSON (still strictly privacy-filtered)."""
        parsed, _, _ = self.generate_json_with_manifest(system_prompt, user_payload)
        return parsed


llm_client = LLMClient()
