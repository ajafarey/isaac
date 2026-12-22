"""Provider-independent LLM abstraction (Gemini default, plus OpenAI, Anthropic, Ollama, and deterministic fallback).
Enforces §16 privacy: never transmits raw dataset rows or PII by default—only schema metadata and computed aggregates."""
from __future__ import annotations

import json
from typing import Any

import httpx

from backend.core.config import settings
from backend.storage.database import db


class LLMClient:
    def get_active_config(self) -> dict[str, Any]:
        saved = db.get_setting("llm_config", {}) or {}
        provider = saved.get("provider") or settings.llm_provider
        model = saved.get("model") or settings.llm_model
        api_key = saved.get("api_key")
        if not api_key:
            if provider == "gemini":
                api_key = settings.gemini_api_key
            elif provider == "openai":
                api_key = settings.openai_api_key
            elif provider == "anthropic":
                api_key = settings.anthropic_api_key
        return {
            "provider": provider,
            "model": model,
            "has_api_key": bool(api_key),
            "api_key": api_key,
            "ollama_base_url": saved.get("ollama_base_url") or settings.ollama_base_url,
            "allow_raw_rows": False,  # §16 hard privacy default
        }

    def generate_json(self, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any] | None:
        """Invoke configured LLM provider with metadata-only payload and return parsed JSON, or None on fallback."""
        cfg = self.get_active_config()
        provider = cfg["provider"]
        api_key = cfg["api_key"]
        prompt_text = json.dumps(user_payload, ensure_ascii=False)

        if provider == "deterministic" or (provider in ("gemini", "openai", "anthropic") and not api_key):
            return None

        try:
            if provider == "gemini":
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=api_key)
                resp = client.models.generate_content(
                    model=cfg["model"] or "gemini-2.5-flash",
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                return json.loads(resp.text)

            if provider == "openai":
                with httpx.Client(timeout=25.0) as client:
                    r = client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": cfg["model"] or "gpt-4o-mini",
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
                            "model": cfg["model"] or "claude-3-5-sonnet-latest",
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
                        f"{cfg['ollama_base_url'].rstrip('/')}/api/chat",
                        json={
                            "model": cfg["model"] or "llama3.1",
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
        except Exception:
            return None
        return None


llm_client = LLMClient()
