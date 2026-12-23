"""Centralized Outbound LLM Payload Filter & Privacy Sanitizer (P0 #12).
Prevents unauthorized transmission of PII, confidential identifiers, API keys, and raw rows
to any external LLM provider, and returns an inspectable transmission manifest."""
from __future__ import annotations

import re
from typing import Any


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
SECRET_RE = re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9\-_]{20,}|ghp_[A-Za-z0-9]{20,})\b")

BLOCKED_KEYS = {
    "rows",
    "raw_rows",
    "rows_raw",
    "api_key",
    "gemini_api_key",
    "openai_api_key",
    "anthropic_api_key",
    "access_password",
    "password",
    "secret",
    "token",
    "customer_id",
    "email",
    "phone",
    "ssn",
    "ip_address",
}


def sanitize_text(text: str, redactions: list[str]) -> str:
    out = text
    for label, pattern in [
        ("[REDACTED_EMAIL]", EMAIL_RE),
        ("[REDACTED_PHONE]", PHONE_RE),
        ("[REDACTED_SSN]", SSN_RE),
        ("[REDACTED_SECRET]", SECRET_RE),
        ("[REDACTED_IP]", IP_RE),
        ("[REDACTED_CARD]", CC_RE),
    ]:
        if pattern.search(out):
            out = pattern.sub(label, out)
            redactions.append(label)
    return out


def sanitize_outbound_payload(
    payload: dict[str, Any],
    provider: str = "external_llm",
    max_list_items: int = 35,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recursively sanitize any outbound LLM payload and produce a transparent transmission manifest."""
    redactions: list[str] = []
    dropped_keys: list[str] = []
    truncated_lists: list[str] = []

    def _clean(obj: Any, path: str = "") -> Any:
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                k_low = str(k).lower()
                if k_low in BLOCKED_KEYS or any(b in k_low for b in ("password", "api_key", "secret", "raw_row")):
                    dropped_keys.append(f"{path}.{k}" if path else str(k))
                    continue
                cleaned[k] = _clean(v, f"{path}.{k}" if path else str(k))
            return cleaned
        if isinstance(obj, list):
            # Guard against accidental raw table dumps (> max_list_items dicts)
            if len(obj) > max_list_items:
                truncated_lists.append(f"{path} ({len(obj)} -> {max_list_items})")
                obj = obj[:max_list_items]
            return [_clean(item, f"{path}[]") for item in obj]
        if isinstance(obj, str):
            return sanitize_text(obj, redactions)
        return obj

    sanitized = _clean(payload)
    manifest = {
        "provider": provider,
        "raw_rows_transmitted": False,
        "top_level_fields_sent": sorted(list(sanitized.keys())) if isinstance(sanitized, dict) else [],
        "redactions_applied": sorted(list(set(redactions))),
        "blocked_fields_dropped": dropped_keys,
        "truncated_collections": truncated_lists,
        "redaction_count": len(redactions) + len(dropped_keys),
    }
    return sanitized, manifest
