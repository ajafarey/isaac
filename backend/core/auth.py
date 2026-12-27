"""Priority 5 — Enterprise Identity Passthrough (Google Cloud IAP / WPP SSO) & RBAC."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request


ROLE_HIERARCHY: dict[str, int] = {
    "viewer": 10,
    "analyst": 20,
    "director": 30,
    "admin": 40,
    "local_admin": 40,
}


@dataclass(frozen=True)
class UserIdentity:
    user_id: str
    email: str
    role: str
    auth_source: str  # "google_iap" | "sso_proxy" | "header_override" | "passcode_session" | "local_dev"
    authenticated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "email": self.email,
            "role": self.role,
            "auth_source": self.auth_source,
            "authenticated": self.authenticated,
            "permissions": {
                "can_read": self.has_role("viewer"),
                "can_analyze_and_edit": self.has_role("analyst"),
                "can_manage_agency_and_schedules": self.has_role("director"),
                "can_administer_settings": self.has_role("admin"),
            },
        }

    def has_role(self, min_role: str) -> bool:
        return ROLE_HIERARCHY.get(self.role.lower(), 0) >= ROLE_HIERARCHY.get(min_role.lower(), 999)


def _csv_env_set(var_name: str) -> set[str]:
    raw = os.getenv(var_name, "")
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def _strip_iap_prefix(val: str) -> str:
    s = (val or "").strip()
    if ":" in s and s.lower().startswith("accounts.google.com:"):
        return s.split(":", 1)[1].strip()
    return s


def resolve_user_identity(request: Request | None, passcode_authenticated: bool = True) -> UserIdentity:
    """Resolve user identity from Google Cloud IAP, WPP SSO proxy headers, or local dev mode."""
    require_sso = os.getenv("ISAAC_REQUIRE_SSO", "false").strip().lower() in ("1", "true", "yes")
    admins = _csv_env_set("ISAAC_ADMIN_EMAILS")
    directors = _csv_env_set("ISAAC_DIRECTOR_EMAILS")
    viewers = _csv_env_set("ISAAC_VIEWER_EMAILS")
    default_sso_role = os.getenv("ISAAC_DEFAULT_SSO_ROLE", "analyst").strip().lower()
    if default_sso_role not in ROLE_HIERARCHY:
        default_sso_role = "analyst"

    hdrs = request.headers if request is not None else {}

    # 1. Google Cloud Identity-Aware Proxy (IAP) headers (native WPP GCP Cloud Run deployment)
    iap_email = _strip_iap_prefix(hdrs.get("x-goog-authenticated-user-email", ""))
    iap_id = _strip_iap_prefix(hdrs.get("x-goog-authenticated-user-id", ""))
    # 2. Corporate SSO reverse-proxy headers (WPP OIDC / Okta / Azure AD oauth2-proxy)
    sso_email = (
        hdrs.get("x-auth-request-email")
        or hdrs.get("x-forwarded-user")
        or hdrs.get("x-remote-user")
        or ""
    ).strip()
    # 3. Explicit client/test identity headers
    explicit_email = (hdrs.get("x-isaac-user-email") or "").strip()
    explicit_role = (hdrs.get("x-isaac-user-role") or "").strip().lower()

    if iap_email:
        email = iap_email.lower()
        uid = iap_id or email
        source = "google_iap"
        authed = True
    elif sso_email:
        email = sso_email.lower()
        uid = email
        source = "sso_proxy"
        authed = True
    elif explicit_email or explicit_role:
        email = (explicit_email or "local_user@isaac.local").lower()
        uid = email
        source = "header_override"
        authed = passcode_authenticated
    else:
        if require_sso:
            return UserIdentity(
                user_id="anonymous",
                email="",
                role="viewer",
                auth_source="unauthenticated",
                authenticated=False,
            )
        return UserIdentity(
            user_id="local_user",
            email="local_user@isaac.local",
            role="admin",
            auth_source="passcode_session" if passcode_authenticated else "local_dev",
            authenticated=passcode_authenticated,
        )

    # Determine effective RBAC role (allowlists take strict precedence over request role headers)
    if email in admins:
        role = "admin"
    elif email in directors:
        role = "director"
    elif email in viewers:
        role = "viewer"
    elif explicit_role in ROLE_HIERARCHY and source == "header_override":
        role = explicit_role
    else:
        role = default_sso_role

    return UserIdentity(
        user_id=uid,
        email=email,
        role=role,
        auth_source=source,
        authenticated=authed,
    )


def require_role(identity: UserIdentity, min_role: str, action_label: str = "this operation") -> None:
    if not identity.authenticated:
        raise HTTPException(status_code=401, detail=f"Authentication required for {action_label}.")
    if not identity.has_role(min_role):
        raise HTTPException(
            status_code=403,
            detail=(
                f"RBAC permission denied: role '{identity.role}' ({identity.email}) cannot perform {action_label}. "
                f"Minimum required role: '{min_role}'."
            ),
        )
