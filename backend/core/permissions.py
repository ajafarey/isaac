"""Backend-enforced Permissioned Agency engine (Levels L0-L5) & Project Isolation guards with full audit logging."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from backend.core.models import AgencyLevel, PermissionGrantCreate, utc_now_iso
from backend.storage.database import db


AGENCY_DESCRIPTIONS = {
    AgencyLevel.L0: "Execute explicitly requested analyses",
    AgencyLevel.L1: "Provide assistance and suggestions during user interaction",
    AgencyLevel.L2: "Independently investigate approved datasets (autonomous discovery)",
    AgencyLevel.L3: "Continuously monitor data and detect changes",
    AgencyLevel.L4: "Independently initiate intervention recommendations",
    AgencyLevel.L5: "Execute authorized external actions",
}

PRIVILEGED_ROLES = {"admin", "director", "owner", "vp", "executive", "local_admin", "privileged"}
DISALLOWED_AUTHORIZERS = {"", "anonymous", "guest", "unauthenticated", "auto", "system_auto", "none", "null"}


def assert_project_access(
    resource_project_id: str | None,
    active_project_id: str | None,
    resource_label: str = "resource",
) -> None:
    """Enforce strict project isolation when a caller operates within a scoped project."""
    if not active_project_id:
        return
    if resource_project_id is None:
        return
    if str(resource_project_id) != str(active_project_id):
        raise HTTPException(
            status_code=403,
            detail=f"Project isolation violation: {resource_label} belongs to project '{resource_project_id}', not active project '{active_project_id}'.",
        )


def verify_analysis_project(analysis_id: str, active_project_id: str | None) -> str:
    with db.connect() as conn:
        row = conn.execute("SELECT project_id FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    assert_project_access(row["project_id"], active_project_id, f"analysis '{analysis_id}'")
    return row["project_id"]


def verify_conversation_project(conversation_id: str, active_project_id: str | None) -> str:
    with db.connect() as conn:
        row = conn.execute("SELECT project_id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found.")
    assert_project_access(row["project_id"], active_project_id, f"conversation '{conversation_id}'")
    return row["project_id"]


def verify_blueprint_project(blueprint_id: str, active_project_id: str | None) -> str | None:
    with db.connect() as conn:
        row = conn.execute("SELECT project_id, is_system FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Blueprint '{blueprint_id}' not found.")
    if not row["is_system"]:
        assert_project_access(row["project_id"], active_project_id, f"blueprint '{blueprint_id}'")
    return row["project_id"]


class PermissionService:
    def list_grants(
        self,
        project_id: str | None = None,
        organization_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with db.connect() as conn:
            if project_id:
                rows = conn.execute(
                    """
                    SELECT * FROM permission_grants
                    WHERE project_id = ? OR project_id IS NULL
                    ORDER BY agency_level ASC, created_at DESC
                    """,
                    (project_id,),
                ).fetchall()
            elif organization_id:
                rows = conn.execute(
                    "SELECT * FROM permission_grants WHERE organization_id = ? ORDER BY agency_level ASC",
                    (organization_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM permission_grants ORDER BY agency_level ASC, created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def upsert_grant(
        self,
        payload: PermissionGrantCreate,
        authenticated: bool = True,
        actor_role: str = "local_admin",
        active_project_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        if active_project_id and payload.project_id:
            assert_project_access(payload.project_id, active_project_id, "permission grant")

        # Elevated levels (L2-L5) require authenticated authorization from a privileged role + explicit authorizing party and scope
        if payload.enabled and payload.agency_level in (
            AgencyLevel.L2,
            AgencyLevel.L3,
            AgencyLevel.L4,
            AgencyLevel.L5,
        ):
            if not authenticated:
                raise HTTPException(
                    status_code=401,
                    detail=f"Enabling elevated agency {payload.agency_level.value} requires an authenticated session.",
                )
            if (actor_role or "").strip().lower() not in PRIVILEGED_ROLES:
                raise HTTPException(
                    status_code=403,
                    detail=f"Role '{actor_role}' is not authorized to grant elevated agency {payload.agency_level.value}. Requires a privileged role ({', '.join(sorted(PRIVILEGED_ROLES))}).",
                )
            auth_party = (payload.authorizing_party or "").strip()
            if auth_party.lower() in DISALLOWED_AUTHORIZERS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Enabling {payload.agency_level.value} requires a named, authenticated authorizing_party.",
                )
            if not payload.scope_description.strip():
                raise HTTPException(
                    status_code=400,
                    detail=f"Enabling {payload.agency_level.value} requires an explicit scope_description.",
                )

        grant_id = db.new_id("perm")
        approval_date = payload.approval_date or (now if payload.enabled else None)
        with db.connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM permission_grants
                WHERE organization_id = ? AND client_id = ?
                  AND COALESCE(project_id, '') = COALESCE(?, '')
                  AND COALESCE(dataset_id, '') = COALESCE(?, '')
                  AND user_id = ? AND capability = ? AND agency_level = ?
                  AND revoked_at IS NULL
                """,
                (
                    payload.organization_id,
                    payload.client_id,
                    payload.project_id,
                    payload.dataset_id,
                    payload.user_id,
                    payload.capability,
                    payload.agency_level.value,
                ),
            ).fetchone()

            if existing:
                grant_id = existing["id"]
                conn.execute(
                    """
                    UPDATE permission_grants
                    SET enabled = ?, authorizing_party = ?, scope_description = ?,
                        approval_date = ?, expiration_date = ?, execution_frequency = ?,
                        revoked_at = NULL, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        1 if payload.enabled else 0,
                        payload.authorizing_party,
                        payload.scope_description or AGENCY_DESCRIPTIONS[payload.agency_level],
                        approval_date,
                        payload.expiration_date,
                        payload.execution_frequency,
                        now,
                        grant_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO permission_grants (
                        id, organization_id, client_id, project_id, dataset_id, user_id,
                        capability, agency_level, enabled, authorizing_party, scope_description,
                        approval_date, expiration_date, execution_frequency, revoked_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        grant_id,
                        payload.organization_id,
                        payload.client_id,
                        payload.project_id,
                        payload.dataset_id,
                        payload.user_id,
                        payload.capability,
                        payload.agency_level.value,
                        1 if payload.enabled else 0,
                        payload.authorizing_party,
                        payload.scope_description or AGENCY_DESCRIPTIONS[payload.agency_level],
                        approval_date,
                        payload.expiration_date,
                        payload.execution_frequency,
                        now,
                        now,
                    ),
                )

            conn.execute(
                """
                INSERT INTO permission_audit_log (id, grant_id, action, actor, agency_level, capability, allowed, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    db.new_id("paud"),
                    grant_id,
                    "grant_enabled" if payload.enabled else "grant_disabled",
                    payload.authorizing_party or payload.user_id,
                    payload.agency_level.value,
                    payload.capability,
                    1 if payload.enabled else 0,
                    json.dumps({**payload.model_dump(), "actor_role": actor_role}),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM permission_grants WHERE id = ?", (grant_id,)).fetchone()
            return dict(row)

    def revoke_grant(
        self,
        grant_id: str,
        actor: str = "local_user",
        active_project_id: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with db.connect() as conn:
            row = conn.execute("SELECT * FROM permission_grants WHERE id = ?", (grant_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Permission grant not found.")
            if active_project_id and row["project_id"]:
                assert_project_access(row["project_id"], active_project_id, f"permission grant '{grant_id}'")
            conn.execute(
                "UPDATE permission_grants SET enabled = 0, revoked_at = ?, updated_at = ? WHERE id = ?",
                (now, now, grant_id),
            )
            conn.execute(
                """
                INSERT INTO permission_audit_log (id, grant_id, action, actor, agency_level, capability, allowed, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    db.new_id("paud"),
                    grant_id,
                    "grant_revoked",
                    actor,
                    row["agency_level"],
                    row["capability"],
                    0,
                    json.dumps({"revoked_at": now}),
                    now,
                ),
            )
            updated = conn.execute("SELECT * FROM permission_grants WHERE id = ?", (grant_id,)).fetchone()
            return dict(updated)

    def check_permission(
        self,
        agency_level: AgencyLevel,
        capability: str = "*",
        project_id: str | None = None,
        dataset_id: str | None = None,
        user_id: str = "local_user",
        enforce: bool = True,
    ) -> bool:
        """Strictly verify whether the requested agency level is currently authorized and unexpired."""
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        allowed = False
        matched_grant_id = None

        with db.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM permission_grants
                WHERE agency_level = ?
                  AND enabled = 1
                  AND revoked_at IS NULL
                  AND (user_id = ? OR user_id = '*')
                  AND (capability = ? OR capability = '*')
                  AND (project_id IS NULL OR project_id = ?)
                  AND (dataset_id IS NULL OR dataset_id = ?)
                ORDER BY
                  CASE WHEN dataset_id IS NOT NULL THEN 3 WHEN project_id IS NOT NULL THEN 2 ELSE 1 END DESC
                """,
                (agency_level.value, user_id, capability, project_id, dataset_id),
            ).fetchall()

            for r in rows:
                exp = r["expiration_date"]
                if exp:
                    try:
                        exp_dt = datetime.fromisoformat(exp.replace("Z", "+00:00"))
                        if exp_dt.tzinfo is None:
                            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                        if exp_dt < now_dt:
                            continue
                    except ValueError:
                        pass
                allowed = True
                matched_grant_id = r["id"]
                break

            conn.execute(
                """
                INSERT INTO permission_audit_log (id, grant_id, action, actor, agency_level, capability, allowed, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    db.new_id("paud"),
                    matched_grant_id,
                    "permission_check",
                    user_id,
                    agency_level.value,
                    capability,
                    1 if allowed else 0,
                    json.dumps({"project_id": project_id, "dataset_id": dataset_id}),
                    now_iso,
                ),
            )

        if enforce and not allowed:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Action requires agency level {agency_level.value} ({AGENCY_DESCRIPTIONS[agency_level]}), "
                    "which is disabled or expired for this scope. Authorize it explicitly in Settings -> Permissions."
                ),
            )
        return allowed

    def get_audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM permission_audit_log ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]


permissions = PermissionService()
