"""Backend-enforced Permissioned Agency engine (Levels L0-L5) with full audit logging."""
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

    def upsert_grant(self, payload: PermissionGrantCreate) -> dict[str, Any]:
        now = utc_now_iso()
        # Elevated levels (L2-L5) require authorizing party and scope when enabling
        if payload.enabled and payload.agency_level in (
            AgencyLevel.L2,
            AgencyLevel.L3,
            AgencyLevel.L4,
            AgencyLevel.L5,
        ):
            if not payload.authorizing_party.strip():
                raise HTTPException(
                    status_code=400,
                    detail=f"Enabling {payload.agency_level.value} requires an explicit authorizing_party.",
                )
            if not payload.scope_description.strip():
                raise HTTPException(
                    status_code=400,
                    detail=f"Enabling {payload.agency_level.value} requires a scope_description.",
                )

        grant_id = db.new_id("perm")
        approval_date = payload.approval_date or (now if payload.enabled else None)
        with db.connect() as conn:
            # Update matching scope if present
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
                    json.dumps(payload.model_dump()),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM permission_grants WHERE id = ?", (grant_id,)).fetchone()
            return dict(row)

    def revoke_grant(self, grant_id: str, actor: str = "local_user") -> dict[str, Any]:
        now = utc_now_iso()
        with db.connect() as conn:
            row = conn.execute("SELECT * FROM permission_grants WHERE id = ?", (grant_id,)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Permission grant not found.")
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
