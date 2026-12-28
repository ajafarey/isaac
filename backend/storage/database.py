"""SQLite (WAL mode) metadata store with clean interfaces for future PostgreSQL migration."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from backend.core.config import settings
from backend.core.models import utc_now_iso


def translate_sqlite_to_postgres_sql(sql: str) -> str:
    """Translate SQLite '?' positional bind parameters to PostgreSQL '%s' safely outside string literals."""
    out: list[str] = []
    in_single = False
    for ch in sql:
        if ch == "'":
            in_single = not in_single
            out.append(ch)
        elif ch == "?" and not in_single:
            out.append("%s")
        else:
            out.append(ch)
    return "".join(out)


class _PostgresConnectionProxy:
    """Thin DB-API wrapper giving psycopg/psycopg2 connections identical .execute(sql, params) ergonomics to sqlite3.Connection."""

    def __init__(self, raw_conn: Any) -> None:
        self._conn = raw_conn

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        pg_sql = translate_sqlite_to_postgres_sql(sql)
        cur = self._conn.cursor()
        cur.execute(pg_sql, params or None)
        return cur

    def executescript(self, script: str) -> None:
        for stmt in [s.strip() for s in script.split(";") if s.strip()]:
            if stmt.upper().startswith("PRAGMA "):
                continue
            cur = self._conn.cursor()
            cur.execute(stmt)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


SCHEMA_SQL = """
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    organization_id TEXT NOT NULL DEFAULT 'default_org',
    client_id TEXT NOT NULL DEFAULT 'default_client',
    business_context_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    file_format TEXT NOT NULL,
    parquet_path TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    date_column TEXT,
    date_min TEXT,
    date_max TEXT,
    profile_json TEXT NOT NULL DEFAULT '{}',
    lineage_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS column_mappings (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    source_column TEXT NOT NULL,
    standard_field TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    confirmed INTEGER NOT NULL DEFAULT 0,
    unit TEXT DEFAULT '',
    notes TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(dataset_id, source_column),
    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS semantic_overrides (
    id TEXT PRIMARY KEY,
    organization_id TEXT NOT NULL DEFAULT 'default_org',
    source_name_normalized TEXT NOT NULL,
    standard_field TEXT NOT NULL,
    unit TEXT DEFAULT '',
    confirmed_by TEXT DEFAULT 'user',
    updated_at TEXT NOT NULL,
    UNIQUE(organization_id, source_name_normalized)
);

CREATE TABLE IF NOT EXISTS custom_kpis (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    metric_id TEXT NOT NULL,
    name TEXT NOT NULL,
    formula TEXT NOT NULL,
    unit TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    aggregation_rule TEXT NOT NULL DEFAULT 'recalculate_ratio',
    created_at TEXT NOT NULL,
    UNIQUE(project_id, metric_id)
);

CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    title TEXT NOT NULL,
    question TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    method_id TEXT NOT NULL,
    classification TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    saved INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL,
    provenance_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    title TEXT NOT NULL,
    session_context_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS blueprint_runs (
    id TEXT PRIMARY KEY,
    blueprint_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    analysis_id TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    metrics_summary_json TEXT NOT NULL DEFAULT '{}',
    summary_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    analysis_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS blueprints (
    id TEXT PRIMARY KEY,
    project_id TEXT,
    name TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    category TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    is_system INTEGER NOT NULL DEFAULT 0,
    spec_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scenarios (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    dataset_id TEXT,
    name TEXT NOT NULL,
    foundation TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    title TEXT NOT NULL,
    audience TEXT NOT NULL DEFAULT 'Executive',
    analysis_ids_json TEXT NOT NULL DEFAULT '[]',
    commentary_json TEXT NOT NULL DEFAULT '{}',
    branding_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS permission_grants (
    id TEXT PRIMARY KEY,
    organization_id TEXT NOT NULL DEFAULT 'default_org',
    client_id TEXT NOT NULL DEFAULT 'default_client',
    project_id TEXT,
    dataset_id TEXT,
    user_id TEXT NOT NULL DEFAULT 'local_user',
    capability TEXT NOT NULL DEFAULT '*',
    agency_level TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 0,
    authorizing_party TEXT NOT NULL DEFAULT '',
    scope_description TEXT NOT NULL DEFAULT '',
    approval_date TEXT,
    expiration_date TEXT,
    execution_frequency TEXT NOT NULL DEFAULT 'on_demand',
    revoked_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS permission_audit_log (
    id TEXT PRIMARY KEY,
    grant_id TEXT,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    agency_level TEXT NOT NULL,
    capability TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS join_recipes (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    spec_json TEXT NOT NULL,
    last_materialized_dataset_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS data_connections (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    connector_id TEXT NOT NULL,
    name TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'sandbox_demo',
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'configured',
    last_sync_at TEXT,
    last_dataset_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS connector_sync_runs (
    id TEXT PRIMARY KEY,
    connection_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    connector_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    rows_ingested INTEGER NOT NULL DEFAULT 0,
    dataset_id TEXT,
    metrics_synced_json TEXT NOT NULL DEFAULT '[]',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    FOREIGN KEY (connection_id) REFERENCES data_connections(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    name TEXT NOT NULL,
    job_type TEXT NOT NULL,
    agency_level TEXT NOT NULL,
    schedule_cron TEXT NOT NULL DEFAULT '0 8 * * 1',
    enabled INTEGER NOT NULL DEFAULT 1,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_by TEXT NOT NULL DEFAULT 'local_user',
    last_run_at TEXT,
    last_status TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scheduled_job_runs (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    agency_level TEXT NOT NULL,
    status TEXT NOT NULL,
    analysis_id TEXT,
    summary TEXT NOT NULL DEFAULT '',
    alerts_json TEXT NOT NULL DEFAULT '[]',
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES scheduled_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS activation_proposals (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'manual',
    source_ref_id TEXT,
    execution_mode TEXT NOT NULL DEFAULT 'dry_run_sandbox',
    status TEXT NOT NULL DEFAULT 'proposed',
    budget_delta_pct REAL,
    guardrail_max_pct REAL NOT NULL DEFAULT 25.0,
    guardrail_passed INTEGER NOT NULL DEFAULT 1,
    guardrail_override_reason TEXT NOT NULL DEFAULT '',
    proposed_by TEXT NOT NULL DEFAULT 'local_user',
    approved_by TEXT NOT NULL DEFAULT '',
    rejected_reason TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    compiled_request_json TEXT NOT NULL DEFAULT '{}',
    rollback_snapshot_json TEXT NOT NULL DEFAULT '{}',
    execution_result_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    executed_at TEXT,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);
"""


class MetadataDB:
    def __init__(self, db_path: Path | None = None, database_url: str | None = None) -> None:
        self.database_url = (database_url or os.getenv("ISAAC_DATABASE_URL") or "").strip()
        self.backend_kind = "postgresql" if self.database_url.startswith(("postgres://", "postgresql://")) else "sqlite"
        self.db_path = db_path or settings.db_path
        if self.backend_kind == "sqlite":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_defaults()

    def get_backend_info(self) -> dict[str, Any]:
        return {
            "metadata_backend": self.backend_kind,
            "storage_mode": settings.storage_mode,
            "postgres_adapter_ready": True,
            "multi_instance_safe": self.backend_kind == "postgresql",
        }

    @contextmanager
    def connect(self) -> Iterator[Any]:
        if self.backend_kind == "postgresql":
            raw_conn = None
            try:
                import psycopg  # type: ignore
                from psycopg.rows import dict_row  # type: ignore

                raw_conn = psycopg.connect(self.database_url, row_factory=dict_row)
            except ImportError:
                import psycopg2  # type: ignore
                from psycopg2.extras import RealDictCursor  # type: ignore

                raw_conn = psycopg2.connect(self.database_url, cursor_factory=RealDictCursor)
            conn = _PostgresConnectionProxy(raw_conn)
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            if self.backend_kind == "sqlite":
                if settings.storage_mode == "gcs_mount":
                    # Cloud Run GCS FUSE volumes do not support WAL -shm shared memory locks; use DELETE journal mode
                    conn.execute("PRAGMA journal_mode=DELETE;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                else:
                    conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(SCHEMA_SQL)
            if self.backend_kind == "sqlite":
                # Safe schema migration for existing SQLite databases
                cols = [r["name"] for r in conn.execute("PRAGMA table_info(conversations)").fetchall()]
                if "session_context_json" not in cols:
                    conn.execute("ALTER TABLE conversations ADD COLUMN session_context_json TEXT NOT NULL DEFAULT '{}'")
                bp_cols = [r["name"] for r in conn.execute("PRAGMA table_info(blueprint_runs)").fetchall()]
                if "params_json" not in bp_cols:
                    conn.execute("ALTER TABLE blueprint_runs ADD COLUMN params_json TEXT NOT NULL DEFAULT '{}'")
                if "metrics_summary_json" not in bp_cols:
                    conn.execute("ALTER TABLE blueprint_runs ADD COLUMN metrics_summary_json TEXT NOT NULL DEFAULT '{}'")

    def _seed_defaults(self) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM projects").fetchone()
            if row["c"] == 0:
                default_ctx = {
                    "client_name": "Demo Retail & Media Brand",
                    "industry": "Marketing & Commerce",
                    "brand": "Northstar Consumer",
                    "product_category": "Omnichannel Retail",
                    "business_objectives": [
                        "Grow profitable incremental revenue",
                        "Identify media diminishing returns and optimal channel mix",
                        "Diagnose ROAS and conversion efficiency shifts",
                    ],
                    "primary_kpis": ["roas", "revenue", "conversions"],
                    "secondary_kpis": ["cpa", "cpm", "ctr", "cvr", "aov"],
                    "total_budget": 10000000.0,
                    "decision_horizon": "Quarterly",
                    "known_events": [
                        {"date": "2025-11-01", "label": "Holiday promo period & Q4 CPM inflation"}
                    ],
                }
                conn.execute(
                    """
                    INSERT INTO projects (id, name, description, organization_id, client_id, business_context_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "proj_default",
                        "Marketing & Media Analytics Workspace",
                        "Default workspace pre-configured for omnichannel marketing science, diagnostics, and scenario optimization.",
                        "default_org",
                        "default_client",
                        json.dumps(default_ctx),
                        now,
                        now,
                    ),
                )

            # Seed default L0-L5 agency permissions (L0 & L1 enabled, L2-L5 disabled per §8)
            p_row = conn.execute("SELECT COUNT(*) AS c FROM permission_grants").fetchone()
            if p_row["c"] == 0:
                defaults = [
                    ("L0", 1, "Execute explicitly requested analyses"),
                    ("L1", 1, "Provide assistance and suggestions during user interaction"),
                    ("L2", 0, "Independently investigate approved datasets (autonomous discovery)"),
                    ("L3", 0, "Continuously monitor data and detect changes"),
                    ("L4", 0, "Independently initiate intervention recommendations"),
                    ("L5", 0, "Execute authorized external actions"),
                ]
                for lvl, enabled, desc in defaults:
                    conn.execute(
                        """
                        INSERT INTO permission_grants (
                            id, organization_id, client_id, project_id, dataset_id, user_id,
                            capability, agency_level, enabled, authorizing_party, scope_description,
                            approval_date, expiration_date, execution_frequency, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"perm_default_{lvl.lower()}",
                            "default_org",
                            "default_client",
                            None,
                            None,
                            "local_user",
                            "*",
                            lvl,
                            enabled,
                            "system_default" if enabled else "",
                            desc,
                            now if enabled else None,
                            None,
                            "on_demand",
                            now,
                            now,
                        ),
                    )

    # --- Generic helpers ---
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at
                """,
                (key, json.dumps(value), now),
            )

    def new_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:12]}"


db = MetadataDB()
