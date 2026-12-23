"""Application settings and path configuration for Isaac."""
from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class IsaacSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ISAAC_",
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Isaac"
    version: str = "0.1.0"
    data_dir: Path = ROOT_DIR / "data"
    registry_dir: Path = ROOT_DIR / "registry"
    blueprints_dir: Path = ROOT_DIR / "blueprints"
    sample_data_dir: Path = ROOT_DIR / "sample_data"
    frontend_dist_dir: Path = ROOT_DIR / "frontend" / "dist"

    # LLM Provider settings (provider-independent; Gemini default)
    llm_provider: str = "gemini"  # gemini | openai | anthropic | ollama | deterministic
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    ollama_base_url: str = "http://127.0.0.1:11434"

    # Security / Governance & Storage
    auth_mode: str = "local"  # local | password
    access_password: str | None = os.getenv("ISAAC_ACCESS_PASSWORD")
    session_secret: str = os.getenv("ISAAC_SESSION_SECRET") or "isaac-local-session-secret-change-in-prod"
    storage_mode: str = os.getenv("ISAAC_STORAGE_MODE") or "local"  # local (SQLite WAL) | gcs_mount (SQLite DELETE)
    allow_raw_rows_to_llm: bool = False
    max_upload_mb: int = 250
    default_seed: int = 42

    @property
    def db_path(self) -> Path:
        return self.data_dir / "isaac.db"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)


settings = IsaacSettings()
settings.ensure_directories()
