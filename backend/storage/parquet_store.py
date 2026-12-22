"""Project-isolated Parquet + DuckDB analytical query plane."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backend.core.config import settings


def quote_ident(ident: str) -> str:
    """Safely double-quote a SQL identifier for DuckDB."""
    clean = ident.replace('"', '""')
    return f'"{clean}"'


def sanitize_column_name(name: str) -> str:
    cleaned = re.sub(r"\s+", "_", str(name).strip())
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "", cleaned)
    if not cleaned:
        cleaned = "col"
    if cleaned[0].isdigit():
        cleaned = f"c_{cleaned}"
    return cleaned


class ParquetStore:
    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or settings.projects_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def project_dir(self, project_id: str) -> Path:
        safe_id = re.sub(r"[^0-9a-zA-Z_-]", "", project_id)
        p = self.base_dir / safe_id
        (p / "parquet").mkdir(parents=True, exist_ok=True)
        (p / "exports").mkdir(parents=True, exist_ok=True)
        return p

    def write_dataframe(self, project_id: str, dataset_id: str, df: pd.DataFrame) -> tuple[Path, int]:
        path = self.project_dir(project_id) / "parquet" / f"{dataset_id}.parquet"
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, str(path), compression="snappy")
        return path, path.stat().st_size

    def read_dataframe(self, parquet_path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
        return pd.read_parquet(str(parquet_path), columns=columns)

    def query_parquet(
        self,
        parquet_path: str | Path,
        sql_template: str,
        params: list[Any] | None = None,
    ) -> pd.DataFrame:
        """Execute a controlled DuckDB query where {table} refers to the Parquet file."""
        con = duckdb.connect(":memory:")
        try:
            path_str = str(Path(parquet_path).resolve()).replace("'", "''")
            con.execute(f"CREATE VIEW dataset AS SELECT * FROM read_parquet('{path_str}')")
            sql = sql_template.replace("{table}", "dataset")
            if params:
                return con.execute(sql, params).df()
            return con.execute(sql).df()
        finally:
            con.close()

    def query_page(
        self,
        parquet_path: str | Path,
        offset: int = 0,
        limit: int = 100,
        sort_by: str | None = None,
        sort_dir: str = "asc",
        search: str | None = None,
    ) -> tuple[list[dict[str, Any]], int, list[str]]:
        con = duckdb.connect(":memory:")
        try:
            path_str = str(Path(parquet_path).resolve()).replace("'", "''")
            con.execute(f"CREATE VIEW dataset AS SELECT * FROM read_parquet('{path_str}')")
            cols_df = con.execute("DESCRIBE dataset").df()
            columns = cols_df["column_name"].tolist()

            where_clause = ""
            params: list[Any] = []
            if search and search.strip():
                likes = [f"CAST({quote_ident(c)} AS VARCHAR) ILIKE ?" for c in columns[:25]]
                where_clause = "WHERE " + " OR ".join(likes)
                params = [f"%{search.strip()}%"] * len(likes)

            total = int(con.execute(f"SELECT COUNT(*) FROM dataset {where_clause}", params).fetchone()[0])

            order_clause = ""
            if sort_by and sort_by in columns:
                direction = "DESC" if sort_dir.lower() == "desc" else "ASC"
                order_clause = f"ORDER BY {quote_ident(sort_by)} {direction} NULLS LAST"

            page_df = con.execute(
                f"SELECT * FROM dataset {where_clause} {order_clause} LIMIT ? OFFSET ?",
                params + [int(limit), int(offset)],
            ).df()

            # Convert NaN / Timestamps to JSON-safe values
            records = _df_to_json_records(page_df)
            return records, total, columns
        finally:
            con.close()

    def delete_dataset_files(self, parquet_path: str | Path) -> None:
        p = Path(parquet_path)
        if p.exists():
            p.unlink()

    def file_sha256(self, parquet_path: str | Path) -> str:
        h = hashlib.sha256()
        with open(parquet_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]


def _df_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        clean: dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif hasattr(v, "isoformat"):
                clean[k] = v.isoformat()
            elif hasattr(v, "item"):
                clean[k] = v.item()
            else:
                clean[k] = v
        records.append(clean)
    return records


parquet_store = ParquetStore()
