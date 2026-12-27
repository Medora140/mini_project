import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tracks (
    track_id TEXT PRIMARY KEY,
    sha256 TEXT UNIQUE NOT NULL,
    filepath TEXT NOT NULL,
    title TEXT NOT NULL,
    duration_sec REAL,
    bpm REAL,
    camelot_key TEXT,
    valence REAL,
    arousal REAL,
    vocal_ratio REAL,
    integrated_lufs REAL,
    energy_std REAL,
    energy_arc_json TEXT,
    active_start_sec REAL,
    active_end_sec REAL,
    loop_body_start_sec REAL,
    loop_body_end_sec REAL,
    downbeats_json TEXT,
    top_tags_json TEXT,
    tag_scores_json TEXT,
    occasion TEXT,
    semantic_metadata_json TEXT,
    indexed_status TEXT NOT NULL DEFAULT 'PENDING',
    error_message TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS catalog_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tracks_status ON tracks(indexed_status);
CREATE INDEX IF NOT EXISTS idx_tracks_sha256 ON tracks(sha256);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrackDB:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=15.0,
        )
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self.conn.executescript(SCHEMA_SQL)
            columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(tracks)")}
            if "semantic_metadata_json" not in columns:
                self.conn.execute("ALTER TABLE tracks ADD COLUMN semantic_metadata_json TEXT")
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> "TrackDB":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def get_by_sha256(self, sha256_hex: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM tracks WHERE sha256 = ?", (sha256_hex,)
            ).fetchone()
            return dict(row) if row else None

    def get_by_id(self, track_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM tracks WHERE track_id = ?", (track_id,)
            ).fetchone()
            return dict(row) if row else None

    def mark_pending(
        self, track_id: str, sha256_hex: str, filepath: str, title: str
    ) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO tracks (track_id, sha256, filepath, title, indexed_status, error_message, updated_at)
                VALUES (?, ?, ?, ?, 'PENDING', NULL, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    filepath = excluded.filepath,
                    title = excluded.title,
                    indexed_status = 'PENDING',
                    error_message = NULL,
                    updated_at = excluded.updated_at
                """,
                (track_id, sha256_hex, filepath, title, _utc_now()),
            )
            self.conn.commit()

    def commit_indexed(self, track_id: str, metadata: dict[str, Any]) -> None:
        with self._lock:
            self.conn.execute(
                """
                UPDATE tracks SET
                    duration_sec = ?,
                    bpm = ?,
                    camelot_key = ?,
                    valence = ?,
                    arousal = ?,
                    vocal_ratio = ?,
                    integrated_lufs = ?,
                    energy_std = ?,
                    energy_arc_json = ?,
                    active_start_sec = ?,
                    active_end_sec = ?,
                    loop_body_start_sec = ?,
                    loop_body_end_sec = ?,
                    downbeats_json = ?,
                    top_tags_json = ?,
                    tag_scores_json = ?,
                    occasion = ?,
                    semantic_metadata_json = ?,
                    indexed_status = 'INDEXED',
                    error_message = NULL,
                    updated_at = ?
                WHERE track_id = ?
                """,
                (
                    metadata["duration_sec"],
                    metadata["bpm"],
                    metadata["camelot_key"],
                    metadata["valence"],
                    metadata["arousal"],
                    metadata["vocal_ratio"],
                    metadata["integrated_lufs"],
                    metadata["energy_std"],
                    json.dumps(metadata["energy_arc"]),
                    metadata["active_start_sec"],
                    metadata["active_end_sec"],
                    metadata["loop_body_start_sec"],
                    metadata["loop_body_end_sec"],
                    json.dumps(metadata["downbeats"]),
                    json.dumps(metadata["top_tags"]),
                    json.dumps(metadata.get("tag_scores", {})),
                    metadata.get("occasion"),
                    json.dumps({
                        "occasion_source": metadata.get("occasion_source"),
                        "declared_tags": metadata.get("declared_tags", {}),
                    }),
                    _utc_now(),
                    track_id,
                ),
            )
            self.conn.commit()

    def mark_failed(self, track_id: str, error_message: str) -> None:
        with self._lock:
            self.conn.execute(
                """
                UPDATE tracks
                SET indexed_status = 'FAILED', error_message = ?, updated_at = ?
                WHERE track_id = ?
                """,
                (error_message[:1000], _utc_now(), track_id),
            )
            self.conn.commit()

    def list_by_status(self, statuses: tuple[str, ...]) -> list[dict[str, Any]]:
        with self._lock:
            placeholders = ",".join("?" for _ in statuses)
            rows = self.conn.execute(
                f"SELECT * FROM tracks WHERE indexed_status IN ({placeholders})",
                statuses,
            ).fetchall()
            return [dict(r) for r in rows]

    def write(self, statement: str, parameters: tuple[Any, ...]) -> None:
        with self._lock, self.conn:
            self.conn.execute(statement, parameters)

    def require_catalog_signature(self, signature: str, compatible: set[str] | None = None) -> None:
        with self._lock:
            row = self.conn.execute(
                "SELECT value FROM catalog_metadata WHERE key = 'analysis_signature'"
            ).fetchone()
            if row is not None and (row["value"] == signature or row["value"] in (compatible or set())):
                return
            if self.conn.execute(
                "SELECT 1 FROM tracks WHERE indexed_status = 'INDEXED' LIMIT 1"
            ).fetchone():
                raise ValueError("Catalog analysis settings changed. Start with fresh catalog stores.")
            self.conn.execute(
                "INSERT OR REPLACE INTO catalog_metadata VALUES ('analysis_signature', ?)",
                (signature,),
            )
            self.conn.commit()

    def list_all_indexed(self) -> list[dict[str, Any]]:
        return self.list_by_status(("INDEXED",))