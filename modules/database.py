"""
SQLite database management for SpeechSet.
Handles persistent storage of datasets, audio metadata, extracted features,
quality assessments, selection runs, and analysis history.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import Config


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Thread-safe SQLite wrapper for SpeechSet."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or Config.DATABASE_PATH
        Config.ensure_directories()
        self.init_db()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create database tables if they do not exist."""
        with self.get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    total_files INTEGER DEFAULT 0,
                    valid_files INTEGER DEFAULT 0,
                    invalid_files INTEGER DEFAULT 0,
                    duplicate_files INTEGER DEFAULT 0,
                    missing_metadata_files INTEGER DEFAULT 0,
                    total_duration_sec REAL DEFAULT 0.0,
                    embeddings_model TEXT DEFAULT '',
                    embeddings_dim INTEGER DEFAULT 0,
                    embeddings_path TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS audio_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    processed_path TEXT DEFAULT '',
                    file_size_bytes INTEGER DEFAULT 0,
                    file_hash TEXT DEFAULT '',
                    audio_fingerprint TEXT DEFAULT '',
                    is_duplicate INTEGER DEFAULT 0,
                    duplicate_of_id INTEGER DEFAULT NULL,
                    duplicate_reason TEXT DEFAULT '',
                    speaker_id TEXT DEFAULT 'Unknown',
                    language TEXT DEFAULT 'Unknown',
                    transcript TEXT DEFAULT '',
                    metadata_status TEXT DEFAULT 'Missing',
                    is_valid INTEGER DEFAULT 1,
                    validation_error TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0.0,
                    sample_rate INTEGER DEFAULT 0,
                    channels INTEGER DEFAULT 0,
                    rms_energy REAL DEFAULT 0.0,
                    zcr REAL DEFAULT 0.0,
                    spectral_centroid REAL DEFAULT 0.0,
                    peak_amplitude REAL DEFAULT 0.0,
                    mfcc_json TEXT DEFAULT '[]',
                    clipping_ratio REAL DEFAULT 0.0,
                    active_speech_ratio REAL DEFAULT 0.0,
                    estimated_snr_db REAL DEFAULT 0.0,
                    quality_score REAL DEFAULT 0.0,
                    quality_category TEXT DEFAULT 'Pending',
                    quality_issues_json TEXT DEFAULT '[]',
                    quality_breakdown_json TEXT DEFAULT '{}',
                    has_embedding INTEGER DEFAULT 0,
                    embedding_index INTEGER DEFAULT -1,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS selection_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    method TEXT NOT NULL,
                    target_count INTEGER NOT NULL,
                    parameters_json TEXT DEFAULT '{}',
                    selected_ids_json TEXT DEFAULT '[]',
                    metrics_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS analysis_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    details_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_audio_dataset ON audio_files(dataset_id);
                CREATE INDEX IF NOT EXISTS idx_selection_dataset ON selection_runs(dataset_id);
                CREATE INDEX IF NOT EXISTS idx_history_dataset ON analysis_history(dataset_id);
                """
            )

    # ------------------------------------------------------------------
    # Datasets
    # ------------------------------------------------------------------
    def create_dataset(self, name: str, description: str = "") -> int:
        now = _utc_now()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO datasets (name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (name.strip(), description.strip(), now, now),
            )
            dataset_id = int(cur.lastrowid)
        self.log_history(dataset_id, "DATASET_CREATED", f"Created dataset '{name.strip()}'")
        return dataset_id

    def get_dataset(self, dataset_id: int) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            return dict(row) if row else None

    def list_datasets(self) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_dataset(self, dataset_id: int) -> bool:
        with self.get_connection() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return cur.rowcount > 0

    def update_dataset_stats(self, dataset_id: int) -> Dict[str, Any]:
        """Recompute and persist aggregate dataset statistics from audio_files."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_files,
                    SUM(CASE WHEN is_valid = 1 THEN 1 ELSE 0 END) AS valid_files,
                    SUM(CASE WHEN is_valid = 0 THEN 1 ELSE 0 END) AS invalid_files,
                    SUM(CASE WHEN is_duplicate = 1 THEN 1 ELSE 0 END) AS duplicate_files,
                    SUM(CASE WHEN metadata_status != 'Complete' THEN 1 ELSE 0 END) AS missing_metadata_files,
                    COALESCE(SUM(CASE WHEN is_valid = 1 THEN duration_sec ELSE 0.0 END), 0.0) AS total_duration_sec
                FROM audio_files
                WHERE dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()
            stats = {
                "total_files": int(row["total_files"] or 0),
                "valid_files": int(row["valid_files"] or 0),
                "invalid_files": int(row["invalid_files"] or 0),
                "duplicate_files": int(row["duplicate_files"] or 0),
                "missing_metadata_files": int(row["missing_metadata_files"] or 0),
                "total_duration_sec": round(float(row["total_duration_sec"] or 0.0), 3),
            }
            conn.execute(
                """
                UPDATE datasets
                SET total_files = ?, valid_files = ?, invalid_files = ?,
                    duplicate_files = ?, missing_metadata_files = ?,
                    total_duration_sec = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    stats["total_files"],
                    stats["valid_files"],
                    stats["invalid_files"],
                    stats["duplicate_files"],
                    stats["missing_metadata_files"],
                    stats["total_duration_sec"],
                    _utc_now(),
                    dataset_id,
                ),
            )
        return stats

    def update_dataset_embeddings_info(
        self, dataset_id: int, model_name: str, embedding_dim: int, embeddings_path: str
    ) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE datasets
                SET embeddings_model = ?, embeddings_dim = ?, embeddings_path = ?, updated_at = ?
                WHERE id = ?
                """,
                (model_name, embedding_dim, embeddings_path, _utc_now(), dataset_id),
            )

    # ------------------------------------------------------------------
    # Audio Files
    # ------------------------------------------------------------------
    def insert_audio_file(self, record: Dict[str, Any]) -> int:
        now = _utc_now()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO audio_files (
                    dataset_id, original_filename, stored_filename, file_path,
                    processed_path, file_size_bytes, file_hash, audio_fingerprint,
                    is_duplicate, duplicate_of_id, duplicate_reason,
                    speaker_id, language, transcript, metadata_status,
                    is_valid, validation_error, duration_sec, sample_rate, channels,
                    rms_energy, zcr, spectral_centroid, peak_amplitude, mfcc_json,
                    clipping_ratio, active_speech_ratio, estimated_snr_db,
                    quality_score, quality_category, quality_issues_json,
                    quality_breakdown_json, has_embedding, embedding_index, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    record["dataset_id"],
                    record["original_filename"],
                    record["stored_filename"],
                    record["file_path"],
                    record.get("processed_path", ""),
                    record.get("file_size_bytes", 0),
                    record.get("file_hash", ""),
                    record.get("audio_fingerprint", ""),
                    int(bool(record.get("is_duplicate", False))),
                    record.get("duplicate_of_id"),
                    record.get("duplicate_reason", ""),
                    record.get("speaker_id", "Unknown"),
                    record.get("language", "Unknown"),
                    record.get("transcript", ""),
                    record.get("metadata_status", "Missing"),
                    int(bool(record.get("is_valid", True))),
                    record.get("validation_error", ""),
                    float(record.get("duration_sec", 0.0)),
                    int(record.get("sample_rate", 0)),
                    int(record.get("channels", 0)),
                    float(record.get("rms_energy", 0.0)),
                    float(record.get("zcr", 0.0)),
                    float(record.get("spectral_centroid", 0.0)),
                    float(record.get("peak_amplitude", 0.0)),
                    json.dumps(record.get("mfcc_summary", [])),
                    float(record.get("clipping_ratio", 0.0)),
                    float(record.get("active_speech_ratio", 0.0)),
                    float(record.get("estimated_snr_db", 0.0)),
                    float(record.get("quality_score", 0.0)),
                    record.get("quality_category", "Pending"),
                    json.dumps(record.get("quality_issues", [])),
                    json.dumps(record.get("quality_breakdown", {})),
                    int(bool(record.get("has_embedding", False))),
                    int(record.get("embedding_index", -1)),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_audio_files(self, dataset_id: int) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audio_files WHERE dataset_id = ? ORDER BY id ASC",
                (dataset_id,),
            ).fetchall()
            result = []
            for r in rows:
                item = dict(r)
                item["mfcc_summary"] = json.loads(item.get("mfcc_json") or "[]")
                item["quality_issues"] = json.loads(item.get("quality_issues_json") or "[]")
                item["quality_breakdown"] = json.loads(item.get("quality_breakdown_json") or "{}")
                item["is_valid"] = bool(item["is_valid"])
                item["is_duplicate"] = bool(item["is_duplicate"])
                item["has_embedding"] = bool(item["has_embedding"])
                result.append(item)
            return result

    def get_audio_file_by_id(self, file_id: int) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM audio_files WHERE id = ?", (file_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["mfcc_summary"] = json.loads(item.get("mfcc_json") or "[]")
            item["quality_issues"] = json.loads(item.get("quality_issues_json") or "[]")
            item["quality_breakdown"] = json.loads(item.get("quality_breakdown_json") or "{}")
            item["is_valid"] = bool(item["is_valid"])
            item["is_duplicate"] = bool(item["is_duplicate"])
            item["has_embedding"] = bool(item["has_embedding"])
            return item

    def update_audio_metadata(
        self, file_id: int, speaker_id: str, language: str, transcript: str, metadata_status: str
    ) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE audio_files
                SET speaker_id = ?, language = ?, transcript = ?, metadata_status = ?
                WHERE id = ?
                """,
                (speaker_id, language, transcript, metadata_status, file_id),
            )

    def update_audio_quality(
        self,
        file_id: int,
        quality_score: float,
        quality_category: str,
        quality_issues: List[str],
        quality_breakdown: Dict[str, Any],
    ) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE audio_files
                SET quality_score = ?, quality_category = ?,
                    quality_issues_json = ?, quality_breakdown_json = ?
                WHERE id = ?
                """,
                (
                    float(quality_score),
                    quality_category,
                    json.dumps(quality_issues),
                    json.dumps(quality_breakdown),
                    file_id,
                ),
            )

    def update_audio_embedding_status(
        self, file_id: int, has_embedding: bool, embedding_index: int
    ) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE audio_files
                SET has_embedding = ?, embedding_index = ?
                WHERE id = ?
                """,
                (int(has_embedding), int(embedding_index), file_id),
            )

    # ------------------------------------------------------------------
    # Selection Runs
    # ------------------------------------------------------------------
    def save_selection_run(
        self,
        dataset_id: int,
        method: str,
        target_count: int,
        parameters: Dict[str, Any],
        selected_ids: List[int],
        metrics: Dict[str, Any],
    ) -> int:
        now = _utc_now()
        with self.get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO selection_runs (
                    dataset_id, method, target_count, parameters_json,
                    selected_ids_json, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    method,
                    target_count,
                    json.dumps(parameters),
                    json.dumps(selected_ids),
                    json.dumps(metrics),
                    now,
                ),
            )
            run_id = int(cur.lastrowid)
        self.log_history(
            dataset_id,
            "SAMPLE_SELECTION",
            f"Ran {method} selection: selected {len(selected_ids)} of {target_count} requested samples",
            metrics,
        )
        return run_id

    def get_selection_runs(self, dataset_id: int) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM selection_runs WHERE dataset_id = ? ORDER BY id DESC",
                (dataset_id,),
            ).fetchall()
            results = []
            for r in rows:
                item = dict(r)
                item["parameters"] = json.loads(item.get("parameters_json") or "{}")
                item["selected_ids"] = json.loads(item.get("selected_ids_json") or "[]")
                item["metrics"] = json.loads(item.get("metrics_json") or "{}")
                results.append(item)
            return results

    def get_latest_selection_by_method(self, dataset_id: int) -> Dict[str, Dict[str, Any]]:
        """Return the most recent selection run for each selection method."""
        runs = self.get_selection_runs(dataset_id)
        latest: Dict[str, Dict[str, Any]] = {}
        for run in runs:
            method = run["method"]
            if method not in latest:
                latest[method] = run
        return latest

    # ------------------------------------------------------------------
    # Analysis History
    # ------------------------------------------------------------------
    def log_history(
        self,
        dataset_id: Optional[int],
        event_type: str,
        summary: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO analysis_history (dataset_id, event_type, summary, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (dataset_id, event_type, summary, json.dumps(details or {}), _utc_now()),
            )

    def get_history(self, dataset_id: Optional[int] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            if dataset_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM analysis_history
                    WHERE dataset_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (dataset_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM analysis_history ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            results = []
            for r in rows:
                item = dict(r)
                item["details"] = json.loads(item.get("details_json") or "{}")
                results.append(item)
            return results
