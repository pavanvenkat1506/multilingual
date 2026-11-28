"""
Shared pytest fixtures and synthetic audio helpers for SpeechSet tests.
"""
import os
import sys

import numpy as np
import pytest
import soundfile as sf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config
from modules.database import DatabaseManager


def write_synthetic_wav(
    path: str,
    duration_sec: float = 2.0,
    sr: int = 22050,
    freq: float = 440.0,
    amp: float = 0.4,
    channels: int = 1,
    clipped: bool = False,
    silent: bool = False,
    subtype: str = "PCM_16",
):
    """Create a deterministic synthetic audio file on disk."""
    n = max(1, int(duration_sec * sr))
    t = np.linspace(0, duration_sec, n, endpoint=False)
    if silent:
        y = np.zeros(n, dtype=np.float32)
    else:
        # Modulated multi-harmonic signal simulating speech-like envelope
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
        y = amp * env * (0.7 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * freq * 2.1 * t))
        if clipped:
            y = np.clip(y * 8.0, -1.0, 1.0)
    if channels > 1:
        y = np.column_stack([y for _ in range(channels)])
    sf.write(path, y.astype(np.float32), sr, subtype=subtype)
    return path


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    """Isolate Config directories and SQLite database per test."""
    data_dir = tmp_path / "data"
    upload_dir = data_dir / "uploads"
    processed_dir = data_dir / "processed"
    emb_dir = data_dir / "embeddings"
    reports_dir = data_dir / "reports"
    db_dir = tmp_path / "database"
    db_path = db_dir / "test_speechset.db"

    monkeypatch.setattr(Config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(Config, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(Config, "PROCESSED_DIR", str(processed_dir))
    monkeypatch.setattr(Config, "EMBEDDINGS_DIR", str(emb_dir))
    monkeypatch.setattr(Config, "REPORTS_DIR", str(reports_dir))
    monkeypatch.setattr(Config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(Config, "DATABASE_PATH", str(db_path))

    Config.ensure_directories()
    db = DatabaseManager(db_path=str(db_path))
    return {"tmp_path": tmp_path, "db": db, "db_path": str(db_path)}
