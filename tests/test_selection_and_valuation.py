"""
Tests for Wav2Vec2 XLS-R embedding pipeline, cosine similarity/distance,
all 4 sample selection strategies, valuation formulas, and exports.
"""
import io
import os
import zipfile

import numpy as np
import pytest
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model
from werkzeug.datastructures import FileStorage

from modules import speech_embeddings
from modules.dataset_manager import DatasetManager
from modules.dataset_valuation import compare_all_methods, compute_selection_valuation
from modules.diversity_analysis import compute_cosine_distance_matrix, compute_cosine_similarity_matrix
from modules.report_generator import (
    export_comparison_report_csv,
    export_dataset_analysis_csv,
    export_quality_report_csv,
    export_selected_audio_zip,
    export_selected_metadata_csv,
    generate_summary_report,
)
from modules.sample_selection import run_selection_method
from tests.conftest import write_synthetic_wav


def _fs(path: str) -> FileStorage:
    with open(path, "rb") as f:
        return FileStorage(stream=io.BytesIO(f.read()), filename=os.path.basename(path))


def test_cosine_formulas_exact():
    a = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    sim = compute_cosine_similarity_matrix(a)
    dist = compute_cosine_distance_matrix(a)
    assert np.isclose(sim[0, 1], 0.0, atol=1e-6)
    assert np.isclose(dist[0, 1], 1.0, atol=1e-6)
    assert np.isclose(sim[0, 2], 1.0 / np.sqrt(2.0), atol=1e-5)
    assert np.isclose(dist[0, 0], 0.0, atol=1e-6)


def test_embeddings_selection_valuation_and_exports(isolated_env, monkeypatch):
    db = isolated_env["db"]
    tmp = isolated_env["tmp_path"]
    mgr = DatasetManager(db=db)
    ds_id = db.create_dataset("Multilingual Valuation Test")

    # Create 6 recordings across 3 speakers (imbalanced: SPK_A has 4, SPK_B has 1, SPK_C has 1)
    # with distinct frequencies so acoustic/embedding properties differ
    specs = [
        ("a1.wav", "SPK_A", "Telugu", 220.0, 0.5, 2.0),
        ("a2.wav", "SPK_A", "Telugu", 230.0, 0.5, 2.0),
        ("a3.wav", "SPK_A", "English", 240.0, 0.5, 2.0),
        ("a4.wav", "SPK_A", "English", 250.0, 0.008, 2.0),  # low volume
        ("b1.wav", "SPK_B", "Tamil", 660.0, 0.5, 2.0),
        ("c1.wav", "SPK_C", "Hindi", 1100.0, 0.5, 2.0),
    ]
    uploads = []
    rows = ["filename,speaker_id,language,transcript"]
    for fname, spk, lang, freq, amp, dur in specs:
        p = write_synthetic_wav(str(tmp / fname), duration_sec=dur, sr=16000, freq=freq, amp=amp)
        uploads.append(_fs(p))
        rows.append(f"{fname},{spk},{lang},sample")

    csv_path = tmp / "meta.csv"
    csv_path.write_text("\n".join(rows), encoding="utf-8")
    mgr.ingest_files(ds_id, uploads, metadata_csv_file=_fs(str(csv_path)))

    # Verify diversity fails cleanly before embeddings exist
    with pytest.raises(ValueError, match="embeddings have not been extracted"):
        run_selection_method(ds_id, method="diversity", target_count=3, db=db)

    # Use a real tiny Wav2Vec2Model (PyTorch + HuggingFace Transformers) to test the
    # exact embedding extraction pipeline offline without downloading 1.2 GB weights.
    tiny_cfg = Wav2Vec2Config(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=(16, 16, 16, 16, 16, 16, 16),
    )
    tiny_model = Wav2Vec2Model(tiny_cfg).eval()
    tiny_fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0)
    monkeypatch.setitem(
        speech_embeddings._MODEL_CACHE,
        "facebook/wav2vec2-xls-r-300m",
        (tiny_fe, tiny_model, "cpu"),
    )

    emb_res = speech_embeddings.extract_dataset_embeddings(ds_id, db=db)
    assert emb_res["success"] is True
    assert emb_res["extracted_count"] == 6
    assert emb_res["embedding_dim"] == 32
    assert os.path.exists(emb_res["embeddings_path"])

    # 1. Random selection reproducibility
    r1 = run_selection_method(ds_id, method="random", target_count=3, seed=42, db=db)
    r2 = run_selection_method(ds_id, method="random", target_count=3, seed=42, db=db)
    assert r1["selected_ids"] == r2["selected_ids"]
    assert r1["metrics"]["selection_ratio_pct"] == 50.0

    # 2. Balanced-Speaker selection must cover all 3 speakers when selecting N=3
    bal = run_selection_method(ds_id, method="balanced_speaker", target_count=3, db=db)
    assert bal["metrics"]["selected_unique_speakers"] == 3
    assert bal["metrics"]["speaker_coverage_pct"] == 100.0

    # 3. Quality-Based selection excludes low-volume sample when min_quality=75
    qual = run_selection_method(ds_id, method="quality", target_count=6, min_quality=75.0, db=db)
    selected_names = {r["original_filename"] for r in qual["selected_records"]}
    assert "a4.wav" not in selected_names

    # 4. Diversity-Based selection works with XLS-R embeddings
    div = run_selection_method(ds_id, method="diversity", target_count=3, db=db)
    assert len(div["selected_ids"]) == 3
    assert div["metrics"]["mean_cosine_distance"] is not None

    # Compare all 4 methods
    comp = compare_all_methods(ds_id, target_count=3, db=db)
    assert len(comp["comparisons"]) == 4
    assert comp["errors"] == {}

    # Exports
    ds_csv = export_dataset_analysis_csv(ds_id, db=db)
    q_csv = export_quality_report_csv(ds_id, db=db)
    sel_csv = export_selected_metadata_csv(ds_id, db=db)
    comp_csv = export_comparison_report_csv(ds_id, db=db)
    zip_path = export_selected_audio_zip(ds_id, db=db)
    summary = generate_summary_report(ds_id, db=db)

    for p in [ds_csv, q_csv, sel_csv, comp_csv, zip_path, summary["report_path"]]:
        assert os.path.exists(p) and os.path.getsize(p) > 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "selected_metadata.csv" in names
        assert any(n.startswith("audio/") for n in names)
