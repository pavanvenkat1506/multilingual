"""
End-to-end Flask application tests covering all 9 routes and user workflows.
"""
import io
import os

from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

from app import create_app
from modules import speech_embeddings
from tests.conftest import write_synthetic_wav


def test_end_to_end_web_workflow(isolated_env, monkeypatch):
    tmp = isolated_env["tmp_path"]
    app = create_app(db_path=isolated_env["db_path"])
    app.config["TESTING"] = True
    client = app.test_client()

    # Empty state pages render cleanly
    for route in ["/", "/upload", "/overview", "/quality", "/embeddings", "/selection", "/comparison", "/reports", "/about", "/api/health"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"

    # Prepare audio + metadata CSV
    w1 = write_synthetic_wav(str(tmp / "tel1.wav"), duration_sec=2.0, freq=220.0, amp=0.5)
    w2 = write_synthetic_wav(str(tmp / "eng1.wav"), duration_sec=2.0, freq=440.0, amp=0.5)
    w3 = write_synthetic_wav(str(tmp / "tam1.wav"), duration_sec=2.0, freq=660.0, amp=0.5)
    w4 = write_synthetic_wav(str(tmp / "hin1.wav"), duration_sec=2.0, freq=880.0, amp=0.5)

    csv_bytes = (
        b"filename,speaker_id,language,transcript\n"
        b"tel1.wav,SPK_1,Telugu,namaskaram\n"
        b"eng1.wav,SPK_2,English,hello\n"
        b"tam1.wav,SPK_3,Tamil,vanakkam\n"
        b"hin1.wav,SPK_4,Hindi,namaste\n"
    )

    def _open_mem(path: str):
        with open(path, "rb") as f:
            return (io.BytesIO(f.read()), os.path.basename(path))

    upload_resp = client.post(
        "/upload",
        data={
            "action": "upload_audio",
            "dataset_mode": "new",
            "dataset_name": "E2E Multilingual Corpus",
            "normalize_audio": "on",
            "audio_files": [
                _open_mem(w1),
                _open_mem(w2),
                _open_mem(w3),
                _open_mem(w4),
            ],
            "metadata_csv": (io.BytesIO(csv_bytes), "metadata.csv"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert upload_resp.status_code == 200
    assert b"tel1.wav" in upload_resp.data

    # Inject tiny model for offline E2E embedding test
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

    emb_resp = client.post(
        "/embeddings",
        data={"model_name": "facebook/wav2vec2-xls-r-300m", "max_duration_sec": "30"},
        follow_redirects=True,
    )
    assert emb_resp.status_code == 200
    assert b"32-D" in emb_resp.data

    # Run comparison of all 4 methods
    comp_resp = client.post(
        "/comparison",
        data={"target_count": "2", "seed": "42", "min_quality": "50", "exclude_duplicates": "on"},
        follow_redirects=True,
    )
    assert comp_resp.status_code == 200
    assert b"Diversity-Based Selection" in comp_resp.data
    assert b"Balanced-Speaker Selection" in comp_resp.data

    # Verify populated pages and exports
    for route in ["/", "/overview", "/quality", "/selection", "/reports"]:
        r = client.get(route)
        assert r.status_code == 200

    for exp in ["dataset_csv", "quality_csv", "selected_csv", "comparison_csv", "selected_zip", "summary_md"]:
        r = client.get(f"/export/{exp}")
        assert r.status_code == 200, f"Export {exp} failed"
        assert len(r.data) > 0
