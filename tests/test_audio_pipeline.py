"""
Tests for audio preprocessing, feature extraction, quality scoring,
duplicate detection, corrupted files, and metadata validation.
"""
import io
import os

from werkzeug.datastructures import FileStorage

from modules.dataset_manager import DatasetManager, normalize_language_label
from tests.conftest import write_synthetic_wav


def _make_filestorage(path: str, filename: str = None) -> FileStorage:
    with open(path, "rb") as f:
        data = f.read()
    return FileStorage(stream=io.BytesIO(data), filename=filename or os.path.basename(path))


def test_language_never_guessed_when_missing():
    assert normalize_language_label(None) == "Unknown"
    assert normalize_language_label("") == "Unknown"
    assert normalize_language_label("nan") == "Unknown"
    assert normalize_language_label("tel") == "Telugu"
    assert normalize_language_label("english") == "English"
    assert normalize_language_label("TA") == "Tamil"
    assert normalize_language_label("hindi") == "Hindi"


def test_audio_ingestion_features_quality_duplicates_and_invalid(isolated_env):
    db = isolated_env["db"]
    tmp = isolated_env["tmp_path"]
    mgr = DatasetManager(db=db)
    ds_id = db.create_dataset("Test Ingestion")

    good_stereo = write_synthetic_wav(str(tmp / "good_telugu.wav"), duration_sec=2.5, sr=22050, amp=0.5, channels=2)
    dup_copy = write_synthetic_wav(str(tmp / "good_telugu_copy.wav"), duration_sec=2.5, sr=22050, amp=0.5, channels=2)
    short_clip = write_synthetic_wav(str(tmp / "short.wav"), duration_sec=0.25, sr=16000, amp=0.4)
    silent_clip = write_synthetic_wav(str(tmp / "silent.wav"), duration_sec=2.0, sr=16000, silent=True)
    clipped_clip = write_synthetic_wav(str(tmp / "clipped.wav"), duration_sec=2.0, sr=16000, amp=0.9, clipped=True)
    flac_clip = write_synthetic_wav(str(tmp / "tamil_sample.flac"), duration_sec=2.2, sr=16000, freq=330.0, amp=0.4)

    corrupt_path = tmp / "corrupt.wav"
    corrupt_path.write_bytes(b"not a valid riff wav stream at all")

    bad_ext_path = tmp / "notes.txt"
    bad_ext_path.write_text("hello", encoding="utf-8")

    csv_path = tmp / "meta.csv"
    csv_path.write_text(
        "filename,speaker_id,language,transcript\n"
        "good_telugu.wav,SPK_01,Telugu,hello\n"
        "good_telugu_copy.wav,SPK_01,Telugu,hello\n"
        "short.wav,SPK_02,English,hi\n"
        "silent.wav,SPK_03,Hindi,\n"
        "tamil_sample.flac,SPK_04,Tamil,vanakkam\n",
        encoding="utf-8",
    )

    uploads = [
        _make_filestorage(good_stereo),
        _make_filestorage(dup_copy),
        _make_filestorage(short_clip),
        _make_filestorage(silent_clip),
        _make_filestorage(clipped_clip),  # missing metadata!
        _make_filestorage(flac_clip),
        _make_filestorage(str(corrupt_path)),
        _make_filestorage(str(bad_ext_path)),
    ]
    csv_fs = _make_filestorage(str(csv_path))

    res = mgr.ingest_files(ds_id, uploads, metadata_csv_file=csv_fs)
    assert res["ingested_count"] == 8

    records = {r["original_filename"]: r for r in db.get_audio_files(ds_id)}

    # Stereo converted & features extracted
    good = records["good_telugu.wav"]
    assert good["is_valid"] is True
    assert good["channels"] == 2
    assert good["sample_rate"] == 22050
    assert good["rms_energy"] > 0.05
    assert good["zcr"] > 0
    assert good["spectral_centroid"] > 0
    assert len(good["mfcc_summary"]) == 13
    assert good["quality_score"] >= 75
    assert good["quality_category"] == "Good"
    assert good["language"] == "Telugu"

    # Duplicate flagged
    assert records["good_telugu_copy.wav"]["is_duplicate"] is True

    # Very short & silent penalized
    assert records["short.wav"]["quality_score"] < good["quality_score"]
    assert any("Very Short" in i for i in records["short.wav"]["quality_issues"])
    assert records["silent.wav"]["quality_score"] < 45
    assert any("Silent" in i for i in records["silent.wav"]["quality_issues"])

    # Clipped + missing metadata (must stay Unknown, never guessed!)
    clipped = records["clipped.wav"]
    assert clipped["language"] == "Unknown"
    assert clipped["speaker_id"] == "Unknown"
    assert clipped["metadata_status"] == "Missing"
    assert clipped["clipping_ratio"] > 0.01
    assert any("Clipping" in i for i in clipped["quality_issues"])
    assert any("Metadata" in i for i in clipped["quality_issues"])

    # FLAC supported
    assert records["tamil_sample.flac"]["is_valid"] is True
    assert records["tamil_sample.flac"]["language"] == "Tamil"

    # Corrupted & unsupported formats safely marked Invalid
    assert records["corrupt.wav"]["is_valid"] is False
    assert records["corrupt.wav"]["quality_category"] == "Invalid"
    assert records["notes.txt"]["is_valid"] is False
