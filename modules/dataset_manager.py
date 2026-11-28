"""
Dataset upload and management module for SpeechSet.
Handles multi-file audio ingestion, CSV metadata validation, language normalization
(strictly metadata-based, never guessed), duplicate detection, and safe file storage.
"""
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from werkzeug.utils import secure_filename

from config import Config
from modules.audio_preprocessing import preprocess_audio_file
from modules.audio_quality import assess_audio_quality
from modules.database import DatabaseManager
from modules.feature_extraction import extract_audio_features


LANGUAGE_CANONICAL_MAP = {
    "te": "Telugu",
    "tel": "Telugu",
    "telugu": "Telugu",
    "en": "English",
    "eng": "English",
    "english": "English",
    "ta": "Tamil",
    "tam": "Tamil",
    "tamil": "Tamil",
    "hi": "Hindi",
    "hin": "Hindi",
    "hindi": "Hindi",
}


def normalize_language_label(raw_value: Any) -> str:
    """
    Normalize a language label from metadata.
    Never guesses or infers language when metadata is missing or empty.
    """
    if raw_value is None:
        return "Unknown"
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a", "unknown"}:
        return "Unknown"
    lowered = text.lower()
    if lowered in LANGUAGE_CANONICAL_MAP:
        return LANGUAGE_CANONICAL_MAP[lowered]
    return text.title()


def normalize_speaker_label(raw_value: Any) -> str:
    """Normalize a speaker ID from metadata."""
    if raw_value is None:
        return "Unknown"
    text = str(raw_value).strip()
    if not text or text.lower() in {"nan", "none", "null", "na", "n/a", "unknown"}:
        return "Unknown"
    return text


def compute_metadata_status(speaker_id: str, language: str) -> str:
    """Classify metadata completeness based on speaker_id and language availability."""
    has_speaker = bool(speaker_id and speaker_id != "Unknown")
    has_lang = bool(language and language != "Unknown")
    if has_speaker and has_lang:
        return "Complete"
    if has_speaker or has_lang:
        return "Incomplete"
    return "Missing"


def parse_metadata_csv(csv_path: str) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    """
    Parse a CSV metadata file into a lookup dictionary keyed by lowercase filename/basename.
    Returns (metadata_map, warnings).
    """
    warnings: List[str] = []
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except Exception as exc:
        return {}, [f"Failed to read metadata CSV: {exc}"]

    if df.empty:
        return {}, ["Uploaded metadata CSV is empty."]

    # Clean column names
    df.columns = [str(c).strip().lower() for c in df.columns]

    filename_col = next(
        (c for c in ["filename", "file_name", "file", "audio_file", "audio", "path"] if c in df.columns),
        None,
    )
    if filename_col is None:
        return {}, [
            "Metadata CSV must contain a filename column (e.g., 'filename', 'file', or 'audio_file')."
        ]

    speaker_col = next(
        (c for c in ["speaker_id", "speaker", "spk_id", "speaker_name"] if c in df.columns),
        None,
    )
    lang_col = next(
        (c for c in ["language", "lang", "locale"] if c in df.columns),
        None,
    )
    transcript_col = next(
        (c for c in ["transcript", "text", "sentence", "transcription"] if c in df.columns),
        None,
    )

    if speaker_col is None:
        warnings.append("CSV has no speaker column ('speaker_id'/'speaker'); speakers marked Unknown.")
    if lang_col is None:
        warnings.append("CSV has no language column ('language'/'lang'); languages marked Unknown.")

    metadata_map: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        raw_name = str(row.get(filename_col, "")).strip()
        if not raw_name:
            continue
        base_name = os.path.basename(raw_name.replace("\\", "/")).lower()
        speaker = normalize_speaker_label(row.get(speaker_col)) if speaker_col else "Unknown"
        language = normalize_language_label(row.get(lang_col)) if lang_col else "Unknown"
        transcript = str(row.get(transcript_col, "")).strip() if transcript_col else ""

        entry = {
            "speaker_id": speaker,
            "language": language,
            "transcript": transcript,
            "metadata_status": compute_metadata_status(speaker, language),
        }
        metadata_map[raw_name.lower()] = entry
        metadata_map[base_name] = entry

    return metadata_map, warnings


class DatasetManager:
    """Coordinates dataset creation, audio ingestion, metadata matching, and analysis."""

    def __init__(self, db: Optional[DatabaseManager] = None):
        self.db = db or DatabaseManager()

    def _dataset_upload_dir(self, dataset_id: int) -> str:
        path = os.path.join(Config.UPLOAD_DIR, f"dataset_{dataset_id}")
        os.makedirs(path, exist_ok=True)
        return path

    def _dataset_processed_dir(self, dataset_id: int) -> str:
        path = os.path.join(Config.PROCESSED_DIR, f"dataset_{dataset_id}")
        os.makedirs(path, exist_ok=True)
        return path

    def ingest_files(
        self,
        dataset_id: int,
        uploaded_audio_files: List[Any],
        metadata_csv_file: Optional[Any] = None,
        normalize_audio: bool = True,
    ) -> Dict[str, Any]:
        """
        Save uploaded audio files safely, validate formats, match CSV metadata,
        preprocess audio, detect duplicates, extract features, and score quality.
        """
        dataset = self.db.get_dataset(dataset_id)
        if not dataset:
            raise ValueError(f"Dataset ID {dataset_id} does not exist.")

        upload_dir = self._dataset_upload_dir(dataset_id)
        processed_dir = self._dataset_processed_dir(dataset_id)

        warnings: List[str] = []
        metadata_map: Dict[str, Dict[str, str]] = {}

        if metadata_csv_file and getattr(metadata_csv_file, "filename", ""):
            csv_safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(metadata_csv_file.filename)}"
            csv_path = os.path.join(upload_dir, csv_safe_name)
            metadata_csv_file.save(csv_path)
            metadata_map, csv_warnings = parse_metadata_csv(csv_path)
            warnings.extend(csv_warnings)
            self.db.log_history(
                dataset_id,
                "METADATA_UPLOADED",
                f"Parsed metadata CSV '{metadata_csv_file.filename}' ({len(metadata_map)} entries)",
            )

        # Build existing hash/fingerprint lookups for duplicate detection within this dataset
        existing_files = self.db.get_audio_files(dataset_id)
        hash_to_id: Dict[str, int] = {}
        fp_to_id: Dict[str, int] = {}
        for item in existing_files:
            if item.get("file_hash") and not item.get("is_duplicate"):
                hash_to_id.setdefault(item["file_hash"], item["id"])
            if item.get("audio_fingerprint") and not item.get("is_duplicate"):
                fp_to_id.setdefault(item["audio_fingerprint"], item["id"])

        processed_records: List[Dict[str, Any]] = []
        skipped_empty = 0

        for file_storage in uploaded_audio_files:
            orig_name = getattr(file_storage, "filename", "") or ""
            orig_name = os.path.basename(orig_name.replace("\\", "/")).strip()
            if not orig_name:
                skipped_empty += 1
                continue

            ext = os.path.splitext(orig_name)[1].lower()
            safe_base = secure_filename(orig_name) or f"audio{ext}"
            unique_prefix = uuid.uuid4().hex[:8]
            stored_filename = f"{unique_prefix}_{safe_base}"
            stored_path = os.path.join(upload_dir, stored_filename)
            file_storage.save(stored_path)
            file_size = os.path.getsize(stored_path)

            # Match metadata by exact or basename
            meta = metadata_map.get(orig_name.lower()) or metadata_map.get(safe_base.lower())
            if meta:
                speaker_id = meta["speaker_id"]
                language = meta["language"]
                transcript = meta["transcript"]
                metadata_status = meta["metadata_status"]
            else:
                speaker_id = "Unknown"
                language = "Unknown"
                transcript = ""
                metadata_status = "Missing"

            # Check extension validity
            if ext not in Config.SUPPORTED_AUDIO_EXTENSIONS:
                record = {
                    "dataset_id": dataset_id,
                    "original_filename": orig_name,
                    "stored_filename": stored_filename,
                    "file_path": stored_path,
                    "file_size_bytes": file_size,
                    "speaker_id": speaker_id,
                    "language": language,
                    "transcript": transcript,
                    "metadata_status": metadata_status,
                    "is_valid": False,
                    "validation_error": f"Unsupported file format '{ext or 'none'}'. Supported: {sorted(Config.SUPPORTED_AUDIO_EXTENSIONS)}",
                }
                quality = assess_audio_quality(record)
                record.update(quality)
                new_id = self.db.insert_audio_file(record)
                record["id"] = new_id
                processed_records.append(record)
                continue

            # Preprocess audio
            proc_wav_name = f"{unique_prefix}_{os.path.splitext(safe_base)[0]}.wav"
            proc_wav_path = os.path.join(processed_dir, proc_wav_name)
            prep = preprocess_audio_file(
                stored_path,
                processed_output_path=proc_wav_path,
                target_sr=Config.TARGET_SAMPLE_RATE,
                normalize=normalize_audio,
            )

            # Duplicate check
            is_duplicate = False
            duplicate_of_id = None
            duplicate_reason = ""
            f_hash = prep.get("file_hash", "")
            fp = prep.get("audio_fingerprint", "")

            if f_hash and f_hash in hash_to_id:
                is_duplicate = True
                duplicate_of_id = hash_to_id[f_hash]
                duplicate_reason = "Exact SHA-256 file match"
            elif fp and fp in fp_to_id:
                is_duplicate = True
                duplicate_of_id = fp_to_id[fp]
                duplicate_reason = "Matching audio waveform fingerprint"

            # Feature extraction
            if prep["is_valid"]:
                features = extract_audio_features(
                    prep["waveform_raw_mono"],
                    duration_sec=prep["duration_sec"],
                    orig_sample_rate=prep["sample_rate"],
                    analysis_sr=prep["target_sr"],
                )
            else:
                features = {
                    "rms_energy": 0.0,
                    "zcr": 0.0,
                    "spectral_centroid": 0.0,
                    "peak_amplitude": 0.0,
                    "mfcc_summary": [],
                    "clipping_ratio": 0.0,
                    "active_speech_ratio": 0.0,
                    "estimated_snr_db": 0.0,
                }

            record = {
                "dataset_id": dataset_id,
                "original_filename": orig_name,
                "stored_filename": stored_filename,
                "file_path": stored_path,
                "processed_path": prep.get("processed_path", ""),
                "file_size_bytes": file_size,
                "file_hash": f_hash,
                "audio_fingerprint": fp,
                "is_duplicate": is_duplicate,
                "duplicate_of_id": duplicate_of_id,
                "duplicate_reason": duplicate_reason,
                "speaker_id": speaker_id,
                "language": language,
                "transcript": transcript,
                "metadata_status": metadata_status,
                "is_valid": prep["is_valid"],
                "validation_error": prep.get("validation_error", ""),
                "duration_sec": prep.get("duration_sec", 0.0),
                "sample_rate": prep.get("sample_rate", 0),
                "channels": prep.get("channels", 0),
                **features,
            }

            quality = assess_audio_quality(record)
            record.update(quality)

            new_id = self.db.insert_audio_file(record)
            record["id"] = new_id
            processed_records.append(record)

            if not is_duplicate:
                if f_hash:
                    hash_to_id.setdefault(f_hash, new_id)
                if fp and prep["is_valid"]:
                    fp_to_id.setdefault(fp, new_id)

        stats = self.db.update_dataset_stats(dataset_id)
        self.db.log_history(
            dataset_id,
            "AUDIO_INGESTED",
            f"Ingested {len(processed_records)} audio files (skipped {skipped_empty} empty inputs)",
            stats,
        )

        return {
            "dataset_id": dataset_id,
            "ingested_count": len(processed_records),
            "skipped_empty": skipped_empty,
            "warnings": warnings,
            "stats": stats,
        }

    def apply_metadata_csv_to_dataset(self, dataset_id: int, csv_path: str) -> Dict[str, Any]:
        """Apply/update metadata from a CSV file onto existing files in a dataset."""
        metadata_map, warnings = parse_metadata_csv(csv_path)
        if not metadata_map:
            return {"updated_count": 0, "warnings": warnings}

        files = self.db.get_audio_files(dataset_id)
        updated = 0
        for rec in files:
            orig = rec["original_filename"].lower()
            base = os.path.basename(orig)
            meta = metadata_map.get(orig) or metadata_map.get(base)
            if not meta:
                continue
            self.db.update_audio_metadata(
                rec["id"],
                meta["speaker_id"],
                meta["language"],
                meta["transcript"],
                meta["metadata_status"],
            )
            rec_updated = dict(rec)
            rec_updated.update(meta)
            quality = assess_audio_quality(rec_updated)
            self.db.update_audio_quality(
                rec["id"],
                quality["quality_score"],
                quality["quality_category"],
                quality["quality_issues"],
                quality["quality_breakdown"],
            )
            updated += 1

        stats = self.db.update_dataset_stats(dataset_id)
        self.db.log_history(
            dataset_id,
            "METADATA_UPDATED",
            f"Updated metadata for {updated} recordings from CSV",
            stats,
        )
        return {"updated_count": updated, "warnings": warnings, "stats": stats}
