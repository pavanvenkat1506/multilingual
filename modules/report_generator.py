"""
Export and report generation module for SpeechSet.
Generates CSV datasets, quality reports, selection comparison reports,
ZIP archives of selected audio recordings, and comprehensive text/JSON summaries.
"""
import json
import os
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from config import Config
from modules.database import DatabaseManager
from modules.dataset_valuation import compute_dataset_overview


def _reports_dir(dataset_id: int) -> str:
    path = os.path.join(Config.REPORTS_DIR, f"dataset_{dataset_id}")
    os.makedirs(path, exist_ok=True)
    return path


def export_dataset_analysis_csv(dataset_id: int, db: Optional[DatabaseManager] = None) -> str:
    """Export complete per-recording metadata, features, and quality scores as CSV."""
    db = db or DatabaseManager()
    records = db.get_audio_files(dataset_id)
    rows = []
    for r in records:
        rows.append(
            {
                "id": r["id"],
                "original_filename": r["original_filename"],
                "speaker_id": r["speaker_id"],
                "language": r["language"],
                "metadata_status": r["metadata_status"],
                "transcript": r["transcript"],
                "is_valid": r["is_valid"],
                "validation_error": r["validation_error"],
                "is_duplicate": r["is_duplicate"],
                "duplicate_reason": r["duplicate_reason"],
                "duration_sec": r["duration_sec"],
                "sample_rate": r["sample_rate"],
                "channels": r["channels"],
                "rms_energy": r["rms_energy"],
                "zcr": r["zcr"],
                "spectral_centroid": r["spectral_centroid"],
                "peak_amplitude": r["peak_amplitude"],
                "clipping_ratio": r["clipping_ratio"],
                "active_speech_ratio": r["active_speech_ratio"],
                "estimated_snr_db": r["estimated_snr_db"],
                "quality_score": r["quality_score"],
                "quality_category": r["quality_category"],
                "quality_issues": "; ".join(r.get("quality_issues", [])),
                "has_embedding": r["has_embedding"],
            }
        )
    out_path = os.path.join(_reports_dir(dataset_id), f"dataset_{dataset_id}_full_analysis.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def export_quality_report_csv(dataset_id: int, db: Optional[DatabaseManager] = None) -> str:
    """Export audio quality scores, categories, and transparent scoring breakdown as CSV."""
    db = db or DatabaseManager()
    records = db.get_audio_files(dataset_id)
    rows = []
    for r in records:
        bd = r.get("quality_breakdown", {})
        rows.append(
            {
                "id": r["id"],
                "original_filename": r["original_filename"],
                "speaker_id": r["speaker_id"],
                "language": r["language"],
                "quality_score": r["quality_score"],
                "quality_category": r["quality_category"],
                "duration_pts": bd.get("duration_pts", 0),
                "speech_activity_pts": bd.get("speech_activity_pts", 0),
                "volume_pts": bd.get("volume_pts", 0),
                "clipping_pts": bd.get("clipping_pts", 0),
                "noise_snr_pts": bd.get("noise_snr_pts", 0),
                "metadata_penalty": bd.get("metadata_penalty", 0),
                "quality_issues": "; ".join(r.get("quality_issues", [])),
                "is_valid": r["is_valid"],
                "is_duplicate": r["is_duplicate"],
            }
        )
    out_path = os.path.join(_reports_dir(dataset_id), f"dataset_{dataset_id}_quality_report.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def export_selected_metadata_csv(
    dataset_id: int,
    run_id: Optional[int] = None,
    db: Optional[DatabaseManager] = None,
) -> str:
    """Export metadata CSV for the selected recordings of a given (or latest) selection run."""
    db = db or DatabaseManager()
    runs = db.get_selection_runs(dataset_id)
    if not runs:
        raise ValueError("No selection runs found for this dataset.")

    target_run = next((r for r in runs if r["id"] == run_id), runs[0]) if run_id else runs[0]
    selected_set = set(target_run["selected_ids"])
    records = [r for r in db.get_audio_files(dataset_id) if r["id"] in selected_set]

    rows = [
        {
            "id": r["id"],
            "original_filename": r["original_filename"],
            "speaker_id": r["speaker_id"],
            "language": r["language"],
            "transcript": r["transcript"],
            "duration_sec": r["duration_sec"],
            "sample_rate": r["sample_rate"],
            "quality_score": r["quality_score"],
            "quality_category": r["quality_category"],
            "selection_method": target_run["method"],
        }
        for r in records
    ]
    out_path = os.path.join(
        _reports_dir(dataset_id),
        f"dataset_{dataset_id}_selected_{target_run['method']}_run{target_run['id']}.csv",
    )
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def export_comparison_report_csv(dataset_id: int, db: Optional[DatabaseManager] = None) -> str:
    """Export side-by-side comparison metrics across latest runs of each selection method."""
    db = db or DatabaseManager()
    latest = db.get_latest_selection_by_method(dataset_id)
    if not latest:
        raise ValueError("No selection runs available to export comparison report.")

    rows = []
    for method in ["random", "balanced_speaker", "quality", "diversity"]:
        if method not in latest:
            continue
        run = latest[method]
        m = run["metrics"]
        rows.append(
            {
                "run_id": run["id"],
                "method": m.get("method_label", method),
                "total_samples": m.get("total_samples", 0),
                "selected_samples": m.get("selected_samples", 0),
                "selection_ratio_pct": m.get("selection_ratio_pct", 0.0),
                "total_unique_speakers": m.get("total_unique_speakers", 0),
                "selected_unique_speakers": m.get("selected_unique_speakers", 0),
                "speaker_coverage_pct": m.get("speaker_coverage_pct", 0.0),
                "average_quality_score": m.get("average_quality_score", 0.0),
                "selected_duration_sec": m.get("selected_duration_sec", 0.0),
                "mean_cosine_distance": m.get("mean_cosine_distance"),
                "mean_cosine_similarity": m.get("mean_cosine_similarity"),
                "language_distribution": json.dumps(m.get("language_distribution", {})),
                "created_at": run["created_at"],
            }
        )

    out_path = os.path.join(_reports_dir(dataset_id), f"dataset_{dataset_id}_comparison_report.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def export_selected_audio_zip(
    dataset_id: int,
    run_id: Optional[int] = None,
    use_processed: bool = False,
    db: Optional[DatabaseManager] = None,
) -> str:
    """Package selected audio files and their metadata CSV into a downloadable ZIP archive."""
    db = db or DatabaseManager()
    runs = db.get_selection_runs(dataset_id)
    if not runs:
        raise ValueError("No selection runs found for this dataset.")

    target_run = next((r for r in runs if r["id"] == run_id), runs[0]) if run_id else runs[0]
    selected_set = set(target_run["selected_ids"])
    records = [r for r in db.get_audio_files(dataset_id) if r["id"] in selected_set]

    csv_path = export_selected_metadata_csv(dataset_id, run_id=target_run["id"], db=db)
    zip_path = os.path.join(
        _reports_dir(dataset_id),
        f"dataset_{dataset_id}_selected_{target_run['method']}_run{target_run['id']}.zip",
    )

    used_names = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="selected_metadata.csv")
        for rec in records:
            src = (
                rec["processed_path"]
                if use_processed and rec.get("processed_path") and os.path.exists(rec["processed_path"])
                else rec["file_path"]
            )
            if not src or not os.path.exists(src):
                continue
            arc_name = rec["original_filename"]
            if arc_name in used_names:
                arc_name = f"{rec['id']}_{arc_name}"
            used_names.add(arc_name)
            zf.write(src, arcname=os.path.join("audio", arc_name))

    return zip_path


def generate_summary_report(dataset_id: int, db: Optional[DatabaseManager] = None) -> Dict[str, Any]:
    """Generate a structured summary report and save a Markdown summary file."""
    db = db or DatabaseManager()
    dataset = db.get_dataset(dataset_id)
    if not dataset:
        raise ValueError(f"Dataset ID {dataset_id} does not exist.")

    records = db.get_audio_files(dataset_id)
    overview = compute_dataset_overview(records)
    latest_runs = db.get_latest_selection_by_method(dataset_id)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        f"# SpeechSet Dataset Valuation Report: {dataset['name']}",
        f"Generated: {generated_at}",
        "",
        "## 1. Dataset Overview",
        f"- Total Uploaded Recordings: {overview['total_samples']}",
        f"- Valid Audio Recordings: {overview['valid_samples']}",
        f"- Invalid / Corrupted Recordings: {overview['invalid_samples']}",
        f"- Duplicate Recordings: {overview['duplicate_samples']}",
        f"- Missing / Incomplete Metadata: {overview['missing_metadata_samples']}",
        f"- Total Unique Speakers (known): {overview['total_unique_speakers']}",
        f"- Total Valid Duration: {overview['total_duration_sec']} seconds",
        f"- Average Heuristic Quality Score: {overview['average_quality_score']} / 100",
        "",
        "## 2. Language Distribution",
    ]
    for lang, count in sorted(overview["language_distribution"].items()):
        lines.append(f"- {lang}: {count}")

    lines.append("")
    lines.append("## 3. Quality Category Distribution")
    for cat, count in sorted(overview["quality_distribution"].items()):
        lines.append(f"- {cat}: {count}")

    lines.append("")
    lines.append("## 4. Speech Embeddings")
    if dataset.get("embeddings_model"):
        lines.append(f"- Model: {dataset['embeddings_model']}")
        lines.append(f"- Embedding Dimension: {dataset['embeddings_dim']}")
    else:
        lines.append("- Wav2Vec2 XLS-R embeddings have not been extracted yet for this dataset.")

    lines.append("")
    lines.append("## 5. Selection Method Comparison (Latest Runs)")
    if not latest_runs:
        lines.append("- No selection runs executed yet.")
    else:
        for method in ["random", "balanced_speaker", "quality", "diversity"]:
            if method in latest_runs:
                m = latest_runs[method]["metrics"]
                lines.append(
                    f"- **{m['method_label']}**: Selected {m['selected_samples']}/{m['total_samples']} "
                    f"({m['selection_ratio_pct']}%), Speaker Coverage {m['selected_unique_speakers']}/"
                    f"{m['total_unique_speakers']} ({m['speaker_coverage_pct']}%), "
                    f"Avg Quality {m['average_quality_score']}, Duration {m['selected_duration_sec']}s, "
                    f"Mean Cosine Distance {m.get('mean_cosine_distance', 'N/A')}"
                )

    lines.extend(
        [
            "",
            "---",
            "*Note: Quality scores are signal-level heuristic metrics (0–100) and do not represent "
            "transcript accuracy or human-perceived MOS quality.*",
        ]
    )

    md_text = "\n".join(lines)
    out_path = os.path.join(_reports_dir(dataset_id), f"dataset_{dataset_id}_summary_report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    return {
        "dataset": dataset,
        "overview": overview,
        "latest_runs": latest_runs,
        "markdown_report": md_text,
        "report_path": out_path,
        "generated_at": generated_at,
    }
