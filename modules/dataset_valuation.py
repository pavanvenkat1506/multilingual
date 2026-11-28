"""
Dataset valuation and method comparison module for SpeechSet.
Implements the exact valuation formulas:
- Speaker Coverage (%) = (Selected Unique Speakers / Total Unique Speakers) * 100
- Selection Ratio (%) = (Selected Samples / Total Samples) * 100
- Average Quality Score, Total Selected Duration, Language Distribution,
  Duplicate & Invalid counts, and Embedding Diversity comparison.
"""
from collections import Counter
from typing import Any, Dict, List, Optional

from config import Config
from modules.database import DatabaseManager
from modules.diversity_analysis import summarize_embedding_diversity
from modules.sample_selection import SELECTION_METHODS, run_selection_method
from modules.speech_embeddings import load_dataset_embeddings


def _unique_named_speakers(records: List[Dict[str, Any]]) -> set:
    """Return unique known speaker IDs (excluding missing/'Unknown')."""
    return {
        str(r["speaker_id"]).strip()
        for r in records
        if r.get("speaker_id") and str(r["speaker_id"]).strip() != "Unknown"
    }


def compute_dataset_overview(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute baseline dataset-level statistics across all uploaded recordings."""
    total_samples = len(records)
    valid_records = [r for r in records if r.get("is_valid")]
    invalid_records = [r for r in records if not r.get("is_valid")]
    duplicate_records = [r for r in records if r.get("is_duplicate")]
    missing_meta = [r for r in records if r.get("metadata_status") != "Complete"]

    unique_speakers = _unique_named_speakers(valid_records or records)
    total_duration = sum(float(r.get("duration_sec", 0.0)) for r in valid_records)
    avg_quality = (
        sum(float(r.get("quality_score", 0.0)) for r in valid_records) / len(valid_records)
        if valid_records
        else 0.0
    )

    lang_counts = dict(Counter(r.get("language") or "Unknown" for r in records))
    speaker_counts = dict(Counter(r.get("speaker_id") or "Unknown" for r in records))
    quality_cat_counts = dict(Counter(r.get("quality_category") or "Pending" for r in records))

    return {
        "total_samples": total_samples,
        "valid_samples": len(valid_records),
        "invalid_samples": len(invalid_records),
        "duplicate_samples": len(duplicate_records),
        "missing_metadata_samples": len(missing_meta),
        "total_unique_speakers": len(unique_speakers),
        "total_duration_sec": round(total_duration, 2),
        "average_quality_score": round(avg_quality, 2),
        "language_distribution": lang_counts,
        "speaker_distribution": speaker_counts,
        "quality_distribution": quality_cat_counts,
    }


def compute_selection_valuation(
    all_records: List[Dict[str, Any]],
    selected_records: List[Dict[str, Any]],
    method: str,
    diversity_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a selected subset against the full dataset using exact valuation formulas.
    """
    total_samples = len(all_records)
    selected_samples = len(selected_records)

    total_unique_speakers = len(_unique_named_speakers(all_records))
    selected_unique_speakers = len(_unique_named_speakers(selected_records))

    # Formula 1: Selection Ratio (%) = (Selected Samples / Total Samples) * 100
    selection_ratio_pct = (
        (selected_samples / total_samples) * 100.0 if total_samples > 0 else 0.0
    )

    # Formula 2: Speaker Coverage (%) = (Selected Unique Speakers / Total Unique Speakers) * 100
    speaker_coverage_pct = (
        (selected_unique_speakers / total_unique_speakers) * 100.0
        if total_unique_speakers > 0
        else 0.0
    )

    avg_quality = (
        sum(float(r.get("quality_score", 0.0)) for r in selected_records) / selected_samples
        if selected_samples > 0
        else 0.0
    )
    selected_duration = sum(float(r.get("duration_sec", 0.0)) for r in selected_records)
    lang_dist = dict(Counter(r.get("language") or "Unknown" for r in selected_records))
    speaker_dist = dict(Counter(r.get("speaker_id") or "Unknown" for r in selected_records))

    invalid_count = sum(1 for r in all_records if not r.get("is_valid"))
    duplicate_count = sum(1 for r in all_records if r.get("is_duplicate"))

    return {
        "method": method,
        "method_label": SELECTION_METHODS.get(method, {}).get("label", method),
        "total_samples": total_samples,
        "selected_samples": selected_samples,
        "selection_ratio_pct": round(selection_ratio_pct, 2),
        "total_unique_speakers": total_unique_speakers,
        "selected_unique_speakers": selected_unique_speakers,
        "speaker_coverage_pct": round(speaker_coverage_pct, 2),
        "average_quality_score": round(avg_quality, 2),
        "selected_duration_sec": round(selected_duration, 2),
        "language_distribution": lang_dist,
        "speaker_distribution": speaker_dist,
        "duplicate_count": duplicate_count,
        "invalid_count": invalid_count,
        "mean_cosine_distance": (
            diversity_stats.get("mean_cosine_distance") if diversity_stats else None
        ),
        "mean_cosine_similarity": (
            diversity_stats.get("mean_cosine_similarity") if diversity_stats else None
        ),
    }


def compare_all_methods(
    dataset_id: int,
    target_count: int,
    db: Optional[DatabaseManager] = None,
    seed: int = Config.DEFAULT_RANDOM_SEED,
    min_quality: float = Config.DEFAULT_QUALITY_SELECTION_THRESHOLD,
    exclude_duplicates: bool = True,
) -> Dict[str, Any]:
    """
    Execute all available selection methods with the same target count and compare metrics.
    If XLS-R embeddings are not yet extracted, diversity method is reported as unavailable
    rather than crashing the remaining three methods.
    """
    db = db or DatabaseManager()
    all_records = db.get_audio_files(dataset_id)
    overview = compute_dataset_overview(all_records)
    embeddings, id_to_row = load_dataset_embeddings(dataset_id, db=db)

    comparisons: List[Dict[str, Any]] = []
    errors: Dict[str, str] = {}

    for method in ["random", "balanced_speaker", "quality", "diversity"]:
        try:
            res = run_selection_method(
                dataset_id=dataset_id,
                method=method,
                target_count=target_count,
                db=db,
                seed=seed,
                min_quality=min_quality,
                exclude_duplicates=exclude_duplicates,
                save_run=True,
            )
            comparisons.append(res["metrics"])
        except Exception as exc:
            errors[method] = str(exc)

    baseline_diversity = None
    if embeddings is not None and len(id_to_row) >= 2:
        baseline_diversity = summarize_embedding_diversity(embeddings)

    return {
        "dataset_id": dataset_id,
        "overview": overview,
        "baseline_diversity": baseline_diversity,
        "comparisons": comparisons,
        "errors": errors,
    }
