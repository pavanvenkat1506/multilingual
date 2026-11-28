"""
Intelligent speech sample selection module for SpeechSet.
Implements four documented selection strategies:
1. Random Selection (seeded for reproducibility)
2. Balanced-Speaker Selection (round-robin speaker quota balancing)
3. Quality-Based Selection (configurable heuristic quality threshold + ranking)
4. Diversity-Based Selection (Greedy Farthest-Point Sampling using XLS-R cosine distance)
"""
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from config import Config
from modules.database import DatabaseManager
from modules.diversity_analysis import (
    compute_cosine_distance_matrix,
    summarize_embedding_diversity,
)
from modules.speech_embeddings import load_dataset_embeddings


SELECTION_METHODS = {
    "random": {
        "label": "Random Selection",
        "strategy": "Uniform random sampling without replacement using a fixed random seed.",
    },
    "balanced_speaker": {
        "label": "Balanced-Speaker Selection",
        "strategy": "Round-robin speaker-quota selection prioritizing even speaker representation.",
    },
    "quality": {
        "label": "Quality-Based Selection",
        "strategy": "Threshold filtering and top-K ranking by heuristic audio quality score.",
    },
    "diversity": {
        "label": "Diversity-Based Selection (XLS-R)",
        "strategy": "Greedy Max-Min Cosine Distance (Farthest-Point Sampling) over Wav2Vec2 XLS-R embeddings.",
    },
}


def _filter_candidates(
    records: List[Dict[str, Any]], exclude_duplicates: bool = True
) -> List[Dict[str, Any]]:
    candidates = [r for r in records if r.get("is_valid")]
    if exclude_duplicates:
        candidates = [r for r in candidates if not r.get("is_duplicate")]
    return candidates


def select_random(
    candidates: List[Dict[str, Any]], target_count: int, seed: int = Config.DEFAULT_RANDOM_SEED
) -> List[Dict[str, Any]]:
    """Randomly select up to target_count candidates using a reproducible RNG seed."""
    if not candidates or target_count <= 0:
        return []
    k = min(target_count, len(candidates))
    rng = random.Random(int(seed))
    ordered = sorted(candidates, key=lambda r: r["id"])
    return rng.sample(ordered, k)


def select_balanced_speaker(
    candidates: List[Dict[str, Any]], target_count: int, max_per_speaker: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Select recordings via round-robin across speakers so no single speaker dominates.
    Within each speaker, higher-quality recordings are prioritized deterministically.
    Named speakers are cycled first before 'Unknown' speaker recordings if any remain.
    """
    if not candidates or target_count <= 0:
        return []

    by_speaker: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in candidates:
        spk = rec.get("speaker_id") or "Unknown"
        by_speaker[spk].append(rec)

    for spk in by_speaker:
        by_speaker[spk].sort(key=lambda r: (-float(r.get("quality_score", 0.0)), r["id"]))

    named_speakers = sorted(s for s in by_speaker if s != "Unknown")
    speaker_order = named_speakers + (["Unknown"] if "Unknown" in by_speaker else [])

    selected: List[Dict[str, Any]] = []
    per_speaker_count: Dict[str, int] = defaultdict(int)
    idx_map: Dict[str, int] = {s: 0 for s in speaker_order}

    k = min(target_count, len(candidates))
    while len(selected) < k:
        made_progress = False
        for spk in speaker_order:
            if len(selected) >= k:
                break
            if max_per_speaker is not None and per_speaker_count[spk] >= max_per_speaker:
                continue
            pos = idx_map[spk]
            pool = by_speaker[spk]
            if pos < len(pool):
                selected.append(pool[pos])
                idx_map[spk] = pos + 1
                per_speaker_count[spk] += 1
                made_progress = True
        if not made_progress:
            break

    return selected


def select_quality_based(
    candidates: List[Dict[str, Any]],
    target_count: int,
    min_quality: float = Config.DEFAULT_QUALITY_SELECTION_THRESHOLD,
) -> List[Dict[str, Any]]:
    """
    Filter candidates meeting min_quality threshold and select the top target_count
    sorted by quality_score descending.
    """
    if not candidates or target_count <= 0:
        return []

    eligible = [
        r for r in candidates if float(r.get("quality_score", 0.0)) >= float(min_quality)
    ]
    eligible.sort(key=lambda r: (-float(r.get("quality_score", 0.0)), r["id"]))
    return eligible[:target_count]


def select_diversity_based(
    candidates: List[Dict[str, Any]],
    target_count: int,
    embeddings: np.ndarray,
    id_to_row: Dict[int, int],
) -> List[Dict[str, Any]]:
    """
    Greedy Max-Min Cosine Distance Selection (Farthest-Point Sampling) using XLS-R embeddings.
    1. Start with the candidate having the largest mean cosine distance to all other candidates
       (ties broken deterministically by quality score and ID).
    2. At each subsequent step, pick the unselected candidate maximizing:
       min_{s in Selected} (1 - CosineSimilarity(candidate, s)).
    """
    if not candidates or target_count <= 0:
        return []

    embedded_candidates = [r for r in candidates if r["id"] in id_to_row]
    if not embedded_candidates:
        return []

    k = min(target_count, len(embedded_candidates))
    rows = [id_to_row[r["id"]] for r in embedded_candidates]
    sub_emb = embeddings[rows]
    dist_matrix = compute_cosine_distance_matrix(sub_emb)

    n = len(embedded_candidates)
    if n == 1 or k == 1:
        # Pick highest quality candidate if only 1 requested
        best_idx = max(
            range(n),
            key=lambda i: (float(embedded_candidates[i].get("quality_score", 0.0)), -embedded_candidates[i]["id"]),
        )
        return [embedded_candidates[best_idx]]

    # Initial seed: candidate with highest average cosine distance to all other candidates
    mean_dists = dist_matrix.mean(axis=1)
    first_idx = max(
        range(n),
        key=lambda i: (
            round(float(mean_dists[i]), 6),
            float(embedded_candidates[i].get("quality_score", 0.0)),
            -embedded_candidates[i]["id"],
        ),
    )

    selected_indices: List[int] = [first_idx]
    selected_set = {first_idx}
    # Track min distance from each candidate to the currently selected set
    min_dist_to_selected = dist_matrix[:, first_idx].copy()

    while len(selected_indices) < k:
        best_next = -1
        best_score = -1.0
        for i in range(n):
            if i in selected_set:
                continue
            d = float(min_dist_to_selected[i])
            if d > best_score:
                best_score = d
                best_next = i
        if best_next == -1:
            break
        selected_indices.append(best_next)
        selected_set.add(best_next)
        min_dist_to_selected = np.minimum(min_dist_to_selected, dist_matrix[:, best_next])

    return [embedded_candidates[i] for i in selected_indices]


def run_selection_method(
    dataset_id: int,
    method: str,
    target_count: int,
    db: Optional[DatabaseManager] = None,
    seed: int = Config.DEFAULT_RANDOM_SEED,
    min_quality: float = Config.DEFAULT_QUALITY_SELECTION_THRESHOLD,
    max_per_speaker: Optional[int] = None,
    exclude_duplicates: bool = True,
    save_run: bool = True,
) -> Dict[str, Any]:
    """
    Execute a selection strategy on a dataset, compute valuation metrics,
    and optionally persist the selection run in SQLite.
    """
    from modules.dataset_valuation import compute_selection_valuation

    db = db or DatabaseManager()
    if method not in SELECTION_METHODS:
        raise ValueError(f"Unsupported selection method '{method}'. Choose from {list(SELECTION_METHODS.keys())}")

    all_records = db.get_audio_files(dataset_id)
    if not all_records:
        raise ValueError("Dataset has no audio recordings.")

    candidates = _filter_candidates(all_records, exclude_duplicates=exclude_duplicates)
    if not candidates:
        raise ValueError("No valid candidate recordings available for selection.")

    target_count = max(1, int(target_count))
    embeddings, id_to_row = load_dataset_embeddings(dataset_id, db=db)

    warning = ""
    if method == "random":
        selected = select_random(candidates, target_count=target_count, seed=seed)
        params = {"seed": int(seed), "exclude_duplicates": exclude_duplicates}
    elif method == "balanced_speaker":
        selected = select_balanced_speaker(
            candidates, target_count=target_count, max_per_speaker=max_per_speaker
        )
        params = {"max_per_speaker": max_per_speaker, "exclude_duplicates": exclude_duplicates}
    elif method == "quality":
        selected = select_quality_based(
            candidates, target_count=target_count, min_quality=min_quality
        )
        params = {"min_quality": float(min_quality), "exclude_duplicates": exclude_duplicates}
        if len(selected) < min(target_count, len(candidates)):
            warning = (
                f"Only {len(selected)} recordings met the minimum quality threshold of {min_quality}."
            )
    elif method == "diversity":
        if embeddings is None or not id_to_row:
            raise ValueError(
                "Wav2Vec2 XLS-R embeddings have not been extracted for this dataset yet. "
                "Please extract speech embeddings first before running Diversity-Based Selection."
            )
        selected = select_diversity_based(
            candidates, target_count=target_count, embeddings=embeddings, id_to_row=id_to_row
        )
        params = {"strategy": "greedy_max_min_cosine_distance", "exclude_duplicates": exclude_duplicates}
    else:
        raise ValueError(f"Unknown method: {method}")

    # Compute embedding diversity for the selected subset if embeddings exist
    diversity_stats = None
    if embeddings is not None and id_to_row:
        selected_rows = [id_to_row[r["id"]] for r in selected if r["id"] in id_to_row]
        if selected_rows:
            diversity_stats = summarize_embedding_diversity(embeddings[selected_rows])

    metrics = compute_selection_valuation(
        all_records=all_records,
        selected_records=selected,
        method=method,
        diversity_stats=diversity_stats,
    )

    selected_ids = [r["id"] for r in selected]
    run_id = None
    if save_run:
        run_id = db.save_selection_run(
            dataset_id=dataset_id,
            method=method,
            target_count=target_count,
            parameters=params,
            selected_ids=selected_ids,
            metrics=metrics,
        )

    return {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "method": method,
        "method_label": SELECTION_METHODS[method]["label"],
        "strategy": SELECTION_METHODS[method]["strategy"],
        "target_count": target_count,
        "parameters": params,
        "warning": warning,
        "selected_ids": selected_ids,
        "selected_records": selected,
        "metrics": metrics,
    }
