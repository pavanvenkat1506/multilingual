"""
Diversity and similarity analysis module for SpeechSet.
Computes cosine similarity, cosine distance, pairwise statistics, and 2D PCA projections
from extracted Wav2Vec2 XLS-R speech embeddings.
"""
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.decomposition import PCA


def compute_cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix using:
    Cosine Similarity = (A · B) / (||A|| * ||B||)
    """
    if embeddings is None or embeddings.size == 0:
        return np.empty((0, 0), dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = embeddings / safe_norms
    sim = np.matmul(normalized, normalized.T)
    return np.clip(sim, -1.0, 1.0).astype(np.float32)


def compute_cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine distance matrix using:
    Cosine Distance = 1 - Cosine Similarity
    """
    sim = compute_cosine_similarity_matrix(embeddings)
    if sim.size == 0:
        return sim
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return np.clip(dist, 0.0, 2.0).astype(np.float32)


def summarize_embedding_diversity(embeddings: np.ndarray) -> Dict[str, Any]:
    """Compute summary similarity and distance statistics for a set of embeddings."""
    n = int(embeddings.shape[0]) if embeddings is not None and embeddings.ndim == 2 else 0
    if n < 2:
        return {
            "sample_count": n,
            "mean_cosine_similarity": 1.0 if n == 1 else 0.0,
            "mean_cosine_distance": 0.0,
            "min_cosine_distance": 0.0,
            "max_cosine_distance": 0.0,
        }

    sim = compute_cosine_similarity_matrix(embeddings)
    dist = 1.0 - sim
    tri_idx = np.triu_indices(n, k=1)
    pair_sims = sim[tri_idx]
    pair_dists = dist[tri_idx]

    return {
        "sample_count": n,
        "mean_cosine_similarity": round(float(np.mean(pair_sims)), 4),
        "mean_cosine_distance": round(float(np.mean(pair_dists)), 4),
        "min_cosine_distance": round(float(np.min(pair_dists)), 4),
        "max_cosine_distance": round(float(np.max(pair_dists)), 4),
    }


def compute_pca_projection(
    embeddings: np.ndarray,
    records: List[Dict[str, Any]],
    id_to_row: Dict[int, int],
) -> List[Dict[str, Any]]:
    """
    Project high-dimensional Wav2Vec2 XLS-R embeddings to 2D using PCA
    for interactive scatter plot visualization.
    """
    if embeddings is None or embeddings.shape[0] == 0:
        return []

    matched_records = [r for r in records if r["id"] in id_to_row]
    if not matched_records:
        return []

    rows = [id_to_row[r["id"]] for r in matched_records]
    sub_matrix = embeddings[rows]

    if sub_matrix.shape[0] == 1:
        coords = np.array([[0.0, 0.0]], dtype=np.float32)
        explained = [1.0, 0.0]
    else:
        n_comp = min(2, sub_matrix.shape[0], sub_matrix.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        projected = pca.fit_transform(sub_matrix)
        if n_comp == 1:
            coords = np.column_stack([projected[:, 0], np.zeros(sub_matrix.shape[0])])
            explained = [float(pca.explained_variance_ratio_[0]), 0.0]
        else:
            coords = projected
            explained = [float(v) for v in pca.explained_variance_ratio_[:2]]

    points = []
    for i, rec in enumerate(matched_records):
        points.append(
            {
                "id": rec["id"],
                "filename": rec["original_filename"],
                "language": rec["language"],
                "speaker_id": rec["speaker_id"],
                "quality_score": rec["quality_score"],
                "quality_category": rec["quality_category"],
                "x": round(float(coords[i, 0]), 5),
                "y": round(float(coords[i, 1]), 5),
                "pc1_var": round(explained[0] * 100, 2),
                "pc2_var": round(explained[1] * 100, 2),
            }
        )
    return points
