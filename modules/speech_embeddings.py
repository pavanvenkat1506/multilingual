"""
Wav2Vec2 XLS-R speech embedding extraction module for SpeechSet.
Uses Hugging Face Transformers and PyTorch on CPU (or CUDA if available),
caching the model once per model name to avoid reloading on every file.
"""
import importlib.util
import os
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np

from config import Config
from modules.audio_preprocessing import load_raw_audio
from modules.database import DatabaseManager

# Lazy-loaded references for PyTorch and Transformers so Flask boots quickly.
torch = None
AutoFeatureExtractor = None
AutoModel = None

# Module-level singleton cache: {model_name: (feature_extractor, model, device)}
_MODEL_CACHE: Dict[str, Tuple[Any, Any, str]] = {}


def _ensure_torch_imported():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


def _ensure_transformers_imported():
    global AutoFeatureExtractor, AutoModel
    if AutoFeatureExtractor is None or AutoModel is None:
        from transformers import AutoFeatureExtractor as _AFE, AutoModel as _AM
        AutoFeatureExtractor = _AFE
        AutoModel = _AM
    return AutoFeatureExtractor, AutoModel


def get_xlsr_environment_status() -> Dict[str, Any]:
    """Return dependency availability and cached model information without forcing heavy imports."""
    has_torch = importlib.util.find_spec("torch") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    available = has_torch and has_transformers
    err = ""
    if not has_torch:
        err = "torch is not installed"
    elif not has_transformers:
        err = "transformers is not installed"

    if torch is not None:
        torch_ver = getattr(torch, "__version__", "Installed")
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        torch_ver = "Installed (lazy-loaded)" if has_torch else "Not installed"
        device = "cpu"

    return {
        "transformers_available": available,
        "import_error": err,
        "torch_version": torch_ver,
        "device": device,
        "cached_models": list(_MODEL_CACHE.keys()),
        "default_model": Config.DEFAULT_XLSR_MODEL,
        "available_models": Config.XLSR_AVAILABLE_MODELS,
    }


def load_xlsr_model(model_name: str = Config.DEFAULT_XLSR_MODEL) -> Tuple[Any, Any, str]:
    """
    Load and cache the Wav2Vec2 XLS-R feature extractor and model.
    Raises RuntimeError with a clear message if dependencies or downloads fail.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        _torch = _ensure_torch_imported()
        _AFE, _AM = _ensure_transformers_imported()
    except Exception as exc:
        raise RuntimeError(
            f"PyTorch/Transformers dependencies are unavailable: {exc}"
        ) from exc

    device = "cuda" if _torch.cuda.is_available() else "cpu"
    try:
        feature_extractor = _AFE.from_pretrained(model_name)
        model = _AM.from_pretrained(model_name)
        model.to(device)
        model.eval()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Wav2Vec2 XLS-R model '{model_name}': {exc}. "
            "Check your internet connection or local Hugging Face cache."
        ) from exc

    _MODEL_CACHE[model_name] = (feature_extractor, model, device)
    return feature_extractor, model, device


def extract_single_embedding(
    audio_path: str,
    feature_extractor: Any,
    model: Any,
    device: str,
    max_duration_sec: float = Config.DEFAULT_MAX_AUDIO_SECONDS_FOR_EMBEDDING,
) -> np.ndarray:
    """
    Extract a single 1D mean-pooled speech embedding vector from an audio file
    using the model's required sampling rate.
    """
    target_sr = int(getattr(feature_extractor, "sampling_rate", Config.EMBEDDING_SAMPLE_RATE))

    raw_data, orig_sr, channels, err = load_raw_audio(audio_path)
    if raw_data is None:
        raise ValueError(f"Could not load audio '{audio_path}': {err}")

    mono = np.mean(raw_data, axis=1).astype(np.float32) if channels > 1 else raw_data[:, 0].astype(np.float32)

    if orig_sr != target_sr and len(mono) > 1:
        mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)

    max_samples = int(max_duration_sec * target_sr)
    if max_samples > 0 and len(mono) > max_samples:
        mono = mono[:max_samples]

    # Wav2Vec2 convolutional frontend requires a minimum sequence length (~400 samples at 16kHz)
    min_samples = max(400, int(0.05 * target_sr))
    if len(mono) < min_samples:
        mono = np.pad(mono, (0, min_samples - len(mono)))

    inputs = feature_extractor(
        mono,
        sampling_rate=target_sr,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    _torch = _ensure_torch_imported()
    with _torch.no_grad():
        outputs = model(**inputs)
        # last_hidden_state shape: (1, time_steps, hidden_size)
        hidden_states = outputs.last_hidden_state
        embedding_tensor = hidden_states.mean(dim=1).squeeze(0)
        embedding = embedding_tensor.detach().cpu().numpy().astype(np.float32)

    return embedding


def extract_dataset_embeddings(
    dataset_id: int,
    db: Optional[DatabaseManager] = None,
    model_name: str = Config.DEFAULT_XLSR_MODEL,
    max_duration_sec: float = Config.DEFAULT_MAX_AUDIO_SECONDS_FOR_EMBEDDING,
) -> Dict[str, Any]:
    """
    Extract Wav2Vec2 XLS-R embeddings for all valid audio recordings in a dataset.
    Saves embeddings to an .npz archive and updates database references.
    """
    db = db or DatabaseManager()
    dataset = db.get_dataset(dataset_id)
    if not dataset:
        raise ValueError(f"Dataset ID {dataset_id} does not exist.")

    files = db.get_audio_files(dataset_id)
    valid_files = [f for f in files if f["is_valid"]]
    if not valid_files:
        return {
            "success": False,
            "error": "No valid audio recordings found in this dataset for embedding extraction.",
            "extracted_count": 0,
            "failed_count": 0,
            "embedding_dim": 0,
            "model_name": model_name,
        }

    feature_extractor, model, device = load_xlsr_model(model_name)

    embeddings_list: List[np.ndarray] = []
    audio_ids_list: List[int] = []
    failed_files: List[Dict[str, str]] = []

    # Reset existing embedding flags first
    for f in files:
        db.update_audio_embedding_status(f["id"], False, -1)

    for rec in valid_files:
        source_path = rec["processed_path"] if (rec.get("processed_path") and os.path.exists(rec["processed_path"])) else rec["file_path"]
        try:
            vec = extract_single_embedding(
                source_path,
                feature_extractor=feature_extractor,
                model=model,
                device=device,
                max_duration_sec=max_duration_sec,
            )
            idx = len(embeddings_list)
            embeddings_list.append(vec)
            audio_ids_list.append(rec["id"])
            db.update_audio_embedding_status(rec["id"], True, idx)
        except Exception as exc:
            failed_files.append({"filename": rec["original_filename"], "error": str(exc)})

    if not embeddings_list:
        return {
            "success": False,
            "error": "Embedding extraction failed for all recordings.",
            "extracted_count": 0,
            "failed_count": len(failed_files),
            "failed_files": failed_files,
            "embedding_dim": 0,
            "model_name": model_name,
        }

    matrix = np.vstack(embeddings_list).astype(np.float32)
    audio_ids_arr = np.array(audio_ids_list, dtype=np.int64)
    embedding_dim = int(matrix.shape[1])

    os.makedirs(Config.EMBEDDINGS_DIR, exist_ok=True)
    out_path = os.path.join(Config.EMBEDDINGS_DIR, f"dataset_{dataset_id}_xlsr.npz")
    np.savez_compressed(out_path, embeddings=matrix, audio_ids=audio_ids_arr)

    db.update_dataset_embeddings_info(dataset_id, model_name, embedding_dim, out_path)
    db.log_history(
        dataset_id,
        "EMBEDDINGS_EXTRACTED",
        f"Extracted {len(audio_ids_list)} XLS-R embeddings (dim={embedding_dim}) using {model_name}",
        {"model_name": model_name, "embedding_dim": embedding_dim, "failed_count": len(failed_files)},
    )

    return {
        "success": True,
        "model_name": model_name,
        "device": device,
        "target_sample_rate": int(getattr(feature_extractor, "sampling_rate", Config.EMBEDDING_SAMPLE_RATE)),
        "extracted_count": len(audio_ids_list),
        "failed_count": len(failed_files),
        "failed_files": failed_files,
        "embedding_dim": embedding_dim,
        "embeddings_path": out_path,
    }


def load_dataset_embeddings(dataset_id: int, db: Optional[DatabaseManager] = None) -> Tuple[Optional[np.ndarray], Dict[int, int]]:
    """
    Load saved embeddings matrix and {audio_id: row_index} map for a dataset.
    Returns (None, {}) if embeddings have not been extracted yet.
    """
    db = db or DatabaseManager()
    dataset = db.get_dataset(dataset_id)
    if not dataset or not dataset.get("embeddings_path"):
        return None, {}

    path = dataset["embeddings_path"]
    if not os.path.exists(path):
        return None, {}

    data = np.load(path)
    matrix = data["embeddings"].astype(np.float32)
    audio_ids = data["audio_ids"].tolist()
    id_to_row = {int(aid): idx for idx, aid in enumerate(audio_ids)}
    return matrix, id_to_row
