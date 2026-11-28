"""
Audio preprocessing module for SpeechSet.
Handles audio loading, format validation, stereo-to-mono conversion,
resampling, peak normalization, SHA-256 hashing, and audio fingerprinting.
"""
import hashlib
import os
from typing import Any, Dict, Optional, Tuple

try:
    import numba  # noqa: F401
    import numba.core  # noqa: F401
except ImportError:
    pass

import librosa
import numpy as np
import soundfile as sf

from config import Config


def compute_file_sha256(file_path: str) -> str:
    """Compute exact SHA-256 hash of a file on disk."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def compute_audio_fingerprint(y_mono: np.ndarray, sr: int) -> str:
    """
    Compute a compact waveform fingerprint for near-duplicate audio detection.
    Normalizes amplitude and downsamples to 100 Hz envelope/quantized bins
    so identical audio saved in different formats (e.g., WAV vs FLAC) matches.
    """
    if y_mono.size == 0:
        return ""
    peak = float(np.max(np.abs(y_mono)))
    normalized = y_mono / peak if peak > 1e-8 else y_mono
    # Resample to low rate (100 Hz) and quantize to 8-bit signed buckets
    step = max(1, int(sr / 100))
    downsampled = normalized[::step][:1000]
    quantized = np.round(downsampled * 32).astype(np.int16)
    duration_bucket = int(round(len(y_mono) / max(sr, 1) * 10))
    payload = f"{duration_bucket}:".encode("utf-8") + quantized.tobytes()
    return hashlib.sha1(payload).hexdigest()


def load_raw_audio(file_path: str) -> Tuple[Optional[np.ndarray], int, int, str]:
    """
    Load raw audio preserving original channels and sample rate.
    Tries soundfile first, then librosa/audioread fallback.
    Returns: (audio_array, sample_rate, channels, error_message)
    """
    if not os.path.exists(file_path):
        return None, 0, 0, "File does not exist on disk."
    if os.path.getsize(file_path) == 0:
        return None, 0, 0, "Audio file is empty (0 bytes)."

    try:
        data, sr = sf.read(file_path, always_2d=True, dtype="float32")
        if data.size == 0 or sr <= 0:
            return None, 0, 0, "Audio stream contains zero samples."
        channels = int(data.shape[1])
        return data, int(sr), channels, ""
    except Exception as sf_err:
        # Fallback to librosa (uses audioread for formats libsndfile cannot decode)
        try:
            y, sr = librosa.load(file_path, sr=None, mono=False)
            if y is None or y.size == 0 or sr <= 0:
                return None, 0, 0, "Audio stream contains zero samples."
            if y.ndim == 1:
                data = y[:, np.newaxis].astype(np.float32)
                channels = 1
            else:
                # librosa returns (channels, samples)
                data = y.T.astype(np.float32)
                channels = int(data.shape[1])
            return data, int(sr), channels, ""
        except Exception as lr_err:
            return (
                None,
                0,
                0,
                f"Unreadable or corrupted audio ({type(sf_err).__name__}: {sf_err}; fallback: {lr_err})",
            )


def preprocess_audio_file(
    file_path: str,
    processed_output_path: Optional[str] = None,
    target_sr: int = Config.TARGET_SAMPLE_RATE,
    normalize: bool = True,
) -> Dict[str, Any]:
    """
    Validate, load, convert to mono, resample, normalize, and fingerprint an audio file.
    Returns a dictionary containing validation state, audio properties, waveform, and paths.
    """
    file_hash = ""
    try:
        file_hash = compute_file_sha256(file_path)
    except OSError as exc:
        return {
            "is_valid": False,
            "validation_error": f"Failed to read file: {exc}",
            "file_hash": "",
            "audio_fingerprint": "",
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "processed_path": "",
            "waveform_mono": None,
            "waveform_raw_mono": None,
            "target_sr": target_sr,
        }

    raw_data, orig_sr, orig_channels, load_err = load_raw_audio(file_path)
    if raw_data is None:
        return {
            "is_valid": False,
            "validation_error": load_err,
            "file_hash": file_hash,
            "audio_fingerprint": "",
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "processed_path": "",
            "waveform_mono": None,
            "waveform_raw_mono": None,
            "target_sr": target_sr,
        }

    # Check NaN or Inf values
    if not np.all(np.isfinite(raw_data)):
        return {
            "is_valid": False,
            "validation_error": "Audio contains NaN or infinite sample values.",
            "file_hash": file_hash,
            "audio_fingerprint": "",
            "duration_sec": 0.0,
            "sample_rate": orig_sr,
            "channels": orig_channels,
            "processed_path": "",
            "waveform_mono": None,
            "waveform_raw_mono": None,
            "target_sr": target_sr,
        }

    # Convert stereo/multi-channel to mono
    if orig_channels > 1:
        mono_orig = np.mean(raw_data, axis=1).astype(np.float32)
    else:
        mono_orig = raw_data[:, 0].astype(np.float32)

    duration_sec = float(len(mono_orig) / orig_sr)

    # Resample if needed
    if orig_sr != target_sr and len(mono_orig) > 1:
        mono_resampled = librosa.resample(mono_orig, orig_sr=orig_sr, target_sr=target_sr).astype(
            np.float32
        )
    else:
        mono_resampled = mono_orig.copy()

    # Keep an un-normalized copy for true RMS/peak/clipping quality measurements
    raw_mono_for_metrics = mono_resampled.copy()

    # Peak normalization for downstream standardized storage (if non-silent)
    processed_wave = mono_resampled.copy()
    if normalize:
        peak = float(np.max(np.abs(processed_wave))) if processed_wave.size > 0 else 0.0
        if peak > 1e-6:
            processed_wave = (processed_wave / peak) * Config.NORMALIZE_TARGET_PEAK

    fingerprint = compute_audio_fingerprint(raw_mono_for_metrics, target_sr)

    saved_processed_path = ""
    if processed_output_path:
        os.makedirs(os.path.dirname(processed_output_path), exist_ok=True)
        sf.write(processed_output_path, processed_wave, target_sr, subtype="PCM_16")
        saved_processed_path = processed_output_path

    return {
        "is_valid": True,
        "validation_error": "",
        "file_hash": file_hash,
        "audio_fingerprint": fingerprint,
        "duration_sec": round(duration_sec, 4),
        "sample_rate": int(orig_sr),
        "channels": int(orig_channels),
        "processed_path": saved_processed_path,
        "waveform_mono": processed_wave,
        "waveform_raw_mono": raw_mono_for_metrics,
        "target_sr": target_sr,
    }
