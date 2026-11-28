"""
Audio feature extraction module for SpeechSet.
Extracts acoustic properties used for dataset inspection and quality scoring:
1. RMS Energy
2. Zero Crossing Rate (ZCR)
3. Spectral Centroid
4. Peak Amplitude
5. MFCC features (13 coefficients)
6. Audio Duration
7. Sample Rate
Plus supporting signal indicators (clipping ratio, active speech ratio, pseudo-SNR).
"""
from typing import Any, Dict

import librosa
import numpy as np

from config import Config


def extract_audio_features(
    waveform_raw_mono: np.ndarray,
    duration_sec: float,
    orig_sample_rate: int,
    analysis_sr: int = Config.TARGET_SAMPLE_RATE,
) -> Dict[str, Any]:
    """
    Extract acoustic and spectral features from an un-normalized mono waveform.
    Uses raw (un-normalized) amplitude so volume, clipping, and noise indicators are accurate.
    """
    if waveform_raw_mono is None or waveform_raw_mono.size == 0:
        return {
            "rms_energy": 0.0,
            "zcr": 0.0,
            "spectral_centroid": 0.0,
            "peak_amplitude": 0.0,
            "mfcc_summary": [],
            "duration_sec": 0.0,
            "sample_rate": int(orig_sample_rate or 0),
            "clipping_ratio": 0.0,
            "active_speech_ratio": 0.0,
            "estimated_snr_db": 0.0,
        }

    y = np.asarray(waveform_raw_mono, dtype=np.float32)

    # 1. RMS Energy (global)
    rms_energy = float(np.sqrt(np.mean(np.square(y))))

    # 2. Peak Amplitude
    peak_amplitude = float(np.max(np.abs(y)))

    # Clipping indicator: fraction of samples near digital full-scale (>= 0.99)
    clipping_ratio = float(np.mean(np.abs(y) >= Config.QUALITY_CLIPPING_AMP_THRESHOLD))

    # Frame-level RMS for active speech ratio and noise floor estimation
    frame_length = min(512, max(64, len(y)))
    hop_length = max(32, frame_length // 2)
    rms_frames = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]

    active_speech_ratio = float(
        np.mean(rms_frames >= Config.QUALITY_ACTIVE_FRAME_RMS_THRESHOLD)
    ) if rms_frames.size > 0 else 0.0

    # Estimated dynamic range / pseudo-SNR (dB) between 90th and 10th percentile frame RMS
    if rms_frames.size >= 4:
        noise_floor = float(np.percentile(rms_frames, 10))
        speech_level = float(np.percentile(rms_frames, 90))
        if speech_level <= 1e-8:
            estimated_snr_db = 0.0
        else:
            estimated_snr_db = float(20.0 * np.log10(speech_level / max(noise_floor, 1e-6)))
            estimated_snr_db = max(0.0, min(60.0, estimated_snr_db))
    else:
        estimated_snr_db = 0.0

    # 3. Zero Crossing Rate
    zcr_frames = librosa.feature.zero_crossing_rate(
        y=y, frame_length=frame_length, hop_length=hop_length
    )[0]
    zcr = float(np.mean(zcr_frames)) if zcr_frames.size > 0 else 0.0

    # 4. Spectral Centroid (requires n_fft <= len(y) or padded)
    n_fft = min(1024, max(64, 2 ** int(np.floor(np.log2(max(len(y), 64))))))
    if len(y) < 64:
        y_pad = np.pad(y, (0, 64 - len(y)))
        n_fft = 64
    else:
        y_pad = y

    try:
        centroid_frames = librosa.feature.spectral_centroid(
            y=y_pad, sr=analysis_sr, n_fft=n_fft, hop_length=max(32, n_fft // 4)
        )[0]
        spectral_centroid = float(np.mean(centroid_frames)) if centroid_frames.size > 0 else 0.0
    except Exception:
        spectral_centroid = 0.0

    # 5. MFCCs (13 coefficients averaged over time)
    try:
        mfccs = librosa.feature.mfcc(
            y=y_pad, sr=analysis_sr, n_mfcc=13, n_fft=n_fft, hop_length=max(32, n_fft // 4)
        )
        mfcc_means = [round(float(val), 4) for val in np.mean(mfccs, axis=1)]
    except Exception:
        mfcc_means = [0.0] * 13

    return {
        "rms_energy": round(rms_energy, 6),
        "zcr": round(zcr, 6),
        "spectral_centroid": round(spectral_centroid, 2),
        "peak_amplitude": round(peak_amplitude, 6),
        "mfcc_summary": mfcc_means,
        "duration_sec": round(float(duration_sec), 4),
        "sample_rate": int(orig_sample_rate),
        "clipping_ratio": round(clipping_ratio, 6),
        "active_speech_ratio": round(active_speech_ratio, 4),
        "estimated_snr_db": round(estimated_snr_db, 2),
    }
