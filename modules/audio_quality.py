"""
Transparent heuristic audio quality assessment module for SpeechSet.

IMPORTANT TRANSPARENCY NOTE:
This module computes a deterministic signal-level heuristic quality score (0 to 100)
based on acoustic properties and metadata completeness. It does NOT represent
transcript correctness, linguistic accuracy, or human-perceived MOS quality.
"""
from typing import Any, Dict, List

from config import Config


QUALITY_SCORING_RUBRIC = [
    {
        "component": "Duration Adequacy",
        "max_points": 20,
        "rule": "20 pts if >= 1.5s; 14 pts if 1.0–1.5s; 8 pts if 0.5–1.0s; 0 pts if < 0.5s (Very Short).",
    },
    {
        "component": "Speech Activity (Non-Silence)",
        "max_points": 25,
        "rule": "25 pts if active speech ratio >= 30% & RMS >= 0.002; 12 pts if 10–30%; 0 pts if Silent.",
    },
    {
        "component": "Signal Volume Balance",
        "max_points": 20,
        "rule": "20 pts if RMS >= 0.02 & peak >= 0.1; 10 pts if moderate; 3 pts if Low Volume (RMS < 0.012).",
    },
    {
        "component": "Clipping & Distortion Control",
        "max_points": 20,
        "rule": "20 pts if clipping ratio < 0.1%; 12 pts if 0.1%–1%; 3 pts if >= 1% clipped samples.",
    },
    {
        "component": "Noise Floor / Dynamic Range",
        "max_points": 15,
        "rule": "15 pts if pseudo-SNR >= 18 dB; 9 pts if 10–18 dB; 2 pts if < 10 dB (Background Noise).",
    },
    {
        "component": "Metadata Completeness Adjustment",
        "max_points": 0,
        "rule": "Deducts 10 pts if speaker_id or language metadata is missing/incomplete (min score clamped to 0).",
    },
]


def assess_audio_quality(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute a transparent 0-100 heuristic quality score and issue flags for one recording.
    Returns: quality_score, quality_category, quality_issues, quality_breakdown.
    """
    if not record.get("is_valid", False):
        return {
            "quality_score": 0.0,
            "quality_category": "Invalid",
            "quality_issues": ["Invalid or Unreadable Audio"],
            "quality_breakdown": {
                "duration_pts": 0,
                "speech_activity_pts": 0,
                "volume_pts": 0,
                "clipping_pts": 0,
                "noise_snr_pts": 0,
                "metadata_penalty": 0,
                "note": record.get("validation_error", "Invalid audio file"),
            },
        }

    issues: List[str] = []

    duration = float(record.get("duration_sec", 0.0))
    rms = float(record.get("rms_energy", 0.0))
    peak = float(record.get("peak_amplitude", 0.0))
    clipping_ratio = float(record.get("clipping_ratio", 0.0))
    active_ratio = float(record.get("active_speech_ratio", 0.0))
    snr_db = float(record.get("estimated_snr_db", 0.0))
    metadata_status = str(record.get("metadata_status", "Missing"))

    # 1. Duration Adequacy (max 20)
    if duration < Config.QUALITY_MIN_DURATION_SEC:
        duration_pts = 0
        issues.append(f"Very Short Recording ({duration:.2f}s < {Config.QUALITY_MIN_DURATION_SEC}s)")
    elif duration < 1.0:
        duration_pts = 8
        issues.append(f"Short Recording ({duration:.2f}s)")
    elif duration < Config.QUALITY_GOOD_DURATION_SEC:
        duration_pts = 14
    else:
        duration_pts = 20

    # 2. Speech Activity / Non-Silence (max 25)
    if rms < Config.QUALITY_SILENCE_RMS_THRESHOLD or active_ratio < 0.05:
        speech_activity_pts = 0
        issues.append("Silent or Near-Silent Recording")
    elif active_ratio < 0.30:
        speech_activity_pts = 12
        issues.append("Low Active Speech Ratio")
    else:
        speech_activity_pts = 25

    # 3. Signal Level / Volume Balance (max 20)
    if rms < Config.QUALITY_SILENCE_RMS_THRESHOLD:
        volume_pts = 0
    elif rms < Config.QUALITY_LOW_VOLUME_RMS_THRESHOLD or peak < 0.05:
        volume_pts = 5
        issues.append("Low Volume Recording")
    elif rms < 0.025 or peak < 0.12:
        volume_pts = 14
    else:
        volume_pts = 20

    # 4. Clipping & Distortion Control (max 20)
    if clipping_ratio >= 0.01:
        clipping_pts = 3
        issues.append(f"High Clipping/Distortion ({clipping_ratio * 100:.2f}% samples clipped)")
    elif clipping_ratio >= 0.001:
        clipping_pts = 12
        issues.append(f"Mild Clipping ({clipping_ratio * 100:.2f}% samples clipped)")
    else:
        clipping_pts = 20

    # 5. Background Noise Indicator (max 15)
    if rms < Config.QUALITY_SILENCE_RMS_THRESHOLD:
        noise_snr_pts = 0
    elif snr_db < 10.0:
        noise_snr_pts = 2
        issues.append(f"Elevated Background Noise Indicator (est. dynamic range {snr_db:.1f} dB)")
    elif snr_db < 18.0:
        noise_snr_pts = 9
    else:
        noise_snr_pts = 15

    # 6. Metadata completeness adjustment
    metadata_penalty = 0
    if metadata_status != "Complete":
        metadata_penalty = -10
        issues.append(f"Missing or Incomplete Metadata ({metadata_status})")

    if record.get("is_duplicate", False):
        issues.append("Duplicate Audio Detected")

    raw_total = (
        duration_pts
        + speech_activity_pts
        + volume_pts
        + clipping_pts
        + noise_snr_pts
        + metadata_penalty
    )
    score = round(float(max(0.0, min(100.0, raw_total))), 2)

    if score >= Config.QUALITY_GOOD_THRESHOLD:
        category = "Good"
    elif score >= Config.QUALITY_MEDIUM_THRESHOLD:
        category = "Medium"
    else:
        category = "Low"

    breakdown = {
        "duration_pts": duration_pts,
        "speech_activity_pts": speech_activity_pts,
        "volume_pts": volume_pts,
        "clipping_pts": clipping_pts,
        "noise_snr_pts": noise_snr_pts,
        "metadata_penalty": metadata_penalty,
        "total_score": score,
    }

    return {
        "quality_score": score,
        "quality_category": category,
        "quality_issues": issues,
        "quality_breakdown": breakdown,
    }
