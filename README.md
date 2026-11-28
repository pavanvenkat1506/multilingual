# SpeechSet: Multilingual Speech Training-Set Selection and Data Valuation Platform

**SpeechSet** is a Flask-based web application for analyzing multilingual speech datasets (Telugu, English, Tamil, Hindi, and other metadata-tagged languages) and curating high-quality, speaker-balanced, and acoustically diverse training subsets using signal heuristics and **Wav2Vec2 XLS-R** embeddings.

---

## Key Implemented Features

1. **Dataset Upload & Management (`modules/dataset_manager.py`)**
   - Multi-file upload for `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`.
   - Optional CSV metadata matching (`filename`, `speaker_id`, `language`, `transcript`).
   - Strict language handling: languages are taken only from verified metadata (never guessed; missing entries are marked `Unknown`).
   - Safe unique file storage preventing accidental overwrites.

2. **Audio Preprocessing & Feature Extraction (`modules/audio_preprocessing.py`, `modules/feature_extraction.py`)**
   - Converts stereo/multi-channel audio to mono, resamples to 16 kHz, and produces normalized WAV copies.
   - Detects exact file duplicates (SHA-256) and near-duplicate audio waveforms (envelope fingerprint).
   - Safely catches corrupted/unreadable files without crashing.
   - Extracts RMS Energy, Zero Crossing Rate (ZCR), Spectral Centroid, Peak Amplitude, 13 MFCC means, Duration, Sample Rate, Clipping Ratio, Active Speech Ratio, and estimated dynamic range (pseudo-SNR).

3. **Transparent Heuristic Audio Quality Analysis (`modules/audio_quality.py`)**
   - Deterministic 0–100 score across Duration (20), Speech Activity (25), Signal Volume (20), Clipping Control (20), Dynamic Range/Noise Indicator (15), and Metadata Completeness (-10 penalty when missing).
   - Classifies recordings into `Good` (>=75), `Medium` (45–74.9), `Low` (<45), or `Invalid` (0).
   - *Disclaimer: Heuristic signal scores do not measure transcript accuracy or human-perceived MOS quality.*

4. **Wav2Vec2 XLS-R Speech Embeddings (`modules/speech_embeddings.py`)**
   - Integrates Hugging Face `facebook/wav2vec2-xls-r-300m` via PyTorch on CPU (or CUDA if available).
   - Caches the loaded model in memory so it is not reloaded per audio file.
   - Saves extracted embeddings as compressed `.npz` arrays and provides 2D PCA visualization + cosine similarity analysis (`modules/diversity_analysis.py`).

5. **Intelligent Sample Selection & Valuation (`modules/sample_selection.py`, `modules/dataset_valuation.py`)**
   - **Random Selection** (configurable random seed).
   - **Balanced-Speaker Selection** (round-robin speaker balancing).
   - **Quality-Based Selection** (configurable quality threshold).
   - **Diversity-Based Selection** (Greedy Max-Min Cosine Distance / Farthest-Point Sampling on XLS-R embeddings).
   - Exact valuation metrics: Selection Ratio (%), Speaker Coverage (%), Avg Quality, Duration, Mean Cosine Similarity/Distance.

6. **Exports & Persistence (`modules/report_generator.py`, `modules/database.py`)**
   - SQLite database (`database/speechset.db`) storing datasets, features, quality breakdowns, selection runs, and analysis history.
   - Export full dataset CSV, quality report CSV, comparison CSV, selected metadata CSV, Markdown summary report, and selected audio ZIP archives.

---

## Project Structure

```
MSV/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── modules/
│   ├── database.py
│   ├── dataset_manager.py
│   ├── audio_preprocessing.py
│   ├── feature_extraction.py
│   ├── audio_quality.py
│   ├── speech_embeddings.py
│   ├── diversity_analysis.py
│   ├── sample_selection.py
│   ├── dataset_valuation.py
│   └── report_generator.py
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── upload.html
│   ├── overview.html
│   ├── quality.html
│   ├── embeddings.html
│   ├── selection.html
│   ├── comparison.html
│   ├── reports.html
│   └── about.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── vendor/
├── data/
│   ├── uploads/
│   ├── processed/
│   ├── embeddings/
│   └── reports/
├── database/
│   └── speechset.db
└── tests/
```

---

## Quick Start (Windows)

1. **Install dependencies** (Python 3.10+):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run the application**:
   ```powershell
   python app.py
   ```
3. **Open in browser**:
   Navigate to `http://127.0.0.1:5000`

4. **Run automated tests**:
   ```powershell
   pytest -v
   ```

---

## Implemented vs. Future Enhancements

- **Implemented**: Multi-format audio validation, metadata matching, deduplication, 7 acoustic feature groups, transparent 0–100 heuristic quality scoring, Wav2Vec2 XLS-R embedding extraction, 4 selection methods, interactive Chart.js dashboard, SQLite storage, CSV/ZIP/MD exports.
- **Future Enhancements**: Neural MOS quality prediction, automatic Spoken Language Identification (LID) for untagged audio, ASR transcription WER scoring, and large-scale background worker queues.
