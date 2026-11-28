"""
Configuration settings for the SpeechSet application.
"""
import os


class Config:
    """Central configuration for paths, audio processing, quality scoring, and XLS-R models."""

    BASE_DIR = os.path.abspath(os.path.dirname(__file__))

    # Flask settings
    SECRET_KEY = os.environ.get("SPEECHSET_SECRET_KEY", "speechset-dev-secret-key-change-in-prod")
    MAX_CONTENT_LENGTH = 512 * 1024 * 1024  # 512 MB max upload request

    # Data and database directories
    DATA_DIR = os.path.join(BASE_DIR, "data")
    UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
    PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
    EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
    REPORTS_DIR = os.path.join(DATA_DIR, "reports")
    DATABASE_DIR = os.path.join(BASE_DIR, "database")
    DATABASE_PATH = os.path.join(DATABASE_DIR, "speechset.db")

    # Supported audio extensions
    SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

    # Supported primary languages (metadata-verified only; never guessed)
    SUPPORTED_LANGUAGES = ["Telugu", "English", "Tamil", "Hindi"]

    # Audio preprocessing defaults
    TARGET_SAMPLE_RATE = 16000
    NORMALIZE_TARGET_PEAK = 0.95
    DEFAULT_MAX_AUDIO_SECONDS_FOR_EMBEDDING = 30.0

    # Audio quality heuristic thresholds
    QUALITY_MIN_DURATION_SEC = 0.5
    QUALITY_GOOD_DURATION_SEC = 1.5
    QUALITY_SILENCE_RMS_THRESHOLD = 0.002
    QUALITY_ACTIVE_FRAME_RMS_THRESHOLD = 0.005
    QUALITY_LOW_VOLUME_RMS_THRESHOLD = 0.012
    QUALITY_CLIPPING_AMP_THRESHOLD = 0.99
    QUALITY_GOOD_THRESHOLD = 75.0
    QUALITY_MEDIUM_THRESHOLD = 45.0

    # Wav2Vec2 XLS-R settings
    DEFAULT_XLSR_MODEL = "facebook/wav2vec2-xls-r-300m"
    XLSR_AVAILABLE_MODELS = [
        "facebook/wav2vec2-xls-r-300m",
        "facebook/wav2vec2-large-xlsr-53",
    ]
    EMBEDDING_SAMPLE_RATE = 16000

    # Sample selection defaults
    DEFAULT_RANDOM_SEED = 42
    DEFAULT_QUALITY_SELECTION_THRESHOLD = 50.0

    @classmethod
    def ensure_directories(cls):
        """Create required application directories if they do not exist."""
        for folder in (
            cls.DATA_DIR,
            cls.UPLOAD_DIR,
            cls.PROCESSED_DIR,
            cls.EMBEDDINGS_DIR,
            cls.REPORTS_DIR,
            cls.DATABASE_DIR,
        ):
            os.makedirs(folder, exist_ok=True)
