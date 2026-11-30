"""Application configuration for SmartAgri AI."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Base configuration class for Flask and ML pipelines."""

    # Flask settings
    SECRET_KEY = os.environ.get("SMARTAGRI_SECRET_KEY", "smartagri-dev-secret-key-change-in-prod")
    DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"
    HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
    PORT = int(os.environ.get("FLASK_PORT", 5000))

    # Directory paths
    DATASET_DIR = BASE_DIR / "dataset"
    MODELS_DIR = BASE_DIR / "models"
    NOTEBOOKS_DIR = BASE_DIR / "notebooks"
    DATABASE_DIR = BASE_DIR / "database"
    REPORTS_DIR = BASE_DIR / "reports"
    STATIC_DIR = BASE_DIR / "static"
    UPLOAD_FOLDER = STATIC_DIR / "uploads"
    PROCESSED_FOLDER = STATIC_DIR / "images" / "processed"
    ANALYTICS_DIR = DATASET_DIR / "processed"

    # File paths
    DATABASE_PATH = DATABASE_DIR / "app.db"
    MODEL_PATH = MODELS_DIR / "plant_disease_model.pkl"
    PIPELINE_PATH = MODELS_DIR / "preprocessing_pipeline.pkl"

    # Upload & image processing constraints
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload size
    IMAGE_SIZE = (256, 256)

    # Prediction confidence & leaf validation thresholds
    CONFIDENCE_THRESHOLD = 0.55
    MIN_LEAF_SIGNAL_PCT = 3.0  # Minimum green/yellow/brown leaf coverage (%) to treat as leaf

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required project directories if they do not exist."""
        for path in (
            cls.DATASET_DIR,
            cls.MODELS_DIR,
            cls.NOTEBOOKS_DIR,
            cls.DATABASE_DIR,
            cls.REPORTS_DIR,
            cls.UPLOAD_FOLDER,
            cls.PROCESSED_FOLDER,
            cls.ANALYTICS_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)
