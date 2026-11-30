"""Stage 1 verification tests: directory layout, imports, and /api/health endpoint."""

from pathlib import Path
from app import create_app
from config import Config


def test_required_directories_exist():
    """Verify the Stage 1 project folder structure exists."""
    expected_dirs = [
        Config.DATASET_DIR,
        Config.MODELS_DIR,
        Config.NOTEBOOKS_DIR,
        Config.DATABASE_DIR,
        Config.STATIC_DIR / "css",
        Config.STATIC_DIR / "js",
        Config.STATIC_DIR / "images",
        Config.UPLOAD_FOLDER,
        Path(Config.DATABASE_DIR).parent / "templates",
    ]
    for directory in expected_dirs:
        assert directory.is_dir(), f"Missing directory: {directory}"


def test_core_dependencies_importable():
    """Verify required scientific, CV, ML, and visualization packages import."""
    import cv2  # noqa: F401
    import flask  # noqa: F401
    import joblib  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import PIL  # noqa: F401
    import plotly  # noqa: F401
    import seaborn  # noqa: F401
    import skimage  # noqa: F401
    import sklearn  # noqa: F401


def test_health_endpoint():
    """Verify GET /api/health returns 200 OK and expected JSON schema."""
    app = create_app(Config)
    client = app.test_client()
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert isinstance(payload["stage"], int) and payload["stage"] >= 1
    assert "timestamp" in payload
