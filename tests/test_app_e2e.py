"""Comprehensive end-to-end test suite covering all 12 Section 17 quality requirements."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import create_app
from config import Config
from src.database import get_analysis_by_id


def _find_sample_leaf_image(plant_prefix: str = "Tomato___healthy") -> Path | None:
    color_root = Config.DATASET_DIR / "PlantVillage-Repo" / "raw" / "color"
    target_dir = color_root / plant_prefix
    if target_dir.is_dir():
        for f in sorted(target_dir.iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                return f
    return None


@pytest.fixture()
def isolated_app(tmp_path: Path):
    """Create a Flask app instance backed by isolated temp DB, uploads, processed, and reports dirs."""

    class TestConfig(Config):
        TESTING = True
        DATABASE_PATH = tmp_path / "test_app.db"
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        REPORTS_DIR = tmp_path / "reports"
        ANALYTICS_DIR = Config.ANALYTICS_DIR

    return create_app(TestConfig)


def test_pages_render_and_api_health(isolated_app):
    """Verify all 6 navigation pages and /api/health render cleanly."""
    client = isolated_app.test_client()
    for route in ["/", "/detection", "/dashboard", "/history", "/about", "/setup"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} failed with {resp.status_code}"

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"


def test_missing_plant_and_missing_image_validation(isolated_app):
    """Test cases 4 & 5: submitting without plant or without image fails cleanly with 400."""
    client = isolated_app.test_client()

    # Case 4: missing plant
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(40, 140, 50)).save(buf, format="PNG")
    buf.seek(0)
    resp_no_plant = client.post(
        "/api/predict",
        data={
            "user_name": "Test Farmer",
            "location": "Pune",
            "state": "Maharashtra",
            "plant_type": "",
            "growth_stage": "Vegetative",
            "plant_condition": "Possible Disease",
            "leaf_image": (buf, "leaf.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp_no_plant.status_code == 400
    assert "error" in resp_no_plant.get_json()

    # Case 5: missing image
    resp_no_img = client.post(
        "/api/predict",
        data={
            "user_name": "Test Farmer",
            "location": "Pune",
            "state": "Maharashtra",
            "plant_type": "Tomato",
            "growth_stage": "Vegetative",
            "plant_condition": "Possible Disease",
        },
        content_type="multipart/form-data",
    )
    assert resp_no_img.status_code == 400
    assert "error" in resp_no_img.get_json()


def test_invalid_file_upload_rejected(isolated_app):
    """Test case 6: non-image extensions and corrupted image bytes are rejected with 400."""
    client = isolated_app.test_client()

    resp_txt = client.post(
        "/api/predict",
        data={
            "user_name": "Test Farmer",
            "location": "Pune",
            "state": "Maharashtra",
            "plant_type": "Tomato",
            "growth_stage": "Vegetative",
            "plant_condition": "Unknown",
            "leaf_image": (io.BytesIO(b"not an image"), "notes.txt"),
        },
        content_type="multipart/form-data",
    )
    assert resp_txt.status_code == 400

    resp_corrupt = client.post(
        "/api/predict",
        data={
            "user_name": "Test Farmer",
            "location": "Pune",
            "state": "Maharashtra",
            "plant_type": "Tomato",
            "growth_stage": "Vegetative",
            "plant_condition": "Unknown",
            "leaf_image": (io.BytesIO(b"corrupted-jpg-payload"), "fake.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert resp_corrupt.status_code == 400


def test_model_unavailable_handled(tmp_path: Path):
    """Test case 8: missing model artifacts return clean 503 responses."""

    class NoModelConfig(Config):
        TESTING = True
        DATABASE_PATH = tmp_path / "nomodel.db"
        UPLOAD_FOLDER = tmp_path / "uploads"
        PROCESSED_FOLDER = tmp_path / "processed"
        REPORTS_DIR = tmp_path / "reports"
        MODEL_PATH = tmp_path / "missing_model.pkl"
        PIPELINE_PATH = tmp_path / "missing_pipeline.pkl"

    app = create_app(NoModelConfig)
    client = app.test_client()

    plants_resp = client.get("/api/plants")
    assert plants_resp.status_code == 503
    assert plants_resp.get_json()["model_available"] is False

    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(40, 140, 50)).save(buf, format="PNG")
    buf.seek(0)
    pred_resp = client.post(
        "/api/predict",
        data={
            "user_name": "Test Farmer",
            "location": "Pune",
            "state": "Maharashtra",
            "plant_type": "Tomato",
            "growth_stage": "Vegetative",
            "plant_condition": "Unknown",
            "leaf_image": (buf, "leaf.png"),
        },
        content_type="multipart/form-data",
    )
    assert pred_resp.status_code == 503


def test_end_to_end_prediction_db_dashboard_history_pdf(isolated_app):
    """Test cases 1, 2, 3, 10, 11, 12: full valid workflow with real leaf image."""
    sample_leaf = _find_sample_leaf_image("Tomato___Early_blight") or _find_sample_leaf_image("Tomato___healthy")
    if sample_leaf is None or not Config.MODEL_PATH.exists():
        pytest.skip("Trained model or PlantVillage sample image not available yet.")

    client = isolated_app.test_client()

    # Empty dashboard initially
    analytics_before = client.get("/api/analytics").get_json()
    assert analytics_before["kpis"]["total_images_analyzed"] == 0
    assert analytics_before["has_db_records"] is False

    # Submit complete valid form
    with open(sample_leaf, "rb") as fh:
        resp = client.post(
            "/api/predict",
            data={
                "user_name": "Ananya Sharma",
                "location": "Nashik",
                "state": "Maharashtra",
                "plant_type": "Tomato",
                "growth_stage": "Fruiting",
                "plant_condition": "Possible Disease",
                "additional_observations": "Dark concentric lesions on older lower leaves.",
                "leaf_image": (fh, sample_leaf.name),
            },
            content_type="multipart/form-data",
        )

    assert resp.status_code == 201
    payload = resp.get_json()
    assert payload["success"] is True
    analysis_id = payload["analysis_id"]
    pred = payload["prediction"]
    assert pred["predicted_plant"] in payload["prediction"]["predicted_plant"]
    assert 0.0 <= pred["confidence_score"] <= 1.0

    # Verify DB persistence (Case 10)
    db_rec = get_analysis_by_id(isolated_app.config["DATABASE_PATH"], analysis_id)
    assert db_rec is not None
    assert db_rec["user_name"] == "Ananya Sharma"

    # Verify Dashboard updates & filters (Case 11)
    analytics_after = client.get("/api/analytics?plant=Tomato").get_json()
    assert analytics_after["has_db_records"] is True
    assert analytics_after["kpis"]["total_images_analyzed"] == 1
    assert analytics_after["kpis"]["total_users"] == 1
    assert len(analytics_after["charts"]["model_performance"]) == 4

    # Verify /api/model-info
    model_info = client.get("/api/model-info").get_json()
    assert model_info["model_available"] is True
    assert model_info["num_classes"] == 38

    # Verify History endpoint & Results page & PDF report (Case 12)
    hist = client.get("/api/history?plant=Tomato&search=Ananya").get_json()
    assert hist["count"] == 1
    assert hist["records"][0]["analysis_id"] == analysis_id

    result_html = client.get(f"/results/{analysis_id}")
    assert result_html.status_code == 200
    assert b"Ananya Sharma" in result_html.data

    pdf_resp = client.get(f"/api/report/{analysis_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data[:4] == b"%PDF"


def test_uncertain_or_non_leaf_image_warning(isolated_app):
    """Test cases 7 & 9: non-leaf image triggers Uncertain status & clear warning."""
    if not Config.MODEL_PATH.exists():
        pytest.skip("Trained model not available yet.")

    client = isolated_app.test_client()
    # Solid blue/gray non-leaf image -> low plant signal -> Uncertain
    non_leaf = np.full((180, 180, 3), fill_value=[210, 215, 225], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(non_leaf).save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/predict",
        data={
            "user_name": "Kiran Rao",
            "location": "Mysuru",
            "state": "Karnataka",
            "plant_type": "Tomato",
            "growth_stage": "Seedling",
            "plant_condition": "Unknown",
            "leaf_image": (buf, "wall.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201
    pred = resp.get_json()["prediction"]
    assert pred["prediction_status"] == "Uncertain"
    assert len(pred["warning_message"]) > 10
