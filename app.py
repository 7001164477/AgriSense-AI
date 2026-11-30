"""Main Flask entry point and REST API for SmartAgri AI."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from src.analytics_service import build_analytics_payload
from src.database import (
    create_user_and_analysis,
    get_analysis_by_id,
    get_model_evaluations,
    init_db,
    list_analyses,
    upsert_model_evaluations,
)
from src.disease_knowledge import get_recommendations, parse_plantvillage_label
from src.feature_extraction import extract_features_from_processed, features_dict_to_vector
from src.image_processing import (
    process_leaf_image,
    save_processing_artifacts,
    summarize_visual_quality,
)
from src.pdf_report import generate_analysis_pdf


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Return True if filename has a supported image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def _export_prediction_history_csv(db_path: Path, csv_path: Path) -> None:
    """Sync completed SQLite predictions to dataset/processed/prediction_history.csv."""
    rows = list_analyses(db_path)
    export_rows = [
        {
            "analysis_id": r["analysis_id"],
            "user_name": r["user_name"],
            "location": r["location"],
            "state": r["state"],
            "plant_type": r["plant_type"],
            "predicted_plant": r["predicted_plant"],
            "predicted_disease": r["predicted_disease"],
            "prediction_status": r["prediction_status"],
            "confidence_score": r["confidence_score"],
            "analysis_date": r["analysis_date"],
        }
        for r in rows
    ]
    pd.DataFrame(export_rows).to_csv(csv_path, index=False)


def create_app(config_class: type[Config] = Config) -> Flask:
    """Create and configure the SmartAgri AI Flask application."""
    config_class.ensure_directories()
    init_db(config_class.DATABASE_PATH)

    app = Flask(__name__)
    app.config.from_object(config_class)
    app.config["UPLOAD_FOLDER"] = str(config_class.UPLOAD_FOLDER)

    def load_model_bundle() -> tuple[Any, dict[str, Any]] | tuple[None, None]:
        """Load trained classifier and preprocessing pipeline from disk."""
        if not config_class.MODEL_PATH.exists() or not config_class.PIPELINE_PATH.exists():
            return None, None
        model = joblib.load(config_class.MODEL_PATH)
        pipeline = joblib.load(config_class.PIPELINE_PATH)
        return model, pipeline

    # Sync model evaluations into SQLite on startup if available
    _, initial_pipeline = load_model_bundle()
    if initial_pipeline and initial_pipeline.get("model_evaluations"):
        upsert_model_evaluations(config_class.DATABASE_PATH, initial_pipeline["model_evaluations"])

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        max_mb = config_class.MAX_CONTENT_LENGTH // (1024 * 1024)
        return jsonify({"error": f"Uploaded file exceeds maximum allowed size of {max_mb} MB."}), 413

    # ------------------------------------------------------------------
    # Frontend Page Routes
    # ------------------------------------------------------------------
    @app.route("/", methods=["GET"])
    def index_page():
        _, pipeline = load_model_bundle()
        supported_plants = pipeline.get("supported_plants", []) if pipeline else []
        model_name = pipeline.get("best_model_name", "ML Classifier") if pipeline else "Training Required"
        return render_template(
            "index.html",
            active_page="overview",
            supported_plants=supported_plants,
            model_name=model_name,
        )

    @app.route("/detection", methods=["GET"])
    def detection_page():
        _, pipeline = load_model_bundle()
        supported_plants = pipeline.get("supported_plants", []) if pipeline else []
        return render_template(
            "detection.html",
            active_page="detection",
            supported_plants=supported_plants,
        )

    @app.route("/results/<int:analysis_id>", methods=["GET"])
    def results_page(analysis_id: int):
        record = get_analysis_by_id(config_class.DATABASE_PATH, analysis_id)
        if record is None:
            return render_template(
                "results.html",
                active_page="detection",
                record=None,
                error_message=f"Analysis record #{analysis_id} was not found.",
            ), 404
        return render_template(
            "results.html",
            active_page="detection",
            record=record,
            error_message=None,
        )

    @app.route("/dashboard", methods=["GET"])
    def dashboard_page():
        _, pipeline = load_model_bundle()
        supported_plants = pipeline.get("supported_plants", []) if pipeline else []
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            supported_plants=supported_plants,
        )

    @app.route("/history", methods=["GET"])
    def history_page():
        _, pipeline = load_model_bundle()
        supported_plants = pipeline.get("supported_plants", []) if pipeline else []
        return render_template(
            "history.html",
            active_page="history",
            supported_plants=supported_plants,
        )

    @app.route("/about", methods=["GET"])
    def about_page():
        _, pipeline = load_model_bundle()
        return render_template(
            "about.html",
            active_page="about",
            pipeline=pipeline,
        )

    @app.route("/setup", methods=["GET"])
    def setup_page():
        return render_template("setup.html", active_page="setup")

    # ------------------------------------------------------------------
    # REST API Endpoints
    # ------------------------------------------------------------------
    @app.route("/api/health", methods=["GET"])
    def health_check():
        """Return application health and environment readiness status."""
        model_ready = config_class.MODEL_PATH.exists() and config_class.PIPELINE_PATH.exists()
        return jsonify(
            {
                "status": "ok",
                "service": "SmartAgri AI - Plant Disease Detection",
                "stage": 16,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_loaded": model_ready,
                "database_exists": config_class.DATABASE_PATH.exists(),
            }
        ), 200

    @app.route("/api/plants", methods=["GET"])
    def get_supported_plants():
        """Return plant categories supported by the trained ML model."""
        _, pipeline = load_model_bundle()
        if pipeline is None:
            return jsonify(
                {
                    "model_available": False,
                    "plants": [],
                    "classes": [],
                    "message": "Trained model is not available yet.",
                }
            ), 503

        return jsonify(
            {
                "model_available": True,
                "plants": pipeline.get("supported_plants", []),
                "classes": pipeline.get("class_labels", []),
                "best_model_name": pipeline.get("best_model_name", ""),
            }
        ), 200

    @app.route("/api/model-info", methods=["GET"])
    def get_model_info():
        """Return trained model details and evaluation comparison metrics."""
        _, pipeline = load_model_bundle()
        evaluations = get_model_evaluations(config_class.DATABASE_PATH)
        if pipeline is None:
            return jsonify(
                {
                    "model_available": False,
                    "best_model_name": None,
                    "evaluations": evaluations,
                    "error": "Trained model file not found.",
                }
            ), 503

        if not evaluations:
            evaluations = pipeline.get("model_evaluations", [])

        return jsonify(
            {
                "model_available": True,
                "best_model_name": pipeline.get("best_model_name"),
                "dataset_source": pipeline.get("dataset_source", "PlantVillage"),
                "num_classes": len(pipeline.get("class_labels", [])),
                "supported_plants": pipeline.get("supported_plants", []),
                "num_training_samples": pipeline.get("num_training_samples", 0),
                "num_test_samples": pipeline.get("num_test_samples", 0),
                "evaluations": evaluations,
            }
        ), 200

    @app.route("/api/predict", methods=["POST"])
    def predict_disease():
        """Validate inputs, process leaf image, extract features, run ML prediction, and save to SQLite."""
        model, pipeline = load_model_bundle()
        if model is None or pipeline is None:
            return jsonify(
                {
                    "error": "Machine learning model is currently unavailable. Please train the model before running predictions."
                }
            ), 503

        user_name = (request.form.get("user_name") or "").strip()
        location = (request.form.get("location") or "").strip()
        state = (request.form.get("state") or "").strip()
        plant_type = (request.form.get("plant_type") or "").strip()
        growth_stage = (request.form.get("growth_stage") or "").strip()
        plant_condition = (request.form.get("plant_condition") or "").strip()
        additional_observations = (request.form.get("additional_observations") or "").strip()

        missing_fields = []
        if not user_name:
            missing_fields.append("User Name")
        if not location:
            missing_fields.append("Location / Region")
        if not state:
            missing_fields.append("State")
        if not plant_type:
            missing_fields.append("Plant Category")
        if not growth_stage:
            missing_fields.append("Plant Growth Stage")
        if not plant_condition:
            missing_fields.append("Plant Condition")

        if missing_fields:
            return jsonify(
                {"error": f"Please complete all required fields: {', '.join(missing_fields)}."}
            ), 400

        supported_plants = pipeline.get("supported_plants", [])
        supported_map = {p.lower(): p for p in supported_plants}
        if plant_type.lower() not in supported_map:
            return jsonify(
                {
                    "error": f"Plant '{plant_type}' is not supported by the trained model. "
                    f"Supported plants: {', '.join(supported_plants)}."
                }
            ), 400
        canonical_plant = supported_map[plant_type.lower()]

        if "leaf_image" not in request.files:
            return jsonify({"error": "No leaf image file was uploaded."}), 400

        uploaded_file = request.files["leaf_image"]
        if not uploaded_file or not uploaded_file.filename:
            return jsonify({"error": "Please select a leaf image file to upload."}), 400

        if not allowed_file(uploaded_file.filename, config_class.ALLOWED_EXTENSIONS):
            return jsonify(
                {"error": "Unsupported file format. Please upload a JPG, JPEG, or PNG leaf image."}
            ), 400

        safe_orig = secure_filename(uploaded_file.filename)
        ext = safe_orig.rsplit(".", 1)[1].lower()
        unique_stem = f"leaf_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        saved_filename = f"{unique_stem}.{ext}"
        upload_path = config_class.UPLOAD_FOLDER / saved_filename
        uploaded_file.save(upload_path)

        try:
            processed = process_leaf_image(upload_path, target_size=config_class.IMAGE_SIZE)
        except ValueError as exc:
            upload_path.unlink(missing_ok=True)
            return jsonify({"error": f"Invalid image upload: {exc}"}), 400

        visual_diag = summarize_visual_quality(processed)
        features = extract_features_from_processed(processed)
        artifact_names = save_processing_artifacts(
            processed, config_class.PROCESSED_FOLDER, unique_stem
        )

        scaler = pipeline["scaler"]
        label_encoder = pipeline["label_encoder"]
        feature_vec = features_dict_to_vector(features).reshape(1, -1)
        feature_scaled = scaler.transform(feature_vec)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(feature_scaled)[0]
        else:
            pred_idx = int(model.predict(feature_scaled)[0])
            probabilities = [1.0 if i == pred_idx else 0.0 for i in range(len(label_encoder.classes_))]

        best_idx = int(max(range(len(probabilities)), key=lambda i: probabilities[i]))
        confidence_score = float(probabilities[best_idx])
        raw_class = str(label_encoder.inverse_transform([best_idx])[0])
        predicted_plant, predicted_disease, is_healthy = parse_plantvillage_label(raw_class)

        # Evaluate plant-scoped probability for mismatch & unsupported leaf detection
        plant_indices = [
            i
            for i, cls_name in enumerate(label_encoder.classes_)
            if parse_plantvillage_label(str(cls_name))[0].lower() == canonical_plant.lower()
        ]
        selected_plant_prob_sum = float(sum(probabilities[i] for i in plant_indices))

        warnings: list[str] = []
        if visual_diag["plant_signal_pct"] < config_class.MIN_LEAF_SIGNAL_PCT:
            prediction_status = "Uncertain"
            predicted_disease = "Uncertain (Low Leaf Signal)"
            warnings.append(
                f"Low foliage color signal ({visual_diag['plant_signal_pct']:.1f}%). "
                "The uploaded image may not clearly show a plant leaf."
            )
        elif confidence_score < config_class.CONFIDENCE_THRESHOLD:
            prediction_status = "Uncertain"
            predicted_disease = f"Uncertain (Closest: {predicted_disease})"
            warnings.append(
                f"Model confidence ({confidence_score * 100:.1f}%) is below the "
                f"{config_class.CONFIDENCE_THRESHOLD * 100:.0f}% reliability threshold. "
                "This sample may represent an unsupported crop, lighting artifact, or early ambiguous symptoms."
            )
        elif predicted_plant.lower() != canonical_plant.lower():
            if selected_plant_prob_sum < 0.25 and confidence_score < 0.72:
                prediction_status = "Uncertain"
                predicted_disease = f"Uncertain ({predicted_plant} - {predicted_disease})"
            else:
                prediction_status = "Healthy" if is_healthy else "Diseased"
            warnings.append(
                f"Plant selection mismatch: you selected '{canonical_plant}', while the image features "
                f"matched '{predicted_plant}' ({confidence_score * 100:.1f}% confidence). "
                "Please verify the selected crop or upload a clearer leaf image."
            )
        else:
            prediction_status = "Healthy" if is_healthy else "Diseased"

        warning_message = " ".join(warnings)
        recommendations = get_recommendations(predicted_plant, predicted_disease, prediction_status)

        analysis_id = create_user_and_analysis(
            config_class.DATABASE_PATH,
            user_name=user_name,
            location=location,
            state=state,
            plant_type=canonical_plant,
            growth_stage=growth_stage,
            plant_condition=plant_condition,
            additional_observations=additional_observations,
            image_filename=saved_filename,
            processed_filename=artifact_names["processed_image"],
            segmented_filename=artifact_names["segmented_image"],
            predicted_plant=predicted_plant,
            predicted_disease=predicted_disease,
            prediction_status=prediction_status,
            confidence_score=round(confidence_score, 4),
            green_pct=round(features["green_pct"], 2),
            yellow_pct=round(features["yellow_pct"], 2),
            brown_pct=round(features["brown_pct"], 2),
            features={k: round(float(v), 4) for k, v in features.items()},
            recommendations=recommendations,
            warning_message=warning_message,
        )

        _export_prediction_history_csv(
            config_class.DATABASE_PATH,
            config_class.ANALYTICS_DIR / "prediction_history.csv",
        )

        record = get_analysis_by_id(config_class.DATABASE_PATH, analysis_id)
        return jsonify(
            {
                "success": True,
                "analysis_id": analysis_id,
                "redirect_url": f"/results/{analysis_id}",
                "prediction": record,
                "visual_diagnostics": visual_diag,
            }
        ), 201

    @app.route("/api/analytics", methods=["GET"])
    def get_analytics():
        """Return aggregated dashboard KPIs and Plotly chart datasets."""
        plant = (request.args.get("plant") or "").strip()
        start_date = (request.args.get("start_date") or "").strip()
        end_date = (request.args.get("end_date") or "").strip()

        payload = build_analytics_payload(
            db_path=config_class.DATABASE_PATH,
            pipeline_path=config_class.PIPELINE_PATH,
            analytics_dir=config_class.ANALYTICS_DIR,
            plant=plant,
            start_date=start_date,
            end_date=end_date,
        )
        return jsonify(payload), 200

    @app.route("/api/history", methods=["GET"])
    def get_history():
        """Return filtered detection history records."""
        search = (request.args.get("search") or "").strip()
        plant = (request.args.get("plant") or "").strip()
        disease = (request.args.get("disease") or "").strip()
        start_date = (request.args.get("start_date") or "").strip()
        end_date = (request.args.get("end_date") or "").strip()

        records = list_analyses(
            config_class.DATABASE_PATH,
            search=search,
            plant=plant,
            disease=disease,
            start_date=start_date,
            end_date=end_date,
        )
        distinct_diseases = sorted(
            {r["predicted_disease"] for r in list_analyses(config_class.DATABASE_PATH)}
        )
        return jsonify(
            {
                "count": len(records),
                "records": records,
                "available_diseases": distinct_diseases,
            }
        ), 200

    @app.route("/api/history/<int:analysis_id>", methods=["GET"])
    def get_history_item(analysis_id: int):
        """Return a single analysis record JSON."""
        record = get_analysis_by_id(config_class.DATABASE_PATH, analysis_id)
        if record is None:
            return jsonify({"error": f"Analysis record #{analysis_id} not found."}), 404
        return jsonify({"record": record}), 200

    @app.route("/api/report/<int:analysis_id>/pdf", methods=["GET"])
    def download_report_pdf(analysis_id: int):
        """Generate and serve the downloadable PDF report for an analysis record."""
        record = get_analysis_by_id(config_class.DATABASE_PATH, analysis_id)
        if record is None:
            return jsonify({"error": f"Analysis record #{analysis_id} not found."}), 404

        pdf_path = config_class.REPORTS_DIR / f"SmartAgri_Report_{analysis_id}.pdf"
        generate_analysis_pdf(
            record=record,
            output_pdf_path=pdf_path,
            upload_folder=config_class.UPLOAD_FOLDER,
            processed_folder=config_class.PROCESSED_FOLDER,
        )
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=f"SmartAgri_Report_{analysis_id}.pdf",
            mimetype="application/pdf",
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
