"""Analytics aggregation and Plotly chart payload builder for SmartAgri AI."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config import Config
from src.database import get_connection, get_model_evaluations, list_analyses


def load_pipeline_metadata(pipeline_path: Path) -> dict[str, Any] | None:
    """Load saved preprocessing bundle metadata if available."""
    if not pipeline_path.exists():
        return None
    try:
        return joblib.load(pipeline_path)
    except Exception:
        return None


def build_analytics_payload(
    *,
    db_path: Path,
    pipeline_path: Path,
    analytics_dir: Path,
    plant: str = "",
    start_date: str = "",
    end_date: str = "",
) -> dict[str, Any]:
    """Build KPI metrics and all 10 Plotly chart datasets from SQLite & trained ML artifacts."""
    records = list_analyses(
        db_path,
        plant=plant,
        start_date=start_date,
        end_date=end_date,
    )

    pipeline_meta = load_pipeline_metadata(pipeline_path)
    supported_plants = pipeline_meta.get("supported_plants", []) if pipeline_meta else []
    class_metadata = pipeline_meta.get("class_metadata", {}) if pipeline_meta else {}
    disease_categories = sorted(
        {
            meta["disease_name"]
            for meta in class_metadata.values()
            if not meta.get("is_healthy", False)
        }
    )

    with get_connection(db_path) as conn:
        total_users_all = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    filtered_users = len({r["user_id"] for r in records}) if (plant or start_date or end_date) else total_users_all
    total_analyses = len(records)
    healthy_count = sum(1 for r in records if r["prediction_status"] == "Healthy")
    diseased_count = sum(1 for r in records if r["prediction_status"] == "Diseased")
    uncertain_count = sum(1 for r in records if r["prediction_status"] == "Uncertain")

    kpis = {
        "total_users": int(filtered_users),
        "total_images_analyzed": int(total_analyses),
        "total_plant_categories": int(len(supported_plants)),
        "total_disease_categories": int(len(disease_categories)),
        "healthy_predictions": int(healthy_count),
        "diseased_predictions": int(diseased_count),
        "uncertain_predictions": int(uncertain_count),
    }

    # 1. Healthy vs Diseased (and Uncertain if present) - Pie Chart
    status_counts = Counter(r["prediction_status"] for r in records)
    pie_labels = [k for k in ["Healthy", "Diseased", "Uncertain"] if status_counts.get(k, 0) > 0]
    pie_values = [status_counts[k] for k in pie_labels]

    # 2. Disease Category Distribution - Bar Chart
    disease_counts = Counter(
        r["predicted_disease"] for r in records if r["predicted_disease"]
    )
    top_diseases = disease_counts.most_common(12)

    # 3. Plant-wise Disease Analysis - Grouped Bar Chart
    plant_status: dict[str, dict[str, int]] = defaultdict(lambda: {"Healthy": 0, "Diseased": 0, "Uncertain": 0})
    for r in records:
        p = r["plant_type"] or r["predicted_plant"]
        st = r["prediction_status"]
        if st in plant_status[p]:
            plant_status[p][st] += 1
    plants_sorted = sorted(plant_status.keys())

    # 4. Location-wise Plant Analysis - Bar Chart (State / Region)
    loc_counts = Counter(
        f"{r['state']} ({r['location']})" if r.get("state") else r["location"]
        for r in records
    )
    top_locations = loc_counts.most_common(10)

    # 5. Disease Frequency - Donut Chart (non-healthy diseases, or all predictions if only healthy)
    non_healthy_counts = Counter(
        r["predicted_disease"]
        for r in records
        if r["prediction_status"] == "Diseased"
    )
    donut_source = non_healthy_counts if non_healthy_counts else disease_counts
    donut_items = donut_source.most_common(10)

    # 6. Detection History - Line Chart (daily counts)
    daily_total: dict[str, int] = defaultdict(int)
    daily_diseased: dict[str, int] = defaultdict(int)
    daily_healthy: dict[str, int] = defaultdict(int)
    for r in records:
        day = r["analysis_date"][:10]
        daily_total[day] += 1
        if r["prediction_status"] == "Diseased":
            daily_diseased[day] += 1
        elif r["prediction_status"] == "Healthy":
            daily_healthy[day] += 1
    days_sorted = sorted(daily_total.keys())

    # 7. Model Performance Comparison - Bar Chart
    model_evals = get_model_evaluations(db_path)
    if not model_evals and pipeline_meta:
        model_evals = pipeline_meta.get("model_evaluations", [])

    # 8. Confusion Matrix - Heatmap (aggregated at Plant level or full class level from test split)
    cm_payload: dict[str, Any] = {"labels": [], "z": [], "model_name": ""}
    if pipeline_meta and pipeline_meta.get("best_confusion_matrix"):
        raw_labels = pipeline_meta.get("class_labels", [])
        raw_cm = pipeline_meta.get("best_confusion_matrix", [])
        # For readable dashboard visualization across 38 PlantVillage classes, aggregate by Plant OR show full
        # Provide compact plant-level confusion matrix plus top class accuracy summary
        plant_list = sorted({class_metadata[lbl]["plant_name"] for lbl in raw_labels if lbl in class_metadata})
        if len(raw_labels) > 15 and plant_list:
            p_idx = {p: i for i, p in enumerate(plant_list)}
            agg = [[0 for _ in plant_list] for _ in plant_list]
            for i, actual_lbl in enumerate(raw_labels):
                ap = class_metadata[actual_lbl]["plant_name"]
                for j, pred_lbl in enumerate(raw_labels):
                    pp = class_metadata[pred_lbl]["plant_name"]
                    agg[p_idx[ap]][p_idx[pp]] += int(raw_cm[i][j])
            cm_payload = {
                "labels": plant_list,
                "z": agg,
                "model_name": pipeline_meta.get("best_model_name", "Best Model"),
                "granularity": "Plant Category (Aggregated from 38-class Test Matrix)",
            }
        else:
            cm_payload = {
                "labels": raw_labels,
                "z": raw_cm,
                "model_name": pipeline_meta.get("best_model_name", "Best Model"),
                "granularity": "Class Level",
            }

    # 9. Feature Correlation - Heatmap (from dataset/processed/feature_correlation.csv)
    corr_payload: dict[str, Any] = {"labels": [], "z": []}
    corr_csv = analytics_dir / "feature_correlation.csv"
    if corr_csv.exists():
        corr_df = pd.read_csv(corr_csv, index_col=0)
        # Keep key readable features for clean interactive heatmap
        preferred = [
            c
            for c in [
                "mean_r",
                "mean_g",
                "mean_b",
                "mean_h",
                "mean_s",
                "mean_v",
                "green_pct",
                "yellow_pct",
                "brown_pct",
                "glcm_contrast",
                "glcm_homogeneity",
                "glcm_energy",
                "glcm_correlation",
                "leaf_area",
                "aspect_ratio",
            ]
            if c in corr_df.columns
        ]
        if preferred:
            sub = corr_df.loc[preferred, preferred].round(3)
            corr_payload = {
                "labels": preferred,
                "z": sub.values.tolist(),
            }

    # 10. Color Feature Comparison - Box Plot (live DB records; falls back clearly when empty)
    box_healthy = {"green": [], "yellow": [], "brown": []}
    box_diseased = {"green": [], "yellow": [], "brown": []}
    for r in records:
        if r["prediction_status"] == "Healthy":
            box_healthy["green"].append(round(float(r["green_pct"]), 2))
            box_healthy["yellow"].append(round(float(r["yellow_pct"]), 2))
            box_healthy["brown"].append(round(float(r["brown_pct"]), 2))
        elif r["prediction_status"] == "Diseased":
            box_diseased["green"].append(round(float(r["green_pct"]), 2))
            box_diseased["yellow"].append(round(float(r["yellow_pct"]), 2))
            box_diseased["brown"].append(round(float(r["brown_pct"]), 2))

    # Also include dataset-level color feature comparison if no live records yet (labeled distinctly)
    dataset_box = {"healthy": {"green": [], "yellow": [], "brown": []}, "diseased": {"green": [], "yellow": [], "brown": []}}
    ext_csv = analytics_dir / "extracted_features.csv"
    if not records and ext_csv.exists():
        ext_df = pd.read_csv(ext_csv)
        if plant:
            ext_df = ext_df[ext_df["plant_name"].str.lower() == plant.lower()]
        h_df = ext_df[ext_df["is_healthy"] == 1].head(250)
        d_df = ext_df[ext_df["is_healthy"] == 0].head(250)
        dataset_box = {
            "healthy": {
                "green": h_df["green_pct"].round(2).tolist(),
                "yellow": h_df["yellow_pct"].round(2).tolist(),
                "brown": h_df["brown_pct"].round(2).tolist(),
            },
            "diseased": {
                "green": d_df["green_pct"].round(2).tolist(),
                "yellow": d_df["yellow_pct"].round(2).tolist(),
                "brown": d_df["brown_pct"].round(2).tolist(),
            },
        }

    return {
        "has_db_records": total_analyses > 0,
        "filters": {
            "plant": plant,
            "start_date": start_date,
            "end_date": end_date,
            "supported_plants": supported_plants,
        },
        "kpis": kpis,
        "charts": {
            "healthy_vs_diseased": {
                "labels": pie_labels,
                "values": pie_values,
            },
            "disease_distribution": {
                "labels": [d[0] for d in top_diseases],
                "values": [d[1] for d in top_diseases],
            },
            "plant_wise_analysis": {
                "plants": plants_sorted,
                "healthy": [plant_status[p]["Healthy"] for p in plants_sorted],
                "diseased": [plant_status[p]["Diseased"] for p in plants_sorted],
                "uncertain": [plant_status[p]["Uncertain"] for p in plants_sorted],
            },
            "location_analysis": {
                "locations": [loc[0] for loc in top_locations],
                "counts": [loc[1] for loc in top_locations],
            },
            "disease_frequency": {
                "labels": [d[0] for d in donut_items],
                "values": [d[1] for d in donut_items],
            },
            "detection_history": {
                "dates": days_sorted,
                "total": [daily_total[d] for d in days_sorted],
                "healthy": [daily_healthy[d] for d in days_sorted],
                "diseased": [daily_diseased[d] for d in days_sorted],
            },
            "model_performance": model_evals,
            "confusion_matrix": cm_payload,
            "feature_correlation": corr_payload,
            "color_box_plot": {
                "source": "live_records" if records else "training_dataset",
                "live": {"healthy": box_healthy, "diseased": box_diseased},
                "dataset": dataset_box,
            },
        },
    }
