"""End-to-end dataset preparation, cleaning, feature extraction, and ML training pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import Config
from src.database import init_db, upsert_model_evaluations
from src.disease_knowledge import parse_plantvillage_label
from src.feature_extraction import (
    COLOR_FEATURE_NAMES,
    FEATURE_NAMES,
    SHAPE_FEATURE_NAMES,
    TEXTURE_FEATURE_NAMES,
    extract_features_from_path,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_class_root(dataset_dir: Path) -> Path:
    """Locate the directory containing Plant___Disease subdirectories."""
    for candidate in [
        dataset_dir / "PlantVillage-Repo" / "raw" / "color",
        dataset_dir / "raw" / "color",
        dataset_dir / "color",
        dataset_dir,
    ]:
        if candidate.is_dir():
            subdirs = [d for d in candidate.iterdir() if d.is_dir() and not d.name.startswith(".")]
            if len(subdirs) >= 2:
                has_images = any(
                    f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
                    for d in subdirs[:3]
                    for f in d.iterdir()
                )
                if has_images:
                    return candidate
    raise FileNotFoundError(
        f"Could not find class image directories under {dataset_dir}. "
        "Please place PlantVillage class folders in dataset/."
    )


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_one(task: tuple[str, str]) -> dict[str, Any] | None:
    """Worker function for parallel feature extraction."""
    img_path_str, raw_label = task
    try:
        features, _ = extract_features_from_path(img_path_str, target_size=Config.IMAGE_SIZE)
        plant_name, disease_name, is_healthy = parse_plantvillage_label(raw_label)
        row: dict[str, Any] = {
            "image_path": img_path_str,
            "raw_label": raw_label,
            "plant_name": plant_name,
            "disease_name": disease_name,
            "is_healthy": int(is_healthy),
        }
        row.update(features)
        return row
    except Exception:
        return None


def prepare_and_train(
    max_per_class: int = 200,
    test_size: float = 0.2,
    random_state: int = 42,
    workers: int = 4,
) -> dict[str, Any]:
    """Run cleaning, deduplication, feature extraction, model training, evaluation, and saving."""
    Config.ensure_directories()
    init_db(Config.DATABASE_PATH)

    class_root = find_class_root(Config.DATASET_DIR)
    print(f"[INFO] Using dataset root: {class_root}")

    class_dirs = sorted(
        [d for d in class_root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )

    seen_hashes: set[str] = set()
    summary_rows: list[dict[str, Any]] = []
    sampled_tasks: list[tuple[str, str]] = []
    rng = np.random.default_rng(random_state)

    for class_dir in class_dirs:
        raw_label = class_dir.name
        plant_name, disease_name, is_healthy = parse_plantvillage_label(raw_label)
        files = sorted(
            [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
        )
        raw_count = len(files)
        unique_files: list[Path] = []
        for f in files:
            digest = _file_sha256(f)
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                unique_files.append(f)

        clean_count = len(unique_files)
        if clean_count == 0:
            continue

        if max_per_class > 0 and clean_count > max_per_class:
            chosen_idx = rng.choice(clean_count, size=max_per_class, replace=False)
            chosen_files = [unique_files[int(i)] for i in sorted(chosen_idx)]
        else:
            chosen_files = unique_files

        for cf in chosen_files:
            sampled_tasks.append((str(cf), raw_label))

        summary_rows.append(
            {
                "raw_label": raw_label,
                "plant_name": plant_name,
                "disease_name": disease_name,
                "is_healthy": int(is_healthy),
                "raw_count": raw_count,
                "clean_count": clean_count,
                "sampled_count": len(chosen_files),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(Config.ANALYTICS_DIR / "dataset_summary.csv", index=False)

    total_clean = int(summary_df["clean_count"].sum())
    dist_df = summary_df[
        ["raw_label", "plant_name", "disease_name", "is_healthy", "clean_count"]
    ].copy()
    dist_df = dist_df.rename(columns={"clean_count": "image_count"})
    dist_df["pct_share"] = (dist_df["image_count"] / max(total_clean, 1) * 100.0).round(2)
    dist_df.to_csv(Config.ANALYTICS_DIR / "disease_distribution.csv", index=False)

    print(
        f"[INFO] Discovered {len(summary_df)} classes, {total_clean} deduplicated images. "
        f"Extracting features for {len(sampled_tasks)} sampled images..."
    )

    extracted_rows: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(_extract_one, sampled_tasks, chunksize=24):
                if item is not None:
                    extracted_rows.append(item)
    else:
        for t in sampled_tasks:
            item = _extract_one(t)
            if item is not None:
                extracted_rows.append(item)

    df = pd.DataFrame(extracted_rows)
    if df.empty or df["raw_label"].nunique() < 2:
        raise RuntimeError("Insufficient extracted feature records to train classifiers.")

    print(f"[INFO] Extracted feature matrix shape: {df.shape}")

    # Save key feature correlation matrix for analytics dashboard
    corr_cols = COLOR_FEATURE_NAMES[:15] + TEXTURE_FEATURE_NAMES + SHAPE_FEATURE_NAMES
    corr_df = df[corr_cols].corr().round(4)
    corr_df.to_csv(Config.ANALYTICS_DIR / "feature_correlation.csv")

    # Encode labels and stratified train-test split
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float64)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["raw_label"].to_numpy())

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=random_state, stratify=y
    )

    df["split"] = "train"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"
    df.to_csv(Config.ANALYTICS_DIR / "extracted_features.csv", index=False)

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    model_specs = [
        (
            "Random Forest",
            RandomForestClassifier(random_state=random_state, n_jobs=-1, class_weight="balanced"),
            {
                "n_estimators": [150, 250],
                "max_depth": [None, 24],
                "min_samples_split": [2, 5],
            },
        ),
        (
            "Support Vector Machine",
            SVC(probability=True, random_state=random_state, class_weight="balanced"),
            {
                "C": [1.0, 5.0, 12.0],
                "kernel": ["rbf"],
                "gamma": ["scale"],
            },
        ),
        (
            "K-Nearest Neighbors",
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7],
                "weights": ["distance"],
                "metric": ["euclidean", "manhattan"],
            },
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
            {
                "max_depth": [12, 20, None],
                "min_samples_split": [2, 5],
                "criterion": ["gini", "entropy"],
            },
        ),
    ]

    evaluation_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}
    confusion_matrices: dict[str, list[list[int]]] = {}

    for model_name, estimator, param_grid in model_specs:
        print(f"[TRAIN] Tuning {model_name} with 5-fold StratifiedKFold...")
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_weighted",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train_scaled, y_train)
        best_est = search.best_estimator_
        y_pred = best_est.predict(X_test_scaled)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cv_mean = float(search.best_score_)
        cv_std = float(search.cv_results_["std_test_score"][search.best_index_])

        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[model_name] = cm.tolist()
        trained_models[model_name] = best_est

        evaluation_rows.append(
            {
                "model_name": model_name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "cv_mean_accuracy": round(cv_mean, 4),
                "cv_std_accuracy": round(cv_std, 4),
                "best_params": json.dumps(search.best_params_),
                "is_best": False,
            }
        )
        print(
            f"  -> {model_name}: Test Acc={acc:.4f}, Prec={prec:.4f}, "
            f"Rec={rec:.4f}, F1={f1:.4f}, CV F1={cv_mean:.4f}"
        )

    # Select best model by weighted F1-score (tie-break by accuracy)
    best_row = max(evaluation_rows, key=lambda r: (r["f1_score"], r["accuracy"]))
    best_model_name = best_row["model_name"]
    for row in evaluation_rows:
        row["is_best"] = row["model_name"] == best_model_name

    eval_df = pd.DataFrame(evaluation_rows).sort_values("f1_score", ascending=False)
    eval_df.to_csv(Config.ANALYTICS_DIR / "model_evaluation.csv", index=False)

    # Save confusion matrix CSV for best model
    class_labels = label_encoder.classes_.tolist()
    best_cm = confusion_matrices[best_model_name]
    cm_df = pd.DataFrame(best_cm, index=class_labels, columns=class_labels)
    cm_df.to_csv(Config.ANALYTICS_DIR / "confusion_matrix.csv")

    # Initialize empty prediction_history.csv if missing
    pred_hist_csv = Config.ANALYTICS_DIR / "prediction_history.csv"
    if not pred_hist_csv.exists():
        pd.DataFrame(
            columns=[
                "analysis_id",
                "user_name",
                "location",
                "state",
                "plant_type",
                "predicted_plant",
                "predicted_disease",
                "prediction_status",
                "confidence_score",
                "analysis_date",
            ]
        ).to_csv(pred_hist_csv, index=False)

    # Build plant metadata from classes actually present in the trained model
    class_metadata: dict[str, dict[str, Any]] = {}
    supported_plants_set: set[str] = set()
    for raw_label in class_labels:
        plant_name, disease_name, is_healthy = parse_plantvillage_label(raw_label)
        supported_plants_set.add(plant_name)
        class_metadata[raw_label] = {
            "raw_label": raw_label,
            "plant_name": plant_name,
            "disease_name": disease_name,
            "is_healthy": is_healthy,
        }

    supported_plants = sorted(supported_plants_set)
    best_model = trained_models[best_model_name]

    joblib.dump(best_model, Config.MODEL_PATH)
    pipeline_bundle = {
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_names": FEATURE_NAMES,
        "supported_plants": supported_plants,
        "class_labels": class_labels,
        "class_metadata": class_metadata,
        "best_model_name": best_model_name,
        "model_evaluations": evaluation_rows,
        "best_confusion_matrix": best_cm,
        "image_size": Config.IMAGE_SIZE,
        "dataset_source": "PlantVillage (RGB Color)",
        "num_training_samples": int(len(X_train)),
        "num_test_samples": int(len(X_test)),
    }
    joblib.dump(pipeline_bundle, Config.PIPELINE_PATH)
    upsert_model_evaluations(Config.DATABASE_PATH, evaluation_rows)

    print(f"[DONE] Best model: {best_model_name} saved to {Config.MODEL_PATH}")
    print(f"[DONE] Supported plants ({len(supported_plants)}): {', '.join(supported_plants)}")
    return pipeline_bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SmartAgri AI plant disease models.")
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare_and_train(max_per_class=args.max_per_class, workers=args.workers)
