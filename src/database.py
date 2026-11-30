"""SQLite database schema and data access helpers for SmartAgri AI."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Create a SQLite connection with row dictionary access and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path) -> None:
    """Initialize required SQLite tables if they do not exist."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_name TEXT NOT NULL,
                location TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                plant_type TEXT NOT NULL,
                growth_stage TEXT NOT NULL,
                plant_condition TEXT NOT NULL,
                additional_observations TEXT DEFAULT '',
                image_filename TEXT NOT NULL,
                processed_filename TEXT DEFAULT '',
                segmented_filename TEXT DEFAULT '',
                predicted_plant TEXT NOT NULL,
                predicted_disease TEXT NOT NULL,
                prediction_status TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                green_pct REAL NOT NULL,
                yellow_pct REAL NOT NULL,
                brown_pct REAL NOT NULL,
                features_json TEXT NOT NULL,
                recommendations_json TEXT NOT NULL,
                warning_message TEXT DEFAULT '',
                analysis_date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS model_evaluations (
                eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL UNIQUE,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                cv_mean_accuracy REAL DEFAULT 0.0,
                is_best INTEGER DEFAULT 0,
                evaluated_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def create_user_and_analysis(
    db_path: str | Path,
    *,
    user_name: str,
    location: str,
    state: str,
    plant_type: str,
    growth_stage: str,
    plant_condition: str,
    additional_observations: str,
    image_filename: str,
    processed_filename: str,
    segmented_filename: str,
    predicted_plant: str,
    predicted_disease: str,
    prediction_status: str,
    confidence_score: float,
    green_pct: float,
    yellow_pct: float,
    brown_pct: float,
    features: dict[str, float],
    recommendations: dict[str, Any],
    warning_message: str = "",
) -> int:
    """Persist user record and completed leaf analysis record, returning analysis_id."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        # Reuse existing user row with exact same normalized name/location/state so Total Users is accurate
        existing = conn.execute(
            """
            SELECT user_id FROM users
            WHERE LOWER(TRIM(user_name)) = LOWER(TRIM(?))
              AND LOWER(TRIM(location)) = LOWER(TRIM(?))
              AND LOWER(TRIM(state)) = LOWER(TRIM(?))
            LIMIT 1
            """,
            (user_name, location, state),
        ).fetchone()

        if existing:
            user_id = int(existing["user_id"])
        else:
            cur = conn.execute(
                """
                INSERT INTO users (user_name, location, state, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_name.strip(), location.strip(), state.strip(), now_iso),
            )
            user_id = int(cur.lastrowid)

        cur = conn.execute(
            """
            INSERT INTO analyses (
                user_id, plant_type, growth_stage, plant_condition, additional_observations,
                image_filename, processed_filename, segmented_filename,
                predicted_plant, predicted_disease, prediction_status, confidence_score,
                green_pct, yellow_pct, brown_pct, features_json, recommendations_json,
                warning_message, analysis_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                plant_type,
                growth_stage,
                plant_condition,
                additional_observations.strip(),
                image_filename,
                processed_filename,
                segmented_filename,
                predicted_plant,
                predicted_disease,
                prediction_status,
                float(confidence_score),
                float(green_pct),
                float(yellow_pct),
                float(brown_pct),
                json.dumps(features),
                json.dumps(recommendations),
                warning_message,
                now_iso,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def upsert_model_evaluations(db_path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Store model evaluation comparison results in SQLite."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        for row in rows:
            conn.execute(
                """
                INSERT INTO model_evaluations (
                    model_name, accuracy, precision_score, recall_score, f1_score,
                    cv_mean_accuracy, is_best, evaluated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name) DO UPDATE SET
                    accuracy = excluded.accuracy,
                    precision_score = excluded.precision_score,
                    recall_score = excluded.recall_score,
                    f1_score = excluded.f1_score,
                    cv_mean_accuracy = excluded.cv_mean_accuracy,
                    is_best = excluded.is_best,
                    evaluated_at = excluded.evaluated_at
                """,
                (
                    row["model_name"],
                    float(row["accuracy"]),
                    float(row["precision"]),
                    float(row["recall"]),
                    float(row["f1_score"]),
                    float(row.get("cv_mean_accuracy", 0.0)),
                    1 if row.get("is_best") else 0,
                    now_iso,
                ),
            )
        conn.commit()


def get_model_evaluations(db_path: str | Path) -> list[dict[str, Any]]:
    """Fetch stored model evaluation rows sorted by F1-score descending."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT model_name, accuracy, precision_score AS precision,
                   recall_score AS recall, f1_score, cv_mean_accuracy, is_best, evaluated_at
            FROM model_evaluations
            ORDER BY f1_score DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def _row_to_analysis_dict(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["features"] = json.loads(item.pop("features_json", "{}"))
    item["recommendations"] = json.loads(item.pop("recommendations_json", "{}"))
    return item


def get_analysis_by_id(db_path: str | Path, analysis_id: int) -> dict[str, Any] | None:
    """Fetch a single joined analysis + user record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT a.*, u.user_name, u.location, u.state
            FROM analyses a
            JOIN users u ON a.user_id = u.user_id
            WHERE a.analysis_id = ?
            """,
            (analysis_id,),
        ).fetchone()
    return _row_to_analysis_dict(row) if row else None


def list_analyses(
    db_path: str | Path,
    *,
    search: str = "",
    plant: str = "",
    disease: str = "",
    start_date: str = "",
    end_date: str = "",
) -> list[dict[str, Any]]:
    """Query analysis history records with optional search, plant, disease, and date filters."""
    clauses = ["1=1"]
    params: list[Any] = []

    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append(
            "(u.user_name LIKE ? OR u.location LIKE ? OR u.state LIKE ? "
            "OR a.plant_type LIKE ? OR a.predicted_disease LIKE ?)"
        )
        params.extend([like, like, like, like, like])

    if plant.strip():
        clauses.append("LOWER(a.plant_type) = LOWER(?)")
        params.append(plant.strip())

    if disease.strip():
        clauses.append("LOWER(a.predicted_disease) = LOWER(?)")
        params.append(disease.strip())

    if start_date.strip():
        clauses.append("substr(a.analysis_date, 1, 10) >= ?")
        params.append(start_date.strip())

    if end_date.strip():
        clauses.append("substr(a.analysis_date, 1, 10) <= ?")
        params.append(end_date.strip())

    sql = f"""
        SELECT a.*, u.user_name, u.location, u.state
        FROM analyses a
        JOIN users u ON a.user_id = u.user_id
        WHERE {' AND '.join(clauses)}
        ORDER BY a.analysis_id DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_analysis_dict(r) for r in rows]
