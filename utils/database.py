"""SQLite persistence layer for prediction history and user feedback."""

import base64
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from config import DB_PATH


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize the predictions table if it does not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                predicted_digit INTEGER NOT NULL,
                predicted_text TEXT,
                confidence REAL NOT NULL,
                digit_confidences TEXT,
                inference_time_ms REAL NOT NULL,
                input_type TEXT NOT NULL,
                mode TEXT DEFAULT 'single',
                thumbnail_b64 TEXT NOT NULL,
                feedback_status TEXT DEFAULT 'unreviewed',
                correct_digit INTEGER
            )
            """
        )
        # Safe migration for existing databases
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "predicted_text" not in existing_cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN predicted_text TEXT")
        if "digit_confidences" not in existing_cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN digit_confidences TEXT")
        if "mode" not in existing_cols:
            conn.execute("ALTER TABLE predictions ADD COLUMN mode TEXT DEFAULT 'single'")
        conn.commit()


def format_local_timestamp(iso_ts: str) -> str:
    """Convert an ISO UTC timestamp string to the user's local timezone."""
    try:
        dt = datetime.fromisoformat(iso_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return iso_ts[:19].replace("T", " ")


def encode_thumbnail(image_28x28: np.ndarray) -> str:
    """Encode a 28x28 uint8 image as a base64 PNG string."""
    pil_img = Image.fromarray(image_28x28.astype(np.uint8), mode="L")
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def insert_prediction(
    predicted_digit: int,
    confidence: float,
    inference_time_ms: float,
    input_type: str,
    thumbnail_img: np.ndarray,
    predicted_text: Optional[str] = None,
    digit_confidences: Optional[List[float]] = None,
    mode: str = "single",
    db_path: Path = DB_PATH,
) -> int:
    """Insert a new prediction record and return its ID."""
    init_db(db_path)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    thumbnail_b64 = encode_thumbnail(thumbnail_img)
    text_val = predicted_text if predicted_text is not None else str(predicted_digit)
    confs_json = json.dumps(digit_confidences) if digit_confidences is not None else None

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                timestamp, predicted_digit, predicted_text, confidence, digit_confidences,
                inference_time_ms, input_type, mode, thumbnail_b64, feedback_status, correct_digit
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', NULL)
            """,
            (
                timestamp,
                int(predicted_digit),
                text_val,
                float(confidence),
                confs_json,
                float(inference_time_ms),
                str(input_type),
                str(mode),
                thumbnail_b64,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_feedback(
    prediction_id: int,
    is_correct: bool,
    correct_digit: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> None:
    """Update user feedback for a prediction record."""
    init_db(db_path)
    status = "correct" if is_correct else "incorrect"
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE predictions
            SET feedback_status = ?, correct_digit = ?
            WHERE id = ?
            """,
            (status, int(correct_digit) if correct_digit is not None else None, int(prediction_id)),
        )
        conn.commit()


def fetch_predictions(
    digit_filter: Optional[int] = None,
    input_type_filter: Optional[str] = None,
    min_confidence: float = 0.0,
    sort_desc: bool = True,
    limit: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, Any]]:
    """Query prediction records with optional filters."""
    init_db(db_path)
    query = "SELECT * FROM predictions WHERE confidence >= ?"
    params: List[Any] = [float(min_confidence)]

    if digit_filter is not None:
        query += " AND predicted_digit = ?"
        params.append(int(digit_filter))

    if input_type_filter and input_type_filter != "All":
        query += " AND input_type = ?"
        params.append(input_type_filter.lower())

    order = "DESC" if sort_desc else "ASC"
    query += f" ORDER BY id {order}"

    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def get_prediction_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Return aggregate statistics for the Overview dashboard."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                AVG(inference_time_ms) AS avg_inference_ms,
                AVG(confidence) AS avg_confidence
            FROM predictions
            """
        ).fetchone()
        return {
            "total_predictions": int(row["total_predictions"] or 0),
            "avg_inference_ms": float(row["avg_inference_ms"] or 0.0),
            "avg_confidence": float(row["avg_confidence"] or 0.0),
        }


def delete_prediction(prediction_id: int, db_path: Path = DB_PATH) -> None:
    """Delete a single prediction record by ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM predictions WHERE id = ?", (int(prediction_id),))
        conn.commit()


def clear_predictions(db_path: Path = DB_PATH) -> None:
    """Delete all prediction records."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM predictions")
        conn.commit()
