"""Unit tests for SQLite prediction history database."""

import numpy as np

from utils.database import (
    clear_predictions,
    delete_prediction,
    fetch_predictions,
    get_prediction_stats,
    init_db,
    insert_prediction,
    update_feedback,
)


def test_database_crud(tmp_path):
    db_file = tmp_path / "test_predictions.db"
    init_db(db_file)

    img = np.zeros((28, 28), dtype=np.uint8)
    rec_id = insert_prediction(
        predicted_digit=3,
        confidence=0.98,
        inference_time_ms=12.5,
        input_type="drawing",
        thumbnail_img=img,
        db_path=db_file,
    )
    assert rec_id > 0

    rows = fetch_predictions(db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["predicted_digit"] == 3
    assert rows[0]["feedback_status"] == "unreviewed"

    update_feedback(rec_id, is_correct=False, correct_digit=8, db_path=db_file)
    rows = fetch_predictions(digit_filter=3, db_path=db_file)
    assert rows[0]["feedback_status"] == "incorrect"
    assert rows[0]["correct_digit"] == 8

    stats = get_prediction_stats(db_path=db_file)
    assert stats["total_predictions"] == 1
    assert stats["avg_inference_ms"] == 12.5

    delete_prediction(rec_id, db_path=db_file)
    assert len(fetch_predictions(db_path=db_file)) == 0

    insert_prediction(5, 0.9, 10.0, "upload", img, db_path=db_file)
    clear_predictions(db_path=db_file)
    assert len(fetch_predictions(db_path=db_file)) == 0
