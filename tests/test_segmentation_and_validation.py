"""Tests for multi-digit segmentation, invalid input rejection, and DB compatibility."""

import cv2
import numpy as np
import pandas as pd
import pytest

from config import MODEL_PATH, TEST_CSV_PATH
from utils.database import fetch_predictions, init_db, insert_prediction
from utils.model_loader import VALIDATOR_PATH
from utils.prediction import predict_multi_digit, validate_is_digit
from utils.preprocessing import preprocess_digit
from utils.segmentation import looks_like_multi_digit, segment_digits


def _draw_two_separated_digits() -> np.ndarray:
    canvas = np.zeros((120, 240, 3), dtype=np.uint8)
    cv2.putText(canvas, "0", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    cv2.putText(canvas, "7", (140, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    return canvas


def test_multi_digit_segmentation_order_and_count():
    img = _draw_two_separated_digits()
    seg = segment_digits(img)
    assert seg.is_blank is False
    assert len(seg.digits) == 2
    assert seg.digits[0].bbox[0] < seg.digits[1].bbox[0]
    assert looks_like_multi_digit(img) is True


def test_expression_segmentation_groups_equals_strokes():
    canvas = np.zeros((100, 120, 3), dtype=np.uint8)
    cv2.line(canvas, (35, 40), (80, 40), (255, 255, 255), 4)
    cv2.line(canvas, (35, 58), (80, 58), (255, 255, 255), 4)
    seg = segment_digits(canvas, allow_flat_symbols=True)
    assert len(seg.digits) == 1
    x, y, w, h = seg.digits[0].bbox
    assert w >= 40 and h >= 15


def test_touching_digits_ambiguity_flag():
    canvas = np.zeros((100, 240, 3), dtype=np.uint8)
    # Wide connected blob (w/h > 1.35)
    cv2.rectangle(canvas, (20, 25), (180, 75), (255, 255, 255), -1)
    seg = segment_digits(canvas)
    assert seg.is_ambiguous is True
    assert "touching" in seg.ambiguity_reason.lower()


def test_multi_digit_prediction_preserves_leading_zeros():
    if not MODEL_PATH.exists():
        pytest.skip("Trained CNN model not found.")
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    img = _draw_two_separated_digits()
    seg = segment_digits(img)
    out = predict_multi_digit(model, [d.model_input for d in seg.digits])
    assert len(out.number_str) == 2
    assert len(out.digit_predictions) == 2
    assert out.total_inference_time_ms > 0


def test_invalid_input_rejection_on_letters_vs_mnist():
    if not VALIDATOR_PATH.exists() or not TEST_CSV_PATH.exists():
        pytest.skip("Validator model or test CSV not found.")
    import tensorflow as tf

    validator = tf.keras.models.load_model(VALIDATOR_PATH)

    # Letter 'A' should be rejected
    canvas = np.zeros((64, 64), dtype=np.uint8)
    cv2.putText(canvas, "A", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)
    prep_a = preprocess_digit(canvas)
    is_valid_a, _ = validate_is_digit(validator, prep_a.model_input)
    assert is_valid_a is False

    # Real MNIST digit should be accepted
    df = pd.read_csv(TEST_CSV_PATH, nrows=5)
    digit_tensor = (df.iloc[0, 1:].values.astype(np.float32) / 255.0).reshape(1, 28, 28, 1)
    is_valid_d, _ = validate_is_digit(validator, digit_tensor)
    assert is_valid_d is True


def test_database_multi_digit_leading_zeros(tmp_path):
    db_file = tmp_path / "multi_test.db"
    init_db(db_file)
    img = np.zeros((28, 28), dtype=np.uint8)
    insert_prediction(
        predicted_digit=0,
        confidence=0.95,
        inference_time_ms=18.4,
        input_type="drawing",
        thumbnail_img=img,
        predicted_text="007",
        digit_confidences=[0.96, 0.95, 0.98],
        mode="multi",
        db_path=db_file,
    )
    rows = fetch_predictions(db_path=db_file)
    assert len(rows) == 1
    assert rows[0]["predicted_text"] == "007"
    assert rows[0]["mode"] == "multi"
