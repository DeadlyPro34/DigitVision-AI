"""Orientation and deskew checks using held-out MNIST handwriting samples."""

from io import BytesIO

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from config import MODEL_PATH, TEST_CSV_PATH
from utils.dispatcher import MODE_MULTI, MODE_SINGLE, dispatch_recognition
from utils.model_loader import OPERATOR_PATH, VALIDATOR_PATH
from utils.orientation import (
    conservative_automatic_angle,
    estimate_deskew,
    estimate_orientation,
    exif_corrected_rgb,
    rotate_from_source,
)
from utils.preprocessing import PreprocessingOptions


@pytest.fixture(scope="module")
def recognition_models():
    if not MODEL_PATH.exists() or not VALIDATOR_PATH.exists() or not TEST_CSV_PATH.exists():
        pytest.skip("Trained models or MNIST test set are unavailable.")
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH), tf.keras.models.load_model(VALIDATOR_PATH)


def _mnist_pair_25() -> Image.Image:
    df = pd.read_csv(TEST_CSV_PATH)
    canvas = np.zeros((60, 95), dtype=np.uint8)
    for x, digit in ((14, 2), (53, 5)):
        row = df[df.label == digit].iloc[0, 1:].to_numpy(dtype=np.uint8).reshape(28, 28)
        canvas[16:44, x : x + 28] = np.maximum(canvas[16:44, x : x + 28], row)
    return Image.fromarray(canvas).convert("RGB")


def _mnist_sequence(text: str) -> Image.Image:
    """Compose a left-to-right string from real held-out MNIST digit samples."""
    df = pd.read_csv(TEST_CSV_PATH)
    canvas = np.zeros((50, 10 + 39 * len(text)), dtype=np.uint8)
    for index, char in enumerate(text):
        row = df[df.label == int(char)].iloc[0, 1:].to_numpy(dtype=np.uint8).reshape(28, 28)
        x = 5 + index * 39
        canvas[11:39, x : x + 28] = row
    return Image.fromarray(canvas).convert("RGB")


def test_exif_orientation_is_normalized_before_preprocessing():
    source = Image.new("RGB", (80, 40), "white")
    exif = Image.Exif()
    exif[274] = 6  # Mobile-camera orientation: rotate the stored pixels 90° clockwise.
    buffer = BytesIO()
    source.save(buffer, format="JPEG", exif=exif)
    buffer.seek(0)
    normalized = exif_corrected_rgb(Image.open(buffer))
    assert normalized.size == (40, 80)


def test_exif_tagged_handwriting_is_upright_before_recognition(recognition_models):
    cnn, validator = recognition_models
    stored = rotate_from_source(_mnist_pair_25(), 90)
    exif = Image.Exif()
    exif[274] = 6
    buffer = BytesIO()
    stored.save(buffer, format="JPEG", quality=100, exif=exif)
    buffer.seek(0)
    normalized = exif_corrected_rgb(Image.open(buffer))
    result = dispatch_recognition(
        MODE_MULTI, normalized, cnn, validator, prep_options=PreprocessingOptions(is_uploaded=True)
    )
    assert result.is_reliable and result.prediction.number_str == "25"


def test_absolute_rotations_always_start_from_the_supplied_source():
    source = _mnist_pair_25()
    left = rotate_from_source(source, 90)
    right = rotate_from_source(source, 270)
    assert left.size == right.size
    assert rotate_from_source(source, 0).size == source.size
    assert not np.array_equal(np.asarray(left), np.asarray(right))


def test_automatic_orientation_improves_or_preserves_heldout_25(recognition_models):
    cnn, validator = recognition_models
    options = PreprocessingOptions(is_uploaded=True)
    upright = _mnist_pair_25()
    upright_result = dispatch_recognition(MODE_MULTI, upright, cnn, validator, prep_options=options)
    assert upright_result.is_reliable and upright_result.prediction.number_str == "25"

    before_correct = 0
    after_correct = 0
    conservative_after_correct = 0
    observed_rotations = []
    for source_turn in (0, 90, 180, 270):
        rotated = rotate_from_source(upright, source_turn)
        before = dispatch_recognition(MODE_MULTI, rotated, cnn, validator, prep_options=options)
        before_correct += int(before.is_reliable and before.prediction.number_str == "25")

        estimate = estimate_orientation(rotated, MODE_MULTI, cnn, validator, prep_options=options)
        corrected = rotate_from_source(rotated, estimate.applied_angle)
        after = dispatch_recognition(MODE_MULTI, corrected, cnn, validator, prep_options=options)
        after_correct += int(after.is_reliable and after.prediction.number_str == "25")
        safe_angle = conservative_automatic_angle(estimate)
        safe_result = after if safe_angle == estimate.applied_angle else before
        conservative_after_correct += int(safe_result.is_reliable and safe_result.prediction.number_str == "25")
        observed_rotations.append((source_turn, estimate.applied_angle, estimate.ambiguous))

        # The expected correction follows from the controlled test augmentation,
        # not an image-specific production rule.
        assert estimate.applied_angle == (-source_turn) % 360
        assert after.is_reliable and after.prediction.number_str == "25"

    assert after_correct >= before_correct
    assert conservative_after_correct >= before_correct
    assert observed_rotations[0][2]  # Upright vs 180° remains an explicit ambiguity for this pair.


def test_upright_heldout_numbers_are_not_degraded_by_auto_orientation(recognition_models):
    cnn, validator = recognition_models
    options = PreprocessingOptions(is_uploaded=True)
    for expected in ("99", "123", "007", "2026"):
        image = _mnist_sequence(expected)
        before = dispatch_recognition(MODE_MULTI, image, cnn, validator, prep_options=options)
        estimate = estimate_orientation(image, MODE_MULTI, cnn, validator, prep_options=options)
        corrected = rotate_from_source(image, conservative_automatic_angle(estimate))
        after = dispatch_recognition(MODE_MULTI, corrected, cnn, validator, prep_options=options)
        assert before.is_reliable and before.prediction.number_str == expected
        assert after.is_reliable and after.prediction.number_str == expected


def test_ambiguous_six_warns_and_6_9_upright_inputs_remain_unchanged(recognition_models):
    cnn, validator = recognition_models
    options = PreprocessingOptions(is_uploaded=True)
    df = pd.read_csv(TEST_CSV_PATH)
    six_estimate = None
    for expected in (6, 9):
        row = df[df.label == expected].iloc[0, 1:].to_numpy(dtype=np.uint8).reshape(28, 28)
        canvas = np.zeros((44, 44), dtype=np.uint8)
        canvas[8:36, 8:36] = row
        image = Image.fromarray(canvas).convert("RGB")
        before = dispatch_recognition(MODE_SINGLE, image, cnn, validator, prep_options=options)
        estimate = estimate_orientation(image, MODE_SINGLE, cnn, validator, prep_options=options)
        if expected == 6:
            six_estimate = estimate
        corrected = rotate_from_source(image, conservative_automatic_angle(estimate))
        after = dispatch_recognition(MODE_SINGLE, corrected, cnn, validator, prep_options=options)
        assert before.is_reliable and before.prediction.predicted_digit == expected
        assert after.is_reliable and after.prediction.predicted_digit == expected
    assert six_estimate is not None and six_estimate.ambiguous


def test_expression_mode_supports_orientation_ranking(recognition_models):
    if not OPERATOR_PATH.exists():
        pytest.skip("Operator model is unavailable.")
    import tensorflow as tf

    cnn, validator = recognition_models
    operator = tf.keras.models.load_model(OPERATOR_PATH)
    canvas = np.zeros((160, 420, 3), dtype=np.uint8)
    cv2.putText(canvas, "2", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    cv2.line(canvas, (150, 70), (150, 106), (255, 255, 255), 5)
    cv2.line(canvas, (132, 88), (168, 88), (255, 255, 255), 5)
    cv2.putText(canvas, "3", (240, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    image = Image.fromarray(canvas)
    options = PreprocessingOptions(is_uploaded=True)

    estimate = estimate_orientation(image, "Mathematical Expression", cnn, validator, operator, options)
    corrected = rotate_from_source(image, conservative_automatic_angle(estimate))
    result = dispatch_recognition("Mathematical Expression", corrected, cnn, validator, operator, options)
    assert len(estimate.candidates) == 4
    assert result.is_reliable and result.expression_str == "2+3"


def test_shared_baseline_deskew_is_conservative_and_corrects_tilt(recognition_models):
    df = pd.read_csv(TEST_CSV_PATH)
    canvas = np.zeros((70, 140), dtype=np.uint8)
    for x, digit in ((18, 2), (72, 5)):
        row = df[df.label == digit].iloc[0, 1:].to_numpy(dtype=np.uint8).reshape(28, 28)
        canvas[20:48, x : x + 28] = row
    source = Image.fromarray(canvas).convert("RGB")
    options = PreprocessingOptions(is_uploaded=True)

    upright = estimate_deskew(source, options)
    tilted_image = rotate_from_source(source, 5)
    tilted = estimate_deskew(tilted_image, options)
    assert not upright.reliable
    assert tilted.reliable
    assert abs(tilted.applied_angle + 5) < 1.0
    cnn, validator = recognition_models
    corrected = rotate_from_source(tilted_image, tilted.applied_angle)
    result = dispatch_recognition(MODE_MULTI, corrected, cnn, validator, prep_options=options)
    assert result.is_reliable and result.prediction.number_str == "25"
