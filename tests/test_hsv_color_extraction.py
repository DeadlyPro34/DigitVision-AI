"""Tests for HSV Color-Based Extraction mode, hue wraparound, and dominant color suggestions."""

import cv2
import numpy as np
import pytest

from config import MODEL_PATH
from utils.dispatcher import recognize_multi_digit, recognize_single_digit
from utils.model_loader import VALIDATOR_PATH
from utils.preprocessing import (
    COLOR_PRESET_AUTO,
    COLOR_PRESET_CUSTOM,
    PREP_MODE_COLOR,
    PreprocessingOptions,
    _hsv_in_range_wraparound,
    prepare_uploaded_foreground,
    suggest_foreground_colors,
)


@pytest.fixture(scope="module")
def models():
    if not MODEL_PATH.exists() or not VALIDATOR_PATH.exists():
        pytest.skip("Trained CNN or Validator model not found.")
    import tensorflow as tf

    cnn = tf.keras.models.load_model(MODEL_PATH)
    validator = tf.keras.models.load_model(VALIDATOR_PATH)
    return cnn, validator


def _make_decorative_orange_red_14() -> np.ndarray:
    """Create a decorative scene with orange-red '14' (matching reference HSV range) + leaves/flowers + specks."""
    h, w = 320, 380
    rng = np.random.default_rng(2026)
    # Warm off-white / cream textured paper
    img = np.full((h, w, 3), [235, 228, 212], dtype=np.int16)
    img += rng.integers(-10, 11, size=(h, w, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Decorative green leaves and pink/violet blossoms around the border and corners
    for cx, cy in [(45, 50), (335, 55), (50, 270), (330, 265), (190, 32), (190, 290)]:
        cv2.ellipse(img, (cx, cy), (44, 16), 28, 0, 360, (42, 138, 62), -1)
        cv2.ellipse(img, (cx + 12, cy - 8), (22, 14), -20, 0, 360, (215, 95, 165), -1)

    # Tiny insignificant orange-red specks (should be filtered out)
    cv2.circle(img, (28, 160), 3, (235, 65, 20), -1)
    cv2.circle(img, (355, 165), 3, (230, 50, 25), -1)

    # Distinct orange-red digits '1' and '4' in RGB -> falls in HSV H in [0..14] / [170..179], S>180, V>200
    cv2.putText(img, "1", (110, 210), cv2.FONT_HERSHEY_SIMPLEX, 3.4, (240, 62, 18), 9, cv2.LINE_AA)
    cv2.putText(img, "4", (195, 210), cv2.FONT_HERSHEY_SIMPLEX, 3.4, (235, 45, 25), 9, cv2.LINE_AA)
    return img


def test_hsv_hue_wraparound_matches_reference_band():
    # Create an HSV grid covering red-orange (H=5 and H=175) and green (H=60)
    hsv = np.zeros((10, 30, 3), dtype=np.uint8)
    hsv[:, :10] = [5, 220, 230]     # orange-red
    hsv[:, 10:20] = [175, 220, 230] # crimson-red (wraps around 179->0)
    hsv[:, 20:] = [60, 220, 230]    # green (excluded)

    mask, summary = _hsv_in_range_wraparound(hsv, target_hsv=(4, 220, 230), hue_tol=16, sat_tol=120, val_tol=160)
    assert "∪" in summary
    assert np.all(mask[:, :10] == 255)
    assert np.all(mask[:, 10:20] == 255)
    assert np.all(mask[:, 20:] == 0)


def test_dominant_foreground_color_suggestion_finds_orange_red():
    img = _make_decorative_orange_red_14()
    suggestions = suggest_foreground_colors(img, top_k=3)
    assert len(suggestions) >= 1
    # Top suggestion should identify the interior orange/red digit hue rather than border leaves
    assert suggestions[0].name in ("Red", "Orange")


def test_decorative_orange_red_14_color_extraction_auto_and_preset(models):
    cnn, validator = models
    img = _make_decorative_orange_red_14()

    for preset in (COLOR_PRESET_AUTO, "Orange"):
        opts = PreprocessingOptions(
            mode=PREP_MODE_COLOR,
            is_uploaded=True,
            color_preset=preset,
            hue_tolerance=18,
            saturation_tolerance=155,
            brightness_tolerance=185,
        )
        res = recognize_multi_digit(img, cnn, validator, prep_options=opts)
        assert res.is_blank is False
        assert len(res.segmentation.digits) == 2
        assert res.segmentation.digits[0].bbox[0] < res.segmentation.digits[1].bbox[0]
        assert res.is_reliable is True
        assert res.validation_status == "Accepted"
        assert res.prediction is not None
        assert res.prediction.number_str == "14"


@pytest.mark.parametrize(
    ("preset", "rgb_color", "digit"),
    [
        ("Red", (225, 28, 36), "3"),
        ("Orange", (245, 110, 20), "5"),
        ("Yellow", (230, 185, 15), "4"),
        ("Green", (32, 175, 65), "2"),
        ("Blue", (30, 90, 230), "6"),
        ("Purple", (145, 45, 225), "8"),
    ],
)
def test_supported_color_presets_extract_and_recognize(models, preset, rgb_color, digit):
    cnn, validator = models
    img = np.full((200, 220, 3), 245, dtype=np.uint8)
    # Add distracting gray/green background strokes that grayscale thresholding would pick up
    cv2.rectangle(img, (8, 8), (212, 192), (160, 160, 160), 4)
    cv2.putText(img, digit, (60, 145), cv2.FONT_HERSHEY_SIMPLEX, 3.2, rgb_color, 8, cv2.LINE_AA)

    opts = PreprocessingOptions(
        mode=PREP_MODE_COLOR,
        is_uploaded=True,
        color_preset=preset,
        hue_tolerance=18,
        saturation_tolerance=155,
        brightness_tolerance=185,
    )
    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is True
    assert res.validation_status == "Accepted"
    assert res.prediction is not None
    assert res.prediction.predicted_digit == int(digit)


def test_custom_color_picker_and_invalid_input_still_rejected(models):
    cnn, validator = models
    # Teal custom colored letter 'A' should extract cleanly by color, then still be REJECTED by validator
    img = np.full((200, 200, 3), 245, dtype=np.uint8)
    cv2.putText(img, "A", (55, 145), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (15, 175, 175), 8, cv2.LINE_AA)

    opts = PreprocessingOptions(
        mode=PREP_MODE_COLOR,
        is_uploaded=True,
        color_preset=COLOR_PRESET_CUSTOM,
        target_color_hex="#0FAFAF",
        hue_tolerance=15,
    )
    fg = prepare_uploaded_foreground(img, opts)
    assert fg.is_blank is False

    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is False
    assert res.prediction is None
    assert res.validation_status == "Rejected"
    assert res.candidate_prediction is not None
