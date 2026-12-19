"""Comprehensive tests for uploaded image preprocessing, segmentation, and validation."""

import cv2
import numpy as np
import pandas as pd
import pytest

from config import MODEL_PATH, TEST_CSV_PATH
from train_operator_model import OPERATOR_MODEL_PATH
from utils.dispatcher import (
    MODE_EXPR,
    MODE_MULTI,
    MODE_SINGLE,
    dispatch_recognition,
    recognize_expression,
    recognize_multi_digit,
    recognize_single_digit,
)
from utils.model_loader import VALIDATOR_PATH
from utils.preprocessing import (
    BG_INVERSION_DARK_BG,
    BG_INVERSION_LIGHT_BG,
    FG_COLOR_CUSTOM,
    NOISE_MEDIUM,
    PREP_MODE_AUTO,
    PREP_MODE_CLEAN,
    PREP_MODE_COMPLEX,
    PreprocessingOptions,
    prepare_uploaded_foreground,
)
from utils.segmentation import segment_digits


@pytest.fixture(scope="module")
def models():
    if not MODEL_PATH.exists() or not VALIDATOR_PATH.exists():
        pytest.skip("Trained CNN or Validator model not found.")
    import tensorflow as tf

    cnn = tf.keras.models.load_model(MODEL_PATH)
    validator = tf.keras.models.load_model(VALIDATOR_PATH)
    operator = tf.keras.models.load_model(OPERATOR_MODEL_PATH) if OPERATOR_MODEL_PATH.exists() else None
    return cnn, validator, operator


def _make_clean_mnist_upload(digit: int = 3) -> np.ndarray:
    """Create a realistic uploaded 160x160 image from an MNIST test digit."""
    if TEST_CSV_PATH.exists():
        df = pd.read_csv(TEST_CSV_PATH, nrows=200)
        row = df[df["label"] == digit].iloc[0]
        arr = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
        big = cv2.resize(arr, (120, 120), interpolation=cv2.INTER_CUBIC)
        canvas = np.zeros((180, 180, 3), dtype=np.uint8)
        canvas[30:150, 30:150] = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)
        return canvas
    canvas = np.zeros((180, 180, 3), dtype=np.uint8)
    cv2.putText(canvas, str(digit), (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (255, 255, 255), 8)
    return canvas


def _make_black_on_white_paper(text: str = "5", size=(200, 260)) -> np.ndarray:
    rng = np.random.default_rng(42)
    h, w = size
    # Slight off-white paper with mild grain
    paper = np.full((h, w, 3), [244, 241, 236], dtype=np.int16)
    noise = rng.integers(-5, 6, size=(h, w, 1))
    img = np.clip(paper + noise, 0, 255).astype(np.uint8)
    cv2.putText(img, text, (45, 140), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (22, 22, 25), 8, cv2.LINE_AA)
    return img


def _make_white_on_black(text: str = "7", size=(180, 240)) -> np.ndarray:
    img = np.full((*size, 3), 12, dtype=np.uint8)
    cv2.putText(img, text, (55, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (245, 245, 245), 7, cv2.LINE_AA)
    return img


def _make_colored_handwritten_digit(color_rgb=(210, 185, 25)) -> np.ndarray:
    # Yellow/gold ink on white paper has low grayscale contrast but high Lab color contrast
    img = np.full((200, 200, 3), 252, dtype=np.uint8)
    cv2.putText(img, "4", (55, 145), cv2.FONT_HERSHEY_SIMPLEX, 3.4, color_rgb, 9, cv2.LINE_AA)
    return img


def _make_shadowed_image() -> np.ndarray:
    h, w = 220, 320
    # Strong diagonal shadow gradient from 245 down to 95
    y_grad = np.linspace(0.0, 1.0, h)[:, None]
    x_grad = np.linspace(0.0, 1.0, w)[None, :]
    bg_val = 245.0 - 140.0 * (0.5 * x_grad + 0.5 * y_grad)
    img = np.repeat(bg_val[:, :, None], 3, axis=2).astype(np.uint8)
    # Draw dark ink "2" and "8" across the shadow boundary
    cv2.putText(img, "2", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (25, 25, 28), 7, cv2.LINE_AA)
    cv2.putText(img, "8", (180, 150), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (20, 20, 22), 7, cv2.LINE_AA)
    return img


def _make_decorative_14_image() -> np.ndarray:
    """Reproduce the observed failure scenario: colored '14' surrounded by flowers and leaves."""
    h, w = 320, 380
    # Textured cream-green floral backdrop
    rng = np.random.default_rng(7)
    img = np.full((h, w, 3), [225, 232, 210], dtype=np.int16)
    img += rng.integers(-12, 13, size=(h, w, 3))
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Decorative border leaves and vines touching edges and wrapping around digits
    for angle_center in [(35, 45), (345, 50), (45, 275), (335, 270), (190, 30), (190, 295)]:
        cv2.ellipse(img, angle_center, (42, 16), 25, 0, 360, (48, 135, 58), -1)
        cv2.ellipse(img, angle_center, (30, 12), -30, 0, 360, (235, 110, 145), -1)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (60, 120, 65), 8)

    # Colored digits '1' and '4' in the middle
    cv2.putText(img, "1", (115, 205), cv2.FONT_HERSHEY_SIMPLEX, 3.3, (35, 95, 205), 9, cv2.LINE_AA)
    cv2.putText(img, "4", (195, 205), cv2.FONT_HERSHEY_SIMPLEX, 3.3, (205, 65, 45), 9, cv2.LINE_AA)
    return img


def _make_complex_cluttered_scene() -> np.ndarray:
    rng = np.random.default_rng(123)
    h, w = 240, 300
    img = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
    for _ in range(25):
        p1 = tuple(int(v) for v in rng.integers(0, min(h, w), size=2))
        p2 = tuple(int(v) for v in rng.integers(0, min(h, w), size=2))
        col = tuple(int(v) for v in rng.integers(0, 255, size=3))
        cv2.line(img, p1, p2, col, 4)
    return img


def test_1_clean_handwritten_digit_upload(models):
    cnn, validator, _ = models
    img = _make_clean_mnist_upload(digit=3)
    opts = PreprocessingOptions(mode=PREP_MODE_CLEAN, is_uploaded=True)
    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_blank is False
    assert res.is_reliable is True
    assert res.validation_status == "Accepted"
    assert res.prediction is not None
    assert res.prediction.predicted_digit == 3


def test_2_black_digit_on_white_paper(models):
    cnn, validator, _ = models
    img = _make_black_on_white_paper("5")
    opts = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is True
    assert res.validation_status == "Accepted"
    assert res.prediction is not None
    assert res.prediction.predicted_digit == 5


def test_3_white_digit_on_black_background(models):
    cnn, validator, _ = models
    img = _make_white_on_black("7")
    opts = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is True
    assert res.validation_status == "Accepted"
    assert res.prediction is not None
    assert res.prediction.predicted_digit == 7


def test_4_colored_handwritten_digit(models):
    cnn, validator, _ = models
    img = _make_colored_handwritten_digit((215, 190, 25))
    opts = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is True
    assert res.validation_status == "Accepted"
    assert res.prediction is not None
    assert res.prediction.predicted_digit == 4


def test_5_printed_numbers_multi_digit(models):
    cnn, validator, _ = models
    img = np.full((180, 320, 3), 255, dtype=np.uint8)
    cv2.putText(img, "2", (35, 130), cv2.FONT_HERSHEY_DUPLEX, 2.7, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, "0", (125, 130), cv2.FONT_HERSHEY_DUPLEX, 2.7, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, "5", (215, 130), cv2.FONT_HERSHEY_DUPLEX, 2.7, (0, 0, 0), 6, cv2.LINE_AA)
    opts = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res = recognize_multi_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is True
    assert res.validation_status == "Accepted"
    assert res.prediction is not None
    assert res.prediction.number_str == "205"


def test_6_multiple_separated_digits_left_to_right(models):
    cnn, validator, _ = models
    img = np.zeros((160, 280, 3), dtype=np.uint8)
    cv2.putText(img, "1", (35, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (255, 255, 255), 7, cv2.LINE_AA)
    cv2.putText(img, "4", (165, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (255, 255, 255), 7, cv2.LINE_AA)
    opts = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res = recognize_multi_digit(img, cnn, validator, prep_options=opts)
    assert len(res.segmentation.digits) == 2
    assert res.segmentation.digits[0].bbox[0] < res.segmentation.digits[1].bbox[0]
    assert res.is_reliable is True
    assert res.prediction is not None
    assert res.prediction.number_str == "14"


def test_7_images_with_shadows(models):
    cnn, validator, _ = models
    img = _make_shadowed_image()
    opts = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res = recognize_multi_digit(img, cnn, validator, prep_options=opts)
    assert res.segmentation.characteristics is not None
    assert res.segmentation.characteristics.has_shadow_gradient is True
    assert res.is_reliable is True
    assert res.prediction is not None
    assert res.prediction.number_str == "28"


def test_8_decorative_number_never_renders_rejected_prediction_as_final(models):
    cnn, validator, _ = models
    img = _make_decorative_14_image()

    # Without cropping, decorative clutter causes either reliable rejection or clean isolation —
    # crucially, if ANY region is rejected or segmentation fails, prediction MUST be None!
    opts_auto = PreprocessingOptions(mode=PREP_MODE_AUTO, is_uploaded=True)
    res_auto = recognize_multi_digit(img, cnn, validator, prep_options=opts_auto)
    if not res_auto.is_reliable:
        assert res_auto.prediction is None
        assert res_auto.validation_status == "Rejected"
        assert res_auto.error_message == "Unable to reliably recognize input."
    else:
        # If it succeeded in isolating both digits cleanly, it must actually have recognized 14, never 8!
        assert res_auto.prediction is not None
        assert res_auto.prediction.number_str == "14"

    # With crop_box isolating the central digits '14', it must recognize '14' cleanly!
    opts_cropped = PreprocessingOptions(
        mode=PREP_MODE_COMPLEX,
        is_uploaded=True,
        crop_box=(0.24, 0.25, 0.78, 0.75),
    )
    res_cropped = recognize_multi_digit(img, cnn, validator, prep_options=opts_cropped)
    assert res_cropped.is_experimental_mode is True
    assert res_cropped.is_reliable is True
    assert res_cropped.prediction is not None
    assert res_cropped.prediction.number_str == "14"


def test_9_complex_background_rejected_when_unsegmentable(models):
    cnn, validator, _ = models
    img = _make_complex_cluttered_scene()
    for mode in (PREP_MODE_AUTO, PREP_MODE_COMPLEX):
        opts = PreprocessingOptions(mode=mode, is_uploaded=True)
        res = recognize_multi_digit(img, cnn, validator, prep_options=opts)
        assert res.is_reliable is False
        assert res.prediction is None
        assert res.validation_status == "Rejected"
        assert res.error_message == "Unable to reliably recognize input."
        # Ensure whole-image box is never accepted as 1 valid digit
        if len(res.segmentation.digits) == 1:
            assert res.segmentation.segmentation_failed is True or res.is_reliable is False


def test_10_random_non_digit_images_rejected(models):
    cnn, validator, _ = models
    rng = np.random.default_rng(99)
    noise_img = rng.integers(0, 255, size=(180, 180, 3), dtype=np.uint8)
    res_noise = recognize_single_digit(
        noise_img, cnn, validator, prep_options=PreprocessingOptions(is_uploaded=True)
    )
    assert res_noise.is_reliable is False
    assert res_noise.prediction is None
    assert res_noise.validation_status == "Rejected"

    # Non-digit letter 'A' uploaded on white paper
    letter_img = _make_black_on_white_paper("A", size=(180, 180))
    res_letter = recognize_single_digit(
        letter_img, cnn, validator, prep_options=PreprocessingOptions(is_uploaded=True)
    )
    assert res_letter.is_reliable is False
    assert res_letter.prediction is None
    assert res_letter.validation_status == "Rejected"
    # Candidate prediction is only stored inside diagnostic field
    assert res_letter.candidate_prediction is not None


def test_advanced_controls_and_custom_color(models):
    cnn, validator, _ = models
    # Blue digit on light gray with distractors in another color (red)
    img = np.full((180, 240, 3), 240, dtype=np.uint8)
    cv2.putText(img, "6", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (20, 60, 210), 8, cv2.LINE_AA)
    cv2.circle(img, (190, 90), 25, (210, 30, 30), -1)

    opts = PreprocessingOptions(
        mode=PREP_MODE_AUTO,
        is_uploaded=True,
        foreground_mode=FG_COLOR_CUSTOM,
        target_color_hex="#143CD2",
        noise_reduction=NOISE_MEDIUM,
        threshold_adjustment=10,
    )
    res = recognize_single_digit(img, cnn, validator, prep_options=opts)
    assert res.is_reliable is True
    assert res.prediction is not None
    assert res.prediction.predicted_digit == 6


def test_inversion_override_controls():
    img = _make_white_on_black("3")
    fg_dark = prepare_uploaded_foreground(
        img, PreprocessingOptions(is_uploaded=True, inversion_mode=BG_INVERSION_DARK_BG)
    )
    fg_light = prepare_uploaded_foreground(
        img, PreprocessingOptions(is_uploaded=True, inversion_mode=BG_INVERSION_LIGHT_BG)
    )
    assert fg_dark.was_inverted is False
    assert fg_light.was_inverted is True


def test_expression_recognition_preserved(models):
    cnn, validator, operator = models
    if operator is None:
        pytest.skip("Operator model not found.")
    canvas = np.zeros((160, 420, 3), dtype=np.uint8)
    cv2.putText(canvas, "2", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    # '+' operator
    cv2.line(canvas, (150, 70), (150, 106), (255, 255, 255), 5)
    cv2.line(canvas, (132, 88), (168, 88), (255, 255, 255), 5)
    cv2.putText(canvas, "3", (240, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)

    res = dispatch_recognition(MODE_EXPR, canvas, cnn, validator, operator)
    assert res.is_reliable is True
    assert res.expression_str == "2+3"
    assert res.calculated_result == 5.0
