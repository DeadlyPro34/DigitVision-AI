"""V2.0 tests for safe arithmetic parsing, Grad-CAM, feature maps, ANN, and operator CNN."""

import numpy as np
import pytest

from config import MODEL_PATH
from train_ann import ANN_MODEL_PATH
from train_operator_model import OPERATOR_MODEL_PATH
from utils.arithmetic_parser import safe_evaluate_expression
from utils.explainability import compute_gradcam, extract_feature_maps


def test_arithmetic_parser_precedence_and_symbols():
    res, steps, err = safe_evaluate_expression("12 + 3 × 2")
    assert err is None
    assert res == 18.0
    assert len(steps) == 3

    res2, _, err2 = safe_evaluate_expression("20 ÷ 5")
    assert err2 is None
    assert res2 == 4.0

    equation, eq_steps, eq_err = safe_evaluate_expression("1 + 2 = 3")
    assert eq_err is None
    assert equation == 3.0
    assert "balanced" in eq_steps[-1]


def test_arithmetic_parser_division_by_zero_and_invalid():
    res, _, err = safe_evaluate_expression("10 ÷ 0")
    assert res is None
    assert "zero" in err.lower()

    res2, _, err2 = safe_evaluate_expression("__import__('os').system('dir')")
    assert res2 is None
    assert err2 is not None

    _, _, unequal_err = safe_evaluate_expression("1 + 2 = 4")
    assert unequal_err and "do not match" in unequal_err


def test_gradcam_and_feature_maps():
    if not MODEL_PATH.exists():
        pytest.skip("CNN model not found.")
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    tensor = np.zeros((1, 28, 28, 1), dtype=np.float32)
    tensor[0, 6:22, 12:16, 0] = 1.0

    heatmap, overlay, cls_idx, layer_name = compute_gradcam(model, tensor)
    assert heatmap.shape == (28, 28)
    assert overlay.shape == (28, 28, 3)
    assert 0 <= cls_idx <= 9
    assert layer_name == "conv2d_3"

    maps, meta = extract_feature_maps(model, tensor, "conv2d_1", max_filters=8)
    assert len(maps) == 8
    assert meta["total_filters"] == 32


def test_ann_and_operator_models_inference():
    if not ANN_MODEL_PATH.exists() or not OPERATOR_MODEL_PATH.exists():
        pytest.skip("ANN or Operator model not found.")
    import tensorflow as tf

    ann = tf.keras.models.load_model(ANN_MODEL_PATH)
    probs_ann = ann.predict(np.zeros((1, 784), dtype=np.float32), verbose=0)
    assert probs_ann.shape == (1, 10)

    op = tf.keras.models.load_model(OPERATOR_MODEL_PATH)
    probs_op = op.predict(np.zeros((1, 28, 28, 1), dtype=np.float32), verbose=0)
    assert probs_op.shape == (1, 5)
