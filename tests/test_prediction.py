"""Unit tests for model loading and prediction output."""

import numpy as np
import pytest

from config import MODEL_PATH
from utils.prediction import predict_digit


def test_predict_digit_invalid_shape():
    class DummyModel:
        def predict(self, x, verbose=0):
            return np.zeros((1, 10))

    with pytest.raises(ValueError):
        predict_digit(DummyModel(), np.zeros((28, 28), dtype=np.float32))


def test_predict_digit_output_structure():
    class DummyModel:
        def predict(self, x, verbose=0):
            probs = np.zeros((1, 10), dtype=np.float32)
            probs[0, 7] = 0.85
            probs[0, 1] = 0.10
            probs[0, 2] = 0.05
            return probs

    tensor = np.zeros((1, 28, 28, 1), dtype=np.float32)
    out = predict_digit(DummyModel(), tensor)
    assert out.predicted_digit == 7
    assert pytest.approx(out.confidence, 1e-5) == 0.85
    assert len(out.probabilities) == 10
    assert pytest.approx(sum(out.probabilities), 1e-5) == 1.0
    assert len(out.top_3) == 3
    assert out.top_3[0][0] == 7
    assert out.is_low_confidence is False


def test_real_trained_model_inference():
    if not MODEL_PATH.exists():
        pytest.skip("Trained model not yet generated.")
    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    tensor = np.zeros((1, 28, 28, 1), dtype=np.float32)
    tensor[0, 6:22, 12:16, 0] = 1.0
    out = predict_digit(model, tensor)
    assert 0 <= out.predicted_digit <= 9
    assert 0.0 <= out.confidence <= 1.0
    assert pytest.approx(sum(out.probabilities), 1e-4) == 1.0
