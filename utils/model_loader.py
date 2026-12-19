"""Model loading and caching utilities for DigitVision AI."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import streamlit as st

from config import MODEL_PATH, MODELS_DIR

VALIDATOR_PATH = MODELS_DIR / "digit_validator.keras"
OPERATOR_PATH = MODELS_DIR / "operator_model.keras"
ANN_PATH = MODELS_DIR / "ann_model.keras"


@st.cache_resource(show_spinner=False)
def load_operator_model(model_path: str = str(OPERATOR_PATH)) -> Tuple[Optional[Any], Optional[str]]:
    """Load and cache the mathematical operator CNN model."""
    path = Path(model_path)
    if not path.exists():
        return None, "Operator model not found. Run `python train_operator_model.py`."
    try:
        import tensorflow as tf

        return tf.keras.models.load_model(path), None
    except Exception as exc:
        return None, f"Failed to load operator model: {exc}"


@st.cache_resource(show_spinner=False)
def load_validator_model(model_path: str = str(VALIDATOR_PATH)) -> Tuple[Optional[Any], Optional[str]]:
    """Load and cache the binary Digit-vs-Non-Digit validator model."""
    path = Path(model_path)
    if not path.exists():
        return None, "Validator model not found. Run `python train_validator.py`."
    try:
        import tensorflow as tf

        return tf.keras.models.load_model(path), None
    except Exception as exc:
        return None, f"Failed to load validator model: {exc}"


@st.cache_resource(show_spinner=False)
def load_trained_model(model_path: str = str(MODEL_PATH)) -> Tuple[Optional[Any], Optional[str]]:
    """Load and cache the trained Keras model. Returns (model, error_message)."""
    path = Path(model_path)
    if not path.exists():
        return None, (
            f"Trained model not found at `{path}`. "
            "Run `python train_model.py` to train and save the model."
        )

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(path)
        return model, None
    except Exception as exc:
        return None, f"Failed to load model from `{path}`: {exc}"


def get_model_layer_summary(model: Any) -> list[Dict[str, Any]]:
    """Extract structured layer information from a Keras model."""
    summary_rows = []
    for layer in model.layers:
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            output_shape = tuple(layer.output.shape)
        summary_rows.append(
            {
                "Layer Name": layer.name,
                "Type": layer.__class__.__name__,
                "Output Shape": str(output_shape),
                "Parameters": int(layer.count_params()),
            }
        )
    return summary_rows
