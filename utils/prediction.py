"""Inference and prediction formatting utilities for DigitVision AI."""

import time
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from config import LOW_CONFIDENCE_THRESHOLD, NUM_CLASSES


@dataclass
class PredictionOutput:
    """Structured prediction output from the CNN model."""

    predicted_digit: int
    confidence: float
    inference_time_ms: float
    probabilities: List[float]
    top_3: List[Tuple[int, float]]
    is_low_confidence: bool


def predict_digit(model: Any, model_input: np.ndarray) -> PredictionOutput:
    """Run inference on a (1, 28, 28, 1) normalized tensor."""
    if model_input is None or model_input.shape != (1, 28, 28, 1):
        raise ValueError(
            f"Expected input shape (1, 28, 28, 1), got {None if model_input is None else model_input.shape}"
        )

    start_time = time.perf_counter()
    probs_batch = model.predict(model_input, verbose=0)
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    probs = [float(p) for p in probs_batch[0]]
    predicted_digit = int(np.argmax(probs))
    confidence = float(probs[predicted_digit])

    sorted_indices = np.argsort(probs)[::-1][:3]
    top_3 = [(int(idx), float(probs[idx])) for idx in sorted_indices]

    return PredictionOutput(
        predicted_digit=predicted_digit,
        confidence=confidence,
        inference_time_ms=round(inference_time_ms, 2),
        probabilities=probs,
        top_3=top_3,
        is_low_confidence=confidence < LOW_CONFIDENCE_THRESHOLD,
    )


@dataclass
class MultiDigitPredictionOutput:
    """Structured prediction output for multi-digit recognition."""

    number_str: str
    digit_predictions: List[PredictionOutput]
    digit_validities: List[Tuple[bool, float]]
    total_inference_time_ms: float
    all_valid: bool


def validate_is_digit(
    validator_model: Optional[Any],
    model_input: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[bool, float]:
    """Check whether a (1, 28, 28, 1) tensor is a valid handwritten digit."""
    if validator_model is None:
        return True, 1.0
    score = float(validator_model.predict(model_input, verbose=0)[0][0])
    return score >= threshold, score


def predict_multi_digit(
    model: Any,
    segmented_inputs: List[np.ndarray],
    validator_model: Optional[Any] = None,
    validity_threshold: float = 0.5,
) -> MultiDigitPredictionOutput:
    """Run independent CNN inference on each segmented digit and assemble number string."""
    start_time = time.perf_counter()
    digit_preds: List[PredictionOutput] = []
    digit_validities: List[Tuple[bool, float]] = []
    chars: List[str] = []
    all_valid = True

    for tensor in segmented_inputs:
        is_valid, v_score = validate_is_digit(validator_model, tensor, validity_threshold)
        digit_validities.append((is_valid, v_score))
        if not is_valid:
            all_valid = False
        pred = predict_digit(model, tensor)
        digit_preds.append(pred)
        chars.append(str(pred.predicted_digit))

    total_ms = (time.perf_counter() - start_time) * 1000.0
    return MultiDigitPredictionOutput(
        number_str="".join(chars),
        digit_predictions=digit_preds,
        digit_validities=digit_validities,
        total_inference_time_ms=round(total_ms, 2),
        all_valid=all_valid,
    )
