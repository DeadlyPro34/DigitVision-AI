"""Centralized mode-aware recognition dispatcher for DigitVision AI V2.0."""

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from utils.arithmetic_parser import safe_evaluate_expression
from utils.prediction import (
    MultiDigitPredictionOutput,
    PredictionOutput,
    predict_digit,
    predict_multi_digit,
    validate_is_digit,
)
from utils.preprocessing import (
    PREP_MODE_COMPLEX,
    PreprocessingOptions,
    PreprocessingResult,
    preprocess_digit,
)
from utils.segmentation import SegmentationResult, looks_like_multi_digit, segment_digits

MODE_SINGLE = "Single Digit"
MODE_MULTI = "Multi-Digit Number"
MODE_EXPR = "Mathematical Expression"
OPERATORS = ["+", "-", "×", "÷", "="]


@dataclass
class SingleDigitRecognitionResult:
    mode: str
    input_hash: str
    is_blank: bool
    is_valid_digit: bool
    validator_score: float
    multi_digit_warning: bool
    prep: PreprocessingResult
    prediction: Optional[PredictionOutput]
    error_message: Optional[str] = None
    is_reliable: bool = False
    validation_status: str = "Rejected"
    candidate_prediction: Optional[PredictionOutput] = None
    rejection_reasons: List[str] = field(default_factory=list)
    segmentation: Optional[SegmentationResult] = None
    is_experimental_mode: bool = False


@dataclass
class MultiDigitRecognitionResult:
    mode: str
    input_hash: str
    is_blank: bool
    segmentation: SegmentationResult
    prediction: Optional[MultiDigitPredictionOutput]
    error_message: Optional[str] = None
    is_reliable: bool = False
    validation_status: str = "Rejected"
    candidate_prediction: Optional[MultiDigitPredictionOutput] = None
    rejection_reasons: List[str] = field(default_factory=list)
    is_experimental_mode: bool = False


@dataclass
class ExpressionToken:
    symbol: str
    kind: str  # "digit" | "operator"
    confidence: float
    centered_img: np.ndarray
    is_valid: bool = True
    validator_score: float = 1.0
    operator_probabilities: Optional[dict[str, float]] = None


@dataclass
class ExpressionRecognitionResult:
    mode: str
    input_hash: str
    is_blank: bool
    segmentation: SegmentationResult
    tokens: List[ExpressionToken]
    expression_str: str
    calculated_result: Optional[float]
    eval_steps: List[str]
    eval_error: Optional[str]
    total_inference_time_ms: float
    error_message: Optional[str] = None
    is_reliable: bool = False
    validation_status: str = "Rejected"
    rejection_reasons: List[str] = field(default_factory=list)
    is_experimental_mode: bool = False


def _hash_array(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def recognize_single_digit(
    image: Union[np.ndarray, Image.Image],
    cnn_model: Any,
    validator_model: Optional[Any] = None,
    prep_options: Optional[PreprocessingOptions] = None,
) -> SingleDigitRecognitionResult:
    """Pipeline for Mode 1: Single Digit Recognition."""
    is_experimental = prep_options is not None and prep_options.mode == PREP_MODE_COMPLEX

    if prep_options is not None and prep_options.is_uploaded:
        seg = segment_digits(image, allow_flat_symbols=False, prep_options=prep_options)
        if seg.is_blank:
            blank_prep = preprocess_digit(image, options=prep_options)
            return SingleDigitRecognitionResult(
                mode=MODE_SINGLE,
                input_hash="",
                is_blank=True,
                is_valid_digit=False,
                validator_score=0.0,
                multi_digit_warning=False,
                prep=blank_prep,
                prediction=None,
                error_message="Input image appears blank after background suppression.",
                is_reliable=False,
                validation_status="Rejected",
                rejection_reasons=["No foreground strokes detected."],
                segmentation=seg,
                is_experimental_mode=is_experimental,
            )

        if seg.segmentation_failed or len(seg.digits) == 0:
            fallback_prep = preprocess_digit(image, options=prep_options)
            cand = (
                predict_digit(cnn_model, fallback_prep.model_input)
                if fallback_prep.model_input is not None
                else None
            )
            reason = seg.ambiguity_reason or "Could not isolate a clean single digit region."
            return SingleDigitRecognitionResult(
                mode=MODE_SINGLE,
                input_hash=_hash_array(seg.annotated_image),
                is_blank=False,
                is_valid_digit=False,
                validator_score=0.0,
                multi_digit_warning=False,
                prep=fallback_prep,
                prediction=None,
                error_message="Unable to reliably recognize input.",
                is_reliable=False,
                validation_status="Rejected",
                candidate_prediction=cand,
                rejection_reasons=[reason],
                segmentation=seg,
                is_experimental_mode=is_experimental,
            )

        if len(seg.digits) > 1:
            return SingleDigitRecognitionResult(
                mode=MODE_SINGLE,
                input_hash=_hash_array(seg.annotated_image),
                is_blank=False,
                is_valid_digit=False,
                validator_score=0.0,
                multi_digit_warning=True,
                prep=PreprocessingResult(
                    original=seg.original,
                    grayscale=seg.grayscale,
                    cropped=seg.digits[0].cropped,
                    centered=seg.digits[0].centered,
                    model_input=seg.digits[0].model_input,
                    is_blank=False,
                    was_inverted=False,
                    bg_suppressed=seg.bg_suppressed,
                    binary_mask=seg.binary_mask,
                    characteristics=seg.characteristics,
                ),
                prediction=None,
                error_message="Unable to reliably recognize input.",
                is_reliable=False,
                validation_status="Rejected",
                rejection_reasons=[
                    f"Detected {len(seg.digits)} separated regions in Single Digit mode. "
                    "Switch to Multi-Digit Number mode or crop around one digit."
                ],
                segmentation=seg,
                is_experimental_mode=is_experimental,
            )

        d0 = seg.digits[0]
        prep = PreprocessingResult(
            original=seg.original,
            grayscale=seg.grayscale,
            cropped=d0.cropped,
            centered=d0.centered,
            model_input=d0.model_input,
            is_blank=False,
            was_inverted=False,
            bg_suppressed=seg.bg_suppressed,
            binary_mask=seg.binary_mask,
            characteristics=seg.characteristics,
        )
        is_valid, v_score = validate_is_digit(validator_model, d0.model_input)
        cand_pred = predict_digit(cnn_model, d0.model_input)

        reasons: List[str] = []
        if seg.is_ambiguous:
            reasons.append(seg.ambiguity_reason or "Region appears to contain touching or non-digit shapes.")
        if not is_valid:
            reasons.append(f"Digit validator rejected the region (score {v_score:.3f} < 0.50).")

        if reasons:
            return SingleDigitRecognitionResult(
                mode=MODE_SINGLE,
                input_hash=_hash_array(d0.centered),
                is_blank=False,
                is_valid_digit=is_valid,
                validator_score=v_score,
                multi_digit_warning=False,
                prep=prep,
                prediction=None,
                error_message="Unable to reliably recognize input.",
                is_reliable=False,
                validation_status="Rejected",
                candidate_prediction=cand_pred,
                rejection_reasons=reasons,
                segmentation=seg,
                is_experimental_mode=is_experimental,
            )

        return SingleDigitRecognitionResult(
            mode=MODE_SINGLE,
            input_hash=_hash_array(d0.centered),
            is_blank=False,
            is_valid_digit=True,
            validator_score=v_score,
            multi_digit_warning=False,
            prep=prep,
            prediction=cand_pred,
            is_reliable=True,
            validation_status="Accepted",
            candidate_prediction=cand_pred,
            segmentation=seg,
            is_experimental_mode=is_experimental,
        )

    # Drawn canvas / default single-digit pipeline
    multi_warn = looks_like_multi_digit(image, prep_options=prep_options)
    prep = preprocess_digit(image, options=prep_options)
    if prep.is_blank or prep.model_input is None:
        return SingleDigitRecognitionResult(
            mode=MODE_SINGLE,
            input_hash="",
            is_blank=True,
            is_valid_digit=False,
            validator_score=0.0,
            multi_digit_warning=False,
            prep=prep,
            prediction=None,
            error_message="Input canvas or image is blank.",
            is_reliable=False,
            validation_status="Rejected",
            is_experimental_mode=is_experimental,
        )

    is_valid, v_score = validate_is_digit(validator_model, prep.model_input)
    cand_pred = predict_digit(cnn_model, prep.model_input)
    if not is_valid:
        return SingleDigitRecognitionResult(
            mode=MODE_SINGLE,
            input_hash=_hash_array(prep.centered),
            is_blank=False,
            is_valid_digit=False,
            validator_score=v_score,
            multi_digit_warning=multi_warn,
            prep=prep,
            prediction=None,
            error_message="Unable to reliably recognize input.",
            is_reliable=False,
            validation_status="Rejected",
            candidate_prediction=cand_pred,
            rejection_reasons=[f"Digit validator rejected this input (score {v_score:.3f} < 0.50)."],
            is_experimental_mode=is_experimental,
        )

    return SingleDigitRecognitionResult(
        mode=MODE_SINGLE,
        input_hash=_hash_array(prep.centered),
        is_blank=False,
        is_valid_digit=True,
        validator_score=v_score,
        multi_digit_warning=multi_warn,
        prep=prep,
        prediction=cand_pred,
        is_reliable=True,
        validation_status="Accepted",
        candidate_prediction=cand_pred,
        is_experimental_mode=is_experimental,
    )


def recognize_multi_digit(
    image: Union[np.ndarray, Image.Image],
    cnn_model: Any,
    validator_model: Optional[Any] = None,
    prep_options: Optional[PreprocessingOptions] = None,
) -> MultiDigitRecognitionResult:
    """Pipeline for Mode 2: Multiple Digit Recognition."""
    is_experimental = prep_options is not None and prep_options.mode == PREP_MODE_COMPLEX
    seg = segment_digits(image, allow_flat_symbols=False, prep_options=prep_options)

    if seg.is_blank and not seg.segmentation_failed:
        return MultiDigitRecognitionResult(
            mode=MODE_MULTI,
            input_hash="",
            is_blank=True,
            segmentation=seg,
            prediction=None,
            error_message="Input canvas or image is blank.",
            is_reliable=False,
            validation_status="Rejected",
            rejection_reasons=["No foreground strokes detected."],
            is_experimental_mode=is_experimental,
        )

    if seg.segmentation_failed and len(seg.digits) == 0:
        return MultiDigitRecognitionResult(
            mode=MODE_MULTI,
            input_hash=_hash_array(seg.annotated_image),
            is_blank=False,
            segmentation=seg,
            prediction=None,
            error_message="Unable to reliably recognize input.",
            is_reliable=False,
            validation_status="Rejected",
            candidate_prediction=None,
            rejection_reasons=[seg.ambiguity_reason or "Reliable digit segmentation failed."],
            is_experimental_mode=is_experimental,
        )

    multi_out = predict_multi_digit(
        cnn_model,
        [d.model_input for d in seg.digits],
        validator_model=validator_model,
    )

    reasons: List[str] = []
    if seg.segmentation_failed or seg.is_ambiguous:
        reasons.append(seg.ambiguity_reason or "Segmentation detected ambiguous or oversized components.")
    for idx, ((is_valid, v_score), pred) in enumerate(
        zip(multi_out.digit_validities, multi_out.digit_predictions)
    ):
        if not is_valid:
            reasons.append(
                f"Region #{idx + 1} (candidate '{pred.predicted_digit}', CNN {pred.confidence:.1%}) "
                f"failed digit validation (score {v_score:.3f} < 0.50)."
            )

    is_reliable = (
        not seg.is_blank
        and not seg.segmentation_failed
        and not seg.is_ambiguous
        and len(seg.digits) > 0
        and multi_out.all_valid
    )

    return MultiDigitRecognitionResult(
        mode=MODE_MULTI,
        input_hash=_hash_array(seg.annotated_image),
        is_blank=False,
        segmentation=seg,
        prediction=multi_out if is_reliable else None,
        error_message=None if is_reliable else "Unable to reliably recognize input.",
        is_reliable=is_reliable,
        validation_status="Accepted" if is_reliable else "Rejected",
        candidate_prediction=multi_out,
        rejection_reasons=reasons,
        is_experimental_mode=is_experimental,
    )


def _classify_expression_token(
    seg_digit,
    cnn_model: Any,
    operator_model: Any,
    validator_model: Optional[Any],
    prev_kind: Optional[str],
    is_last: bool,
) -> ExpressionToken:
    """Classify a segmented symbol as either a digit (0-9) or operator (+, -, ×, ÷, =)."""
    x, y, w, h = seg_digit.bbox
    aspect = w / max(1, h)
    is_dig, v_score = validate_is_digit(validator_model, seg_digit.model_input)
    digit_pred = predict_digit(cnn_model, seg_digit.model_input)
    op_probs = operator_model.predict(seg_digit.model_input, verbose=0)[0]
    op_idx = int(np.argmax(op_probs))
    op_conf = float(op_probs[op_idx])
    op_sym = OPERATORS[op_idx]
    op_details = {label: float(score) for label, score in zip(OPERATORS, op_probs)}

    if aspect >= 2.2 and op_sym in ("-", "=") and op_conf >= 0.55:
        return ExpressionToken(op_sym, "operator", op_conf, seg_digit.centered, True, 1.0, op_details)
    if op_sym == "=" and op_conf >= 0.95 and aspect >= 1.1:
        return ExpressionToken(op_sym, "operator", op_conf, seg_digit.centered, True, 1.0, op_details)

    if prev_kind is None or is_last:
        return ExpressionToken(
            symbol=str(digit_pred.predicted_digit),
            kind="digit",
            confidence=digit_pred.confidence,
            centered_img=seg_digit.centered,
            is_valid=is_dig,
            validator_score=v_score,
        )

    if prev_kind == "operator":
        return ExpressionToken(
            symbol=str(digit_pred.predicted_digit),
            kind="digit",
            confidence=digit_pred.confidence,
            centered_img=seg_digit.centered,
            is_valid=is_dig,
            validator_score=v_score,
        )

    if not is_dig and op_conf >= 0.55:
        return ExpressionToken(
            symbol=op_sym,
            kind="operator",
            confidence=op_conf,
            centered_img=seg_digit.centered,
            is_valid=True,
            validator_score=1.0,
            operator_probabilities=op_details,
        )

    if op_conf > 0.90 and v_score < 0.70:
        return ExpressionToken(
            symbol=op_sym,
            kind="operator",
            confidence=op_conf,
            centered_img=seg_digit.centered,
            is_valid=True,
            validator_score=1.0,
            operator_probabilities=op_details,
        )

    return ExpressionToken(
        symbol=str(digit_pred.predicted_digit),
        kind="digit",
        confidence=digit_pred.confidence,
        centered_img=seg_digit.centered,
        is_valid=is_dig,
        validator_score=v_score,
    )


def recognize_expression(
    image: Union[np.ndarray, Image.Image],
    cnn_model: Any,
    operator_model: Optional[Any],
    validator_model: Optional[Any] = None,
    prep_options: Optional[PreprocessingOptions] = None,
) -> ExpressionRecognitionResult:
    """Pipeline for Mode 3: Mathematical Expression Recognition."""
    is_experimental = prep_options is not None and prep_options.mode == PREP_MODE_COMPLEX
    if operator_model is None:
        empty_seg = segment_digits(np.zeros((28, 28), dtype=np.uint8), allow_flat_symbols=True)
        return ExpressionRecognitionResult(
            mode=MODE_EXPR,
            input_hash="",
            is_blank=True,
            segmentation=empty_seg,
            tokens=[],
            expression_str="",
            calculated_result=None,
            eval_steps=[],
            eval_error=None,
            total_inference_time_ms=0.0,
            error_message="Operator recognition model is not loaded. Run `python train_operator_model.py`.",
            is_reliable=False,
            validation_status="Rejected",
            is_experimental_mode=is_experimental,
        )

    seg = segment_digits(image, allow_flat_symbols=True, prep_options=prep_options)
    if seg.is_blank and not seg.segmentation_failed:
        return ExpressionRecognitionResult(
            mode=MODE_EXPR,
            input_hash="",
            is_blank=True,
            segmentation=seg,
            tokens=[],
            expression_str="",
            calculated_result=None,
            eval_steps=[],
            eval_error=None,
            total_inference_time_ms=0.0,
            error_message="Input canvas or image is blank.",
            is_reliable=False,
            validation_status="Rejected",
            is_experimental_mode=is_experimental,
        )

    if seg.segmentation_failed or len(seg.digits) == 0:
        return ExpressionRecognitionResult(
            mode=MODE_EXPR,
            input_hash=_hash_array(seg.annotated_image),
            is_blank=False,
            segmentation=seg,
            tokens=[],
            expression_str="",
            calculated_result=None,
            eval_steps=[],
            eval_error=None,
            total_inference_time_ms=0.0,
            error_message="Unable to reliably recognize input.",
            is_reliable=False,
            validation_status="Rejected",
            rejection_reasons=[seg.ambiguity_reason or "Could not isolate expression symbols."],
            is_experimental_mode=is_experimental,
        )

    start = time.perf_counter()
    tokens: List[ExpressionToken] = []
    prev_kind: Optional[str] = None
    total = len(seg.digits)

    for idx, d in enumerate(seg.digits):
        tok = _classify_expression_token(
            d,
            cnn_model=cnn_model,
            operator_model=operator_model,
            validator_model=validator_model,
            prev_kind=prev_kind,
            is_last=(idx == total - 1),
        )
        tokens.append(tok)
        prev_kind = tok.kind

    total_ms = (time.perf_counter() - start) * 1000.0
    expr_str = "".join(t.symbol for t in tokens)
    calc_res, steps, eval_err = safe_evaluate_expression(expr_str)

    reasons: List[str] = []
    for idx, tok in enumerate(tokens):
        if tok.kind == "digit" and not tok.is_valid:
            reasons.append(
                f"Token #{idx + 1} (candidate '{tok.symbol}', CNN {tok.confidence:.1%}) "
                f"failed digit validation (score {tok.validator_score:.3f} < 0.50)."
            )

    is_reliable = len(tokens) > 0 and len(reasons) == 0
    return ExpressionRecognitionResult(
        mode=MODE_EXPR,
        input_hash=_hash_array(seg.annotated_image),
        is_blank=False,
        segmentation=seg,
        tokens=tokens,
        expression_str=expr_str,
        calculated_result=calc_res,
        eval_steps=steps,
        eval_error=eval_err,
        total_inference_time_ms=round(total_ms, 2),
        error_message=None if is_reliable else "Unable to reliably recognize input.",
        is_reliable=is_reliable,
        validation_status="Accepted" if is_reliable else "Rejected",
        rejection_reasons=reasons,
        is_experimental_mode=is_experimental,
    )


def dispatch_recognition(
    mode: str,
    image: Union[np.ndarray, Image.Image],
    cnn_model: Any,
    validator_model: Optional[Any] = None,
    operator_model: Optional[Any] = None,
    prep_options: Optional[PreprocessingOptions] = None,
) -> Union[SingleDigitRecognitionResult, MultiDigitRecognitionResult, ExpressionRecognitionResult]:
    """Centralized mode-aware dispatcher. Never falls back silently between modes."""
    extra_kwargs = {"prep_options": prep_options} if prep_options is not None else {}
    if mode == MODE_SINGLE:
        return recognize_single_digit(image, cnn_model, validator_model, **extra_kwargs)
    if mode == MODE_MULTI:
        return recognize_multi_digit(image, cnn_model, validator_model, **extra_kwargs)
    if mode == MODE_EXPR:
        return recognize_expression(image, cnn_model, operator_model, validator_model, **extra_kwargs)
    raise ValueError(f"Unsupported recognition mode: {mode}")
