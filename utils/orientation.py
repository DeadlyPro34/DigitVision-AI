"""EXIF handling, upload orientation ranking, and conservative number deskewing."""

from dataclasses import dataclass
from math import atan, degrees
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageOps

from utils.preprocessing import PreprocessingOptions


@dataclass
class OrientationCandidate:
    angle: int
    score: float
    geometry_score: float
    segmentation_score: float
    validation_score: float
    cnn_score: float
    detected_regions: int


@dataclass
class OrientationEstimate:
    applied_angle: int
    ambiguous: bool
    candidates: list[OrientationCandidate]
    ambiguity_reason: str = ""


def conservative_automatic_angle(estimate: OrientationEstimate) -> int:
    """Avoid silently flipping a plausible horizontal input by 180 degrees.

    If 0° and 180° are the two closest candidates, the image evidence cannot
    reliably distinguish upright from upside down. Keep the EXIF-normalized
    source orientation and let the user choose with the manual controls.
    """
    top_angles = {candidate.angle for candidate in estimate.candidates[:2]}
    if estimate.ambiguous and top_angles == {0, 180}:
        return 0
    return estimate.applied_angle


@dataclass
class DeskewEstimate:
    applied_angle: float
    reliable: bool
    reason: str


def exif_corrected_rgb(image: Image.Image) -> Image.Image:
    """Apply camera EXIF orientation before converting the upload to RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


def rotate_from_source(image: Image.Image, angle_degrees: float) -> Image.Image:
    """Rotate a source image by an absolute angle, expanding and filling from its border."""
    rgb = image.convert("RGB")
    if abs(angle_degrees) < 0.05:
        return rgb.copy()
    arr = np.asarray(rgb)
    border = np.concatenate((arr[0], arr[-1], arr[:, 0], arr[:, -1]), axis=0)
    fill = tuple(int(v) for v in np.median(border, axis=0))
    return rgb.rotate(float(angle_degrees), resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill)


def _candidate_scores(result: Any, image: Image.Image, angle: int) -> OrientationCandidate:
    seg = getattr(result, "segmentation", None)
    if seg is None and hasattr(result, "prep"):
        seg = getattr(result, "segmentation", None)
    digits = list(getattr(seg, "digits", []) or [])
    count = len(digits)
    if count:
        aspects = np.array([w / max(1, h) for _, _, w, h in (d.bbox for d in digits)], dtype=float)
        aspect_score = float(np.mean(np.exp(-np.abs(np.log(np.maximum(aspects, 1e-3) / 0.72)))))
        centers = np.array([[x + w / 2, y + h / 2] for x, y, w, h in (d.bbox for d in digits)], dtype=float)
        if count > 1:
            y_spread = float(np.std(centers[:, 1]) / max(1, image.height))
            alignment_score = float(np.clip(1.0 - y_spread / 0.14, 0.0, 1.0))
            x_span = float((np.max(centers[:, 0]) - np.min(centers[:, 0])) / max(1, image.width))
            horizontal_layout = float(np.clip(x_span / 0.42, 0.0, 1.0))
        else:
            alignment_score = 0.5
            horizontal_layout = 0.5
        geometry = 0.55 * aspect_score + 0.30 * alignment_score + 0.15 * horizontal_layout
    else:
        geometry = 0.0

    segmentation_score = 0.0 if not count else 0.65
    if seg is not None:
        if not getattr(seg, "segmentation_failed", False):
            segmentation_score += 0.20
        if not getattr(seg, "is_ambiguous", False):
            segmentation_score += 0.15
    segmentation_score = float(np.clip(segmentation_score, 0.0, 1.0))

    validation_values = []
    cnn_values = []
    if hasattr(result, "candidate_prediction") and result.candidate_prediction is not None:
        candidate = result.candidate_prediction
        if hasattr(candidate, "digit_validities"):
            validation_values.extend(float(v[1]) for v in candidate.digit_validities)
        if hasattr(candidate, "digit_predictions"):
            cnn_values.extend(float(p.confidence) for p in candidate.digit_predictions)
        elif hasattr(candidate, "confidence"):
            cnn_values.append(float(candidate.confidence))
    if hasattr(result, "validator_score") and count <= 1:
        validation_values.append(float(result.validator_score))
    if hasattr(result, "tokens"):
        validation_values.extend(float(t.validator_score) for t in result.tokens if t.kind == "digit")
        cnn_values.extend(float(t.confidence) for t in result.tokens)
    validation = float(np.mean(validation_values)) if validation_values else 0.5
    cnn = float(np.mean(cnn_values)) if cnn_values else 0.0

    # Weights are fixed and documented: geometry 0.40, segmentation 0.25,
    # validator 0.20, and mean CNN confidence 0.15. No single signal selects a turn.
    score = 0.40 * geometry + 0.25 * segmentation_score + 0.20 * validation + 0.15 * cnn
    return OrientationCandidate(angle, score, geometry, segmentation_score, validation, cnn, count)


def estimate_orientation(
    image: Image.Image,
    mode: str,
    cnn_model: Any,
    validator_model: Any = None,
    operator_model: Any = None,
    prep_options: Optional[PreprocessingOptions] = None,
    ambiguity_margin: float = 0.06,
) -> OrientationEstimate:
    """Rank four right-angle candidates using geometry, segmentation, validation, and CNN output."""
    from utils.dispatcher import dispatch_recognition

    corrected = image.convert("RGB")
    candidates = []
    for angle in (0, 90, 180, 270):
        view = rotate_from_source(corrected, angle)
        result = dispatch_recognition(
            mode, view, cnn_model, validator_model, operator_model, prep_options=prep_options
        )
        candidates.append(_candidate_scores(result, view, angle))
    candidates.sort(key=lambda c: c.score, reverse=True)
    gap = candidates[0].score - candidates[1].score if len(candidates) > 1 else 1.0
    ambiguous = gap < ambiguity_margin
    return OrientationEstimate(
        applied_angle=candidates[0].angle,
        ambiguous=ambiguous,
        candidates=candidates,
        ambiguity_reason=(
            f"Top orientations are close (score gap {gap:.3f}); choose a rotation manually if the preview is not upright."
            if ambiguous else ""
        ),
    )


def estimate_deskew(
    image: Image.Image,
    prep_options: Optional[PreprocessingOptions] = None,
    max_correction_degrees: float = 8.0,
) -> DeskewEstimate:
    """Estimate small line tilt from multiple digit-box centers; never rotates digits independently."""
    from utils.segmentation import segment_digits

    seg = segment_digits(image, prep_options=prep_options)
    if seg.segmentation_failed or len(seg.digits) < 2:
        return DeskewEstimate(0.0, False, "Deskew needs at least two clean digit regions to estimate a shared baseline.")
    centers = np.array(
        [[x + w / 2, y + h] for x, y, w, h in (d.bbox for d in seg.digits)],
        dtype=np.float64,
    )
    slope, intercept = np.polyfit(centers[:, 0], centers[:, 1], 1)
    fitted = slope * centers[:, 0] + intercept
    residual = float(np.sqrt(np.mean((centers[:, 1] - fitted) ** 2)) / max(1, image.height))
    # PIL's positive angle is counterclockwise; in image coordinates y increases downward.
    correction = degrees(atan(float(slope)))
    if abs(correction) < 1.5:
        return DeskewEstimate(0.0, False, "Shared digit-box baseline tilt is below the 1.5° correction threshold.")
    if abs(correction) > max_correction_degrees or residual > 0.055:
        return DeskewEstimate(0.0, False, "Baseline tilt estimate is too large or inconsistent; left unchanged.")
    return DeskewEstimate(correction, True, "Applied a shared baseline correction from digit-box alignment.")
