"""Multi-digit segmentation, contour filtering, and bounding-box validation for DigitVision AI."""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from utils.preprocessing import (
    PREP_MODE_AUTO,
    PREP_MODE_COLOR,
    ImageCharacteristics,
    PreprocessingOptions,
    PreprocessingResult,
    _needs_inversion,
    _to_grayscale,
    normalize_cropped_digit,
    prepare_uploaded_foreground,
)


@dataclass
class SegmentedDigit:
    """A single segmented digit region and its preprocessed tensor."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    cropped: np.ndarray
    centered: np.ndarray
    model_input: np.ndarray


@dataclass
class SegmentationResult:
    """Result of multi-digit segmentation."""

    original: np.ndarray
    grayscale: np.ndarray
    annotated_image: np.ndarray
    digits: List[SegmentedDigit]
    is_blank: bool
    is_ambiguous: bool
    ambiguity_reason: str
    bg_suppressed: Optional[np.ndarray] = None
    binary_mask: Optional[np.ndarray] = None
    segmentation_failed: bool = False
    filtered_components_count: int = 0
    characteristics: Optional[ImageCharacteristics] = None
    complexity_warning: str = ""


def _merge_overlapping_boxes(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Merge bounding boxes that overlap significantly on the X-axis (e.g. broken strokes)."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [boxes[0]]

    for x, y, w, h in boxes[1:]:
        px, py, pw, ph = merged[-1]
        x_overlap = max(0, min(px + pw, x + w) - max(px, x))
        y_overlap = max(0, min(py + ph, y + h) - max(py, y))
        min_w = max(1, min(pw, w))
        min_h = max(1, min(ph, h))
        if x_overlap / min_w >= 0.45 and y_overlap / min_h >= 0.25:
            nx = min(px, x)
            ny = min(py, y)
            nw = max(px + pw, x + w) - nx
            nh = max(py + ph, y + h) - ny
            merged[-1] = (nx, ny, nw, nh)
        else:
            merged.append((x, y, w, h))
    return merged


def _group_division_components(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Join the two dots and horizontal bar of ÷ into one left-to-right token."""
    used = set()
    grouped: List[Tuple[int, int, int, int]] = []
    for i, (x, y, w, h) in enumerate(boxes):
        if i in used or w / max(h, 1) < 2.0:
            continue
        cx = x + w / 2
        candidates = []
        for j, (dx, dy, dw, dh) in enumerate(boxes):
            if j == i or j in used or dw / max(dh, 1) > 1.5:
                continue
            dcx = dx + dw / 2
            dcy = dy + dh / 2
            bar_cy = y + h / 2
            if abs(dcx - cx) <= max(5, w * 0.28) and abs(dcy - bar_cy) <= max(24, h * 2.5):
                candidates.append((j, dcy < bar_cy))
        above = [j for j, is_above in candidates if is_above]
        below = [j for j, is_above in candidates if not is_above]
        if above and below:
            chosen = [i, above[0], below[0]]
            used.update(chosen)
            xs = [boxes[k][0] for k in chosen]
            ys = [boxes[k][1] for k in chosen]
            xe = [boxes[k][0] + boxes[k][2] for k in chosen]
            ye = [boxes[k][1] + boxes[k][3] for k in chosen]
            grouped.append((min(xs), min(ys), max(xe) - min(xs), max(ye) - min(ys)))
    return grouped + [box for i, box in enumerate(boxes) if i not in used]


def _group_equality_components(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Join two stacked horizontal strokes into one '=' symbol."""
    used = set()
    grouped: List[Tuple[int, int, int, int]] = []
    for i, (x, y, w, h) in enumerate(boxes):
        if i in used or w < 10 or w / max(h, 1) < 2.0:
            continue
        for j in range(i + 1, len(boxes)):
            dx, dy, dw, dh = boxes[j]
            if j in used or dw < 10 or dw / max(dh, 1) < 2.0:
                continue
            overlap = max(0, min(x + w, dx + dw) - max(x, dx))
            width_ratio = min(w, dw) / max(w, dw)
            vertical_gap = abs((y + h / 2) - (dy + dh / 2))
            if overlap / max(1, min(w, dw)) >= 0.7 and width_ratio >= 0.65 and vertical_gap <= 28:
                used.update((i, j))
                grouped.append(
                    (
                        min(x, dx),
                        min(y, dy),
                        max(x + w, dx + dw) - min(x, dx),
                        max(y + h, dy + dh) - min(y, dy),
                    )
                )
                break
    return grouped + [box for i, box in enumerate(boxes) if i not in used]


def _filter_connected_components(
    binary: np.ndarray,
    allow_flat_symbols: bool,
    is_complex_scene: bool,
    strict_speck_filter: bool = False,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]], int]:
    """Extract and filter candidate bounding boxes using connected components.

    Returns (kept_boxes, frame_like_boxes, filtered_count).
    """
    h_img, w_img = binary.shape
    img_area = max(1, h_img * w_img)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    raw_boxes: List[Tuple[int, int, int, int]] = []
    frame_boxes: List[Tuple[int, int, int, int]] = []
    filtered_count = 0

    min_area = 6 if allow_flat_symbols else (8 if max(h_img, w_img) <= 64 else max(14, int(0.0004 * img_area)))

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        if allow_flat_symbols:
            if (w * h >= 16) and (h >= 3 or w >= 8) and area >= 6:
                raw_boxes.append((x, y, w, h))
            else:
                filtered_count += 1
            continue

        # Filter tiny noise specks
        if area < min_area or h < 8 or w < 2:
            filtered_count += 1
            continue

        # Detect border-touching background frames or giant decorative borders
        touches_edges = int(x <= 2) + int(y <= 2) + int(x + w >= w_img - 2) + int(y + h >= h_img - 2)
        if max(h_img, w_img) > 64 and touches_edges >= 3 and (w >= 0.80 * w_img or h >= 0.80 * h_img):
            frame_boxes.append((x, y, w, h))
            continue

        # Filter thin decorative horizontal stems / lines
        if w / max(1, h) > 3.5 and h < max(14, 0.10 * h_img):
            filtered_count += 1
            continue

        # Filter sparse sprawling decorative vines / noisy edge networks
        extent = area / max(1, w * h)
        if max(h_img, w_img) > 64 and (w * h) > 0.30 * img_area and extent < 0.06:
            filtered_count += 1
            continue

        raw_boxes.append((x, y, w, h))

    # If filtering removed everything but a giant border-touching frame existed, surface it
    # so bounding-box validation cleanly rejects it rather than reporting a blank image.
    if not raw_boxes and frame_boxes:
        raw_boxes = frame_boxes
        frame_boxes = []
    elif frame_boxes:
        filtered_count += len(frame_boxes)

    boxes = _merge_overlapping_boxes(raw_boxes)
    if allow_flat_symbols:
        boxes = _group_equality_components(boxes)
        boxes = _group_division_components(boxes)
    elif len(boxes) > 1:
        max_h = max(b[3] for b in boxes)
        if max_h >= 24:
            kept: List[Tuple[int, int, int, int]] = []
            for b in boxes:
                _, _, bw, bh = b
                # Remove small decorative flecks relative to primary digit height
                if bh < 0.25 * max_h and bw < 0.25 * max_h:
                    filtered_count += 1
                elif (is_complex_scene or strict_speck_filter) and bh < 0.35 * max_h and (bw * bh) < 0.10 * max(x[2] * x[3] for x in boxes):
                    filtered_count += 1
                else:
                    kept.append(b)
            boxes = kept

    boxes.sort(key=lambda b: b[0])
    return boxes, frame_boxes, filtered_count


def _extract_isolated_crop(
    fg_intensity: np.ndarray,
    binary_mask: np.ndarray,
    box: Tuple[int, int, int, int],
    all_boxes: List[Tuple[int, int, int, int]],
    box_idx: int,
    pad: int = 4,
) -> np.ndarray:
    """Crop a single digit region while masking out pixels belonging to neighboring boxes."""
    h_img, w_img = fg_intensity.shape
    x, y, w, h = box
    y1 = max(0, y - pad)
    y2 = min(h_img, y + h + pad)
    x1 = max(0, x - pad)
    x2 = min(w_img, x + w + pad)

    masked_fg = cv2.bitwise_and(fg_intensity, binary_mask)
    crop = masked_fg[y1:y2, x1:x2].copy()

    # Zero out regions belonging strictly to other segmented boxes inside padding
    for j, (ox, oy, ow, oh) in enumerate(all_boxes):
        if j == box_idx:
            continue
        ix1 = max(x1, ox)
        iy1 = max(y1, oy)
        ix2 = min(x2, ox + ow)
        iy2 = min(y2, oy + oh)
        if ix1 < ix2 and iy1 < iy2:
            # Only zero pixels outside the target box itself
            sub_mask = np.ones((iy2 - iy1, ix2 - ix1), dtype=bool)
            tx1 = max(ix1, x)
            ty1 = max(iy1, y)
            tx2 = min(ix2, x + w)
            ty2 = min(iy2, y + h)
            if tx1 < tx2 and ty1 < ty2:
                sub_mask[ty1 - iy1 : ty2 - iy1, tx1 - ix1 : tx2 - ix1] = False
            crop_slice = crop[iy1 - y1 : iy2 - y1, ix1 - x1 : ix2 - x1]
            crop_slice[sub_mask] = 0

    return crop


def segment_digits(
    image: Union[np.ndarray, Image.Image],
    allow_flat_symbols: bool = False,
    prep_options: Optional[PreprocessingOptions] = None,
) -> SegmentationResult:
    """Segment multiple handwritten digits or expression symbols from left to right."""
    use_uploaded_pipeline = prep_options is not None and (
        prep_options.is_uploaded
        or prep_options.crop_box is not None
        or prep_options.manual_threshold is not None
        or prep_options.threshold_adjustment != 0
        or prep_options.mode != PREP_MODE_AUTO
        or prep_options.inversion_mode != "Auto"
        or prep_options.foreground_mode != "Auto"
        or prep_options.noise_reduction != "Auto"
    )

    if use_uploaded_pipeline:
        fg = prepare_uploaded_foreground(image, prep_options)
        original_rgb = fg.original
        gray_norm = fg.grayscale_norm
        fg_intensity = fg.bg_suppressed
        binary = fg.binary_mask
        was_inverted = fg.was_inverted
        characteristics = fg.characteristics
        is_complex_scene = fg.is_complex_scene
        complexity_warning = fg.complexity_warning

        if fg.is_blank:
            return SegmentationResult(
                original=original_rgb,
                grayscale=gray_norm,
                annotated_image=original_rgb.copy(),
                digits=[],
                is_blank=True,
                is_ambiguous=False,
                ambiguity_reason="",
                bg_suppressed=fg_intensity,
                binary_mask=binary,
                segmentation_failed=False,
                characteristics=characteristics,
                complexity_warning=complexity_warning,
            )
    else:
        original_rgb, gray = _to_grayscale(image)
        was_inverted = _needs_inversion(gray)
        gray_norm = 255 - gray if was_inverted else gray.copy()
        _, thresh = cv2.threshold(gray_norm, 20, 255, cv2.THRESH_TOZERO)
        fg_intensity = thresh
        binary = (thresh > 20).astype(np.uint8) * 255
        characteristics = None
        is_complex_scene = False
        complexity_warning = ""

        if np.max(thresh) < 25:
            return SegmentationResult(
                original=original_rgb,
                grayscale=gray_norm,
                annotated_image=original_rgb.copy(),
                digits=[],
                is_blank=True,
                is_ambiguous=False,
                ambiguity_reason="",
                bg_suppressed=fg_intensity,
                binary_mask=binary,
                segmentation_failed=False,
            )

    strict_speck = is_complex_scene or (prep_options is not None and prep_options.mode == PREP_MODE_COLOR)
    boxes, _, filtered_count = _filter_connected_components(
        binary,
        allow_flat_symbols=allow_flat_symbols,
        is_complex_scene=is_complex_scene,
        strict_speck_filter=strict_speck,
    )

    h_img, w_img = binary.shape
    img_area = max(1, h_img * w_img)
    is_ambiguous = False
    segmentation_failed = False
    ambiguity_reason = ""
    annotated = original_rgb.copy()
    segmented: List[SegmentedDigit] = []

    if not boxes:
        segmentation_failed = True
        is_ambiguous = True
        ambiguity_reason = (
            "No valid digit regions could be isolated after background suppression. "
            "Crop tightly around the digits or adjust preprocessing settings."
        )
        return SegmentationResult(
            original=original_rgb,
            grayscale=gray_norm,
            annotated_image=annotated,
            digits=[],
            is_blank=False,
            is_ambiguous=True,
            ambiguity_reason=ambiguity_reason,
            bg_suppressed=fg_intensity,
            binary_mask=binary,
            segmentation_failed=True,
            filtered_components_count=filtered_count,
            characteristics=characteristics,
            complexity_warning=complexity_warning,
        )

    if not allow_flat_symbols and len(boxes) > 12:
        is_ambiguous = True
        segmentation_failed = True
        ambiguity_reason = (
            f"Too many disconnected regions ({len(boxes)}) detected for reliable digit segmentation. "
            "Crop around the digits or use a plain background."
        )

    for idx, (x, y, w, h) in enumerate(boxes):
        touches_edges = int(x <= 2) + int(y <= 2) + int(x + w >= w_img - 2) + int(y + h >= h_img - 2)
        box_area_ratio = (w * h) / img_area

        # Prevent treating an entire complex or unsegmented image as one valid digit
        if not allow_flat_symbols and max(h_img, w_img) > 64:
            whole_image_box = (
                (w >= 0.85 * w_img and h >= 0.85 * h_img)
                or (box_area_ratio >= 0.72 and touches_edges >= 2)
                or (box_area_ratio >= 0.60 and is_complex_scene)
            )
            if whole_image_box:
                is_ambiguous = True
                segmentation_failed = True
                ambiguity_reason = (
                    "Segmentation captured nearly the entire image instead of isolated digits. "
                    "Crop closely around the digits or use a plain background."
                )

        if not allow_flat_symbols and w / max(1, h) > 1.35:
            is_ambiguous = True
            if not ambiguity_reason:
                ambiguity_reason = (
                    "Some digits appear to be touching or overlapping. "
                    "Please leave a small gap between digits for accurate segmentation."
                )
            if is_complex_scene and w / max(1, h) > 2.2:
                segmentation_failed = True

        box_color = (239, 68, 68) if segmentation_failed else (139, 92, 246)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            annotated,
            f"#{idx + 1}",
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            box_color,
            1,
            cv2.LINE_AA,
        )

        crop = _extract_isolated_crop(fg_intensity, binary, (x, y, w, h), boxes, idx, pad=4)
        prep: PreprocessingResult = normalize_cropped_digit(
            cropped_fg=crop,
            original_rgb=original_rgb,
            grayscale_norm=gray_norm,
            was_inverted=was_inverted,
            bg_suppressed=fg_intensity,
            binary_mask=binary,
            characteristics=characteristics,
        )
        if not prep.is_blank and prep.model_input is not None:
            segmented.append(
                SegmentedDigit(
                    bbox=(x, y, w, h),
                    cropped=prep.cropped,
                    centered=prep.centered,
                    model_input=prep.model_input,
                )
            )

    if len(segmented) == 0 and not segmentation_failed:
        segmentation_failed = True
        is_ambiguous = True
        ambiguity_reason = "No valid foreground digit regions remained after filtering."

    return SegmentationResult(
        original=original_rgb,
        grayscale=gray_norm,
        annotated_image=annotated,
        digits=segmented,
        is_blank=False if (segmentation_failed or len(segmented) > 0) else True,
        is_ambiguous=is_ambiguous,
        ambiguity_reason=ambiguity_reason,
        bg_suppressed=fg_intensity,
        binary_mask=binary,
        segmentation_failed=segmentation_failed,
        filtered_components_count=filtered_count,
        characteristics=characteristics,
        complexity_warning=complexity_warning,
    )


def looks_like_multi_digit(
    image: Union[np.ndarray, Image.Image],
    prep_options: Optional[PreprocessingOptions] = None,
) -> bool:
    """Heuristic check for Single Digit mode to warn if multiple separated digits are drawn."""
    seg = segment_digits(image, prep_options=prep_options)
    return len(seg.digits) > 1
