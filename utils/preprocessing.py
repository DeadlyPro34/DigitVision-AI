"""Image preprocessing pipeline for handwritten digit recognition and uploaded images."""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from config import IMAGE_SIZE, INPUT_SHAPE

# Preprocessing modes
PREP_MODE_AUTO = "Automatic"
PREP_MODE_CLEAN = "Clean handwritten image"
PREP_MODE_COLOR = "Color-Based Extraction"
PREP_MODE_COMPLEX = "Complex background — Experimental"
PREPROCESSING_MODES = [PREP_MODE_AUTO, PREP_MODE_CLEAN, PREP_MODE_COLOR, PREP_MODE_COMPLEX]

# Color-Based Extraction presets
COLOR_PRESET_AUTO = "Auto (Dominant Foreground)"
COLOR_PRESET_CUSTOM = "Custom"
COLOR_PRESET_HEX = {
    "Red": "#EF2323",
    "Orange": "#F97316",
    "Yellow": "#EAB308",
    "Green": "#2ECC40",
    "Blue": "#2563EB",
    "Purple": "#9333EA",
}
COLOR_PRESETS = [COLOR_PRESET_AUTO, "Red", "Orange", "Yellow", "Green", "Blue", "Purple", COLOR_PRESET_CUSTOM]

# Background inversion options
BG_INVERSION_AUTO = "Auto"
BG_INVERSION_LIGHT_BG = "Light background (dark digits)"
BG_INVERSION_DARK_BG = "Dark background (light digits)"
INVERSION_OPTIONS = [BG_INVERSION_AUTO, BG_INVERSION_LIGHT_BG, BG_INVERSION_DARK_BG]

# Foreground selection options
FG_COLOR_AUTO = "Auto"
FG_COLOR_LUMINANCE = "Grayscale luminance"
FG_COLOR_HSV_COLOR = "Colored ink / HSV saturation"
FG_COLOR_CUSTOM = "Custom target color"
FOREGROUND_OPTIONS = [FG_COLOR_AUTO, FG_COLOR_LUMINANCE, FG_COLOR_HSV_COLOR, FG_COLOR_CUSTOM]

# Noise reduction levels
NOISE_AUTO = "Auto"
NOISE_NONE = "None"
NOISE_LIGHT = "Light"
NOISE_MEDIUM = "Medium"
NOISE_STRONG = "Strong"
NOISE_OPTIONS = [NOISE_AUTO, NOISE_NONE, NOISE_LIGHT, NOISE_MEDIUM, NOISE_STRONG]

MAX_UPLOAD_DIMENSION = 800


@dataclass
class ColorSuggestion:
    """Automatic dominant foreground color suggestion."""

    name: str
    hex_color: str
    hsv: Tuple[int, int, int]
    pixel_fraction: float
    score: float


@dataclass
class PreprocessingOptions:
    """User-configurable and automatic preprocessing controls."""

    mode: str = PREP_MODE_AUTO
    is_uploaded: bool = False
    crop_box: Optional[Tuple[float, float, float, float]] = None  # (left, top, right, bottom) in 0..1
    threshold_adjustment: int = 0
    manual_threshold: Optional[int] = None
    inversion_mode: str = BG_INVERSION_AUTO
    foreground_mode: str = FG_COLOR_AUTO
    target_color_hex: Optional[str] = None
    noise_reduction: str = NOISE_AUTO
    color_preset: str = COLOR_PRESET_AUTO
    hue_tolerance: int = 16
    saturation_tolerance: int = 155
    brightness_tolerance: int = 185


@dataclass
class ImageCharacteristics:
    """Diagnostic summary of analyzed image properties."""

    is_uniform_bg: bool = True
    has_shadow_gradient: bool = False
    is_colored_foreground: bool = False
    is_complex_background: bool = False
    noise_estimate: float = 0.0
    border_mean_luma: float = 0.0
    border_std_luma: float = 0.0
    fg_polarity: str = "light_on_dark"
    method_used: str = "Direct threshold"
    steps_applied: list[str] = field(default_factory=list)
    selected_color_hex: Optional[str] = None
    hsv_bounds_summary: str = ""


@dataclass
class UploadedForegroundResult:
    """Intermediate stages produced for uploaded or mode-aware preprocessing."""

    original: np.ndarray
    bg_suppressed: np.ndarray
    binary_mask: np.ndarray
    grayscale_norm: np.ndarray
    is_blank: bool
    was_inverted: bool
    characteristics: ImageCharacteristics
    is_complex_scene: bool = False
    complexity_warning: str = ""


@dataclass
class PreprocessingResult:
    """Container for intermediate and final single-digit preprocessing outputs."""

    original: np.ndarray
    grayscale: np.ndarray
    cropped: np.ndarray
    centered: np.ndarray
    model_input: Optional[np.ndarray]
    is_blank: bool
    was_inverted: bool
    bg_suppressed: Optional[np.ndarray] = None
    binary_mask: Optional[np.ndarray] = None
    characteristics: Optional[ImageCharacteristics] = None


def _to_grayscale(image: Union[np.ndarray, Image.Image]) -> Tuple[np.ndarray, np.ndarray]:
    """Convert PIL Image or NumPy array to (original_rgb, grayscale_uint8), handling alpha."""
    if isinstance(image, Image.Image):
        if image.mode == "RGBA":
            bg = Image.new("RGBA", image.size, (0, 0, 0, 255))
            composited = Image.alpha_composite(bg, image)
            rgb = np.array(composited.convert("RGB"), dtype=np.uint8)
        else:
            rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)

        if arr.ndim == 2:
            rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = (arr[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            rgb = arr
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return rgb, gray


def _needs_inversion(gray: np.ndarray) -> bool:
    """Detect whether the image has a light background and needs inversion."""
    h, w = gray.shape
    border_pixels = np.concatenate(
        [gray[0, :], gray[h - 1, :], gray[:, 0], gray[:, w - 1]]
    )
    return float(np.median(border_pixels)) > 127.0 if border_pixels.size else False


def _compute_center_of_mass(img: np.ndarray) -> Tuple[float, float]:
    """Compute (cy, cx) center of mass of foreground pixels."""
    total_mass = float(np.sum(img))
    if total_mass <= 0.0:
        return img.shape[0] / 2.0, img.shape[1] / 2.0
    y_indices, x_indices = np.indices(img.shape)
    cy = float(np.sum(y_indices * img) / total_mass)
    cx = float(np.sum(x_indices * img) / total_mass)
    return cy, cx


def _apply_crop_and_scale(
    rgb: np.ndarray,
    crop_box: Optional[Tuple[float, float, float, float]],
    max_dim: int = MAX_UPLOAD_DIMENSION,
) -> np.ndarray:
    """Apply optional fractional crop and downscale oversized uploads while preserving aspect ratio."""
    h, w = rgb.shape[:2]
    out = rgb
    if crop_box is not None:
        l, t, r, b = crop_box
        x1 = max(0, min(w - 2, int(round(l * w))))
        y1 = max(0, min(h - 2, int(round(t * h))))
        x2 = max(x1 + 2, min(w, int(round(r * w))))
        y2 = max(y1 + 2, min(h, int(round(b * h))))
        out = out[y1:y2, x1:x2]

    oh, ow = out.shape[:2]
    longest = max(oh, ow)
    if longest > max_dim:
        scale = max_dim / float(longest)
        new_w = max(2, int(round(ow * scale)))
        new_h = max(2, int(round(oh * scale)))
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return out


def _sample_border_band(arr: np.ndarray, frac: float = 0.05) -> np.ndarray:
    """Sample pixels from a border margin band for robust background estimation."""
    h, w = arr.shape[:2]
    bh = max(1, int(round(h * frac)))
    bw = max(1, int(round(w * frac)))
    top = arr[:bh, :].reshape(-1, *arr.shape[2:])
    bottom = arr[h - bh :, :].reshape(-1, *arr.shape[2:])
    left = arr[bh : h - bh, :bw].reshape(-1, *arr.shape[2:])
    right = arr[bh : h - bh, w - bw :].reshape(-1, *arr.shape[2:])
    parts = [p for p in (top, bottom, left, right) if p.size > 0]
    return np.concatenate(parts, axis=0) if parts else arr.reshape(-1, *arr.shape[2:])


def _estimate_noise_level(gray: np.ndarray) -> float:
    """Estimate high-frequency image noise via MAD of the 3x3 Laplacian."""
    if min(gray.shape) < 8:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    med = float(np.median(lap))
    mad = float(np.median(np.abs(lap - med)))
    return mad


def _estimate_background_surface(gray: np.ndarray, dark_on_light: bool) -> np.ndarray:
    """Estimate smooth illumination/shadow background via downsampled morphological filtering."""
    h, w = gray.shape
    scale_w = max(16, w // 4)
    scale_h = max(16, h // 4)
    small = cv2.resize(gray, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    k = max(9, (min(scale_h, scale_w) // 3) | 1)
    k = min(k, 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if dark_on_light:
        surf_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    else:
        surf_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
    surf_small = cv2.GaussianBlur(surf_small, (5, 5), 0)
    return cv2.resize(surf_small, (w, h), interpolation=cv2.INTER_LINEAR)


def _apply_noise_reduction(img: np.ndarray, level: str, noise_est: float) -> Tuple[np.ndarray, bool]:
    """Apply Gaussian or bilateral smoothing based on requested level and measured noise."""
    if level == NOISE_NONE:
        return img, False
    if level == NOISE_AUTO:
        if noise_est < 6.0:
            return img, False
        if img.ndim == 3:
            return cv2.GaussianBlur(img, (3, 3), 0), True
        return cv2.GaussianBlur(img, (3, 3), 0), True
    if level == NOISE_LIGHT:
        return cv2.GaussianBlur(img, (3, 3), 0), True
    if level == NOISE_MEDIUM:
        return cv2.GaussianBlur(img, (5, 5), 0), True
    if level == NOISE_STRONG:
        if img.ndim == 3:
            denoised = cv2.bilateralFilter(img, 7, 45, 45)
        else:
            denoised = cv2.bilateralFilter(img, 7, 45, 45)
        return cv2.GaussianBlur(denoised, (5, 5), 0), True
    return img, False


def _parse_hex_color(hex_str: str) -> Optional[Tuple[int, int, int]]:
    """Parse '#RRGGBB' into an (R, G, B) tuple."""
    if not hex_str:
        return None
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    r, g, b = (int(np.clip(c, 0, 255)) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _rgb_to_hsv_tuple(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    patch = np.array([[rgb]], dtype=np.uint8)
    hsv_px = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[0, 0]
    return int(hsv_px[0]), int(hsv_px[1]), int(hsv_px[2])


def _name_for_hue(h: int, s: int) -> str:
    """Map OpenCV HSV hue (0..179) and saturation to a human-readable color name."""
    if s < 40:
        return "Neutral"
    if h <= 7 or h >= 165:
        return "Red"
    if h <= 20:
        return "Orange"
    if h <= 34:
        return "Yellow"
    if h <= 85:
        return "Green"
    if h <= 126:
        return "Blue"
    return "Purple"


def _hsv_in_range_wraparound(
    hsv: np.ndarray,
    target_hsv: Tuple[int, int, int],
    hue_tol: int,
    sat_tol: int,
    val_tol: int,
) -> Tuple[np.ndarray, str]:
    """Build an OpenCV HSV mask handling hue wraparound across 0/179."""
    h_t, s_t, v_t = (int(target_hsv[0]), int(target_hsv[1]), int(target_hsv[2]))
    h_tol = int(np.clip(hue_tol, 1, 90))
    s_tol = int(np.clip(sat_tol, 5, 255))
    v_tol = int(np.clip(val_tol, 5, 255))

    s_floor = 45 if s_t >= 60 else 0
    v_floor = 35 if v_t >= 50 else 0
    s_low = max(s_floor, s_t - s_tol)
    s_high = min(255, s_t + s_tol)
    v_low = max(v_floor, v_t - v_tol)
    v_high = min(255, v_t + v_tol)

    if h_tol >= 90:
        mask = cv2.inRange(
            hsv,
            np.array([0, s_low, v_low], dtype=np.uint8),
            np.array([179, s_high, v_high], dtype=np.uint8),
        )
        return mask, f"H:[0..179], S:[{s_low}..{s_high}], V:[{v_low}..{v_high}]"

    h_low = (h_t - h_tol) % 180
    h_high = (h_t + h_tol) % 180

    if h_low <= h_high:
        mask = cv2.inRange(
            hsv,
            np.array([h_low, s_low, v_low], dtype=np.uint8),
            np.array([h_high, s_high, v_high], dtype=np.uint8),
        )
        summary = f"H:[{h_low}..{h_high}], S:[{s_low}..{s_high}], V:[{v_low}..{v_high}]"
    else:
        mask1 = cv2.inRange(
            hsv,
            np.array([0, s_low, v_low], dtype=np.uint8),
            np.array([h_high, s_high, v_high], dtype=np.uint8),
        )
        mask2 = cv2.inRange(
            hsv,
            np.array([h_low, s_low, v_low], dtype=np.uint8),
            np.array([179, s_high, v_high], dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask1, mask2)
        summary = f"H:[{h_low}..179]∪[0..{h_high}], S:[{s_low}..{s_high}], V:[{v_low}..{v_high}]"

    return mask, summary


def _compute_hsv_saliency(
    hsv: np.ndarray,
    target_hsv: Tuple[int, int, int],
    hue_tol: int,
    sat_tol: int,
    val_tol: int,
) -> np.ndarray:
    """Compute a 0..255 foreground intensity map reflecting closeness to target HSV."""
    h_t, s_t, v_t = (float(target_hsv[0]), float(target_hsv[1]), float(target_hsv[2]))
    h_img = hsv[:, :, 0].astype(np.float32)
    s_img = hsv[:, :, 1].astype(np.float32)
    v_img = hsv[:, :, 2].astype(np.float32)

    dh = np.abs(h_img - h_t)
    dh = np.minimum(dh, 180.0 - dh)
    ds = np.maximum(0.0, s_t - s_img)
    dv = np.maximum(0.0, v_t - v_img)

    h_norm = dh / max(1.0, float(hue_tol))
    s_norm = ds / max(1.0, float(sat_tol))
    v_norm = dv / max(1.0, float(val_tol))

    dist = np.sqrt(h_norm * h_norm + 0.5 * s_norm * s_norm + 0.35 * v_norm * v_norm)
    return np.clip(255.0 * (1.0 - dist * 0.65), 0.0, 255.0).astype(np.uint8)


def suggest_foreground_colors(
    image: Union[np.ndarray, Image.Image],
    crop_box: Optional[Tuple[float, float, float, float]] = None,
    top_k: int = 3,
) -> List[ColorSuggestion]:
    """Automatically detect dominant interior chromatic foreground colors (excluding border colors)."""
    rgb_raw, _ = _to_grayscale(image)
    rgb = _apply_crop_and_scale(rgb_raw, crop_box, max_dim=240)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    chromatic = (s_ch >= 45) & (v_ch >= 40)
    total_px = max(1, rgb.shape[0] * rgb.shape[1])
    if int(np.count_nonzero(chromatic)) < max(12, int(0.002 * total_px)):
        return []

    # Compute border hue distribution so background hues along edges are down-weighted
    n_bins = 36
    bin_width = 180.0 / n_bins
    border_hsv = _sample_border_band(hsv, frac=0.06)
    border_chrom = border_hsv[(border_hsv[:, 1] >= 45) & (border_hsv[:, 2] >= 40)]
    border_hist = np.zeros(n_bins, dtype=np.float32)
    if len(border_chrom) > 0:
        b_bins = np.clip((border_chrom[:, 0].astype(np.float32) / bin_width).astype(np.int32), 0, n_bins - 1)
        np.add.at(border_hist, b_bins, 1.0)
        border_hist /= max(1.0, float(len(border_chrom)))

    # Interior priority mask (central 76% of the image)
    hh, ww = rgb.shape[:2]
    yy, xx = np.ogrid[:hh, :ww]
    interior = (
        (yy >= int(0.12 * hh)) & (yy <= int(0.88 * hh))
        & (xx >= int(0.12 * ww)) & (xx <= int(0.88 * ww))
    )

    chrom_ys, chrom_xs = np.where(chromatic)
    h_vals = h_ch[chrom_ys, chrom_xs]
    s_vals = s_ch[chrom_ys, chrom_xs].astype(np.float32)
    is_int = interior[chrom_ys, chrom_xs].astype(np.float32)
    bins = np.clip((h_vals.astype(np.float32) / bin_width).astype(np.int32), 0, n_bins - 1)

    weights = (0.45 + 1.45 * is_int) * (0.5 + 0.5 * s_vals / 255.0)
    weights *= np.maximum(0.12, 1.0 - np.minimum(0.88, border_hist[bins] * 2.5))

    hist = np.zeros(n_bins, dtype=np.float32)
    np.add.at(hist, bins, weights)
    # Circular smoothing across neighboring hue bins
    smoothed = 0.25 * np.roll(hist, 1) + 0.5 * hist + 0.25 * np.roll(hist, -1)

    sorted_bins = np.argsort(smoothed)[::-1]
    chosen_bins: List[int] = []
    for b in sorted_bins:
        if smoothed[b] <= 0:
            break
        # Enforce circular hue separation >= 3 bins (~15 OpenCV units)
        if any(min(abs(int(b) - cb), n_bins - abs(int(b) - cb)) < 3 for cb in chosen_bins):
            continue
        chosen_bins.append(int(b))
        if len(chosen_bins) >= top_k:
            break

    suggestions: List[ColorSuggestion] = []
    for cb in chosen_bins:
        center_h = (cb + 0.5) * bin_width
        dh = np.abs(h_vals.astype(np.float32) - center_h)
        dh = np.minimum(dh, 180.0 - dh)
        near = dh <= 12.0
        if not np.any(near):
            continue

        ys_near = chrom_ys[near]
        xs_near = chrom_xs[near]
        med_rgb = tuple(int(round(c)) for c in np.median(rgb[ys_near, xs_near], axis=0))
        med_hsv = tuple(int(round(c)) for c in np.median(hsv[ys_near, xs_near], axis=0))
        pix_frac = float(len(ys_near)) / float(total_px)
        name = _name_for_hue(med_hsv[0], med_hsv[1])
        suggestions.append(
            ColorSuggestion(
                name=name,
                hex_color=_rgb_to_hex(med_rgb),
                hsv=(med_hsv[0], med_hsv[1], med_hsv[2]),
                pixel_fraction=round(pix_frac, 4),
                score=round(float(smoothed[cb]), 2),
            )
        )

    return suggestions


def _compute_lab_border_distance(lab: np.ndarray, k_clusters: int = 4) -> np.ndarray:
    """Compute perceptual distance of every pixel from dominant border color clusters (0..255)."""
    border_lab = _sample_border_band(lab).astype(np.float32)
    if len(border_lab) == 0:
        return np.zeros(lab.shape[:2], dtype=np.uint8)

    # Subsample border pixels deterministically for fast k-means
    step = max(1, len(border_lab) // 400)
    pts = border_lab[::step]
    k = min(k_clusters, len(pts))
    if k <= 1 or float(np.std(pts)) < 3.0:
        centers = np.median(pts, axis=0, keepdims=True)
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
        _, _, centers = cv2.kmeans(
            pts, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )

    lab_f = lab.astype(np.float32)
    # Compute minimum Euclidean distance in Lab space to border color clusters
    min_dist_sq = np.full(lab.shape[:2], np.inf, dtype=np.float32)
    for center in centers:
        diff = lab_f - center.reshape(1, 1, 3)
        dist_sq = np.sum(diff * diff, axis=2)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    dist = np.sqrt(min_dist_sq)
    # Scale Lab distance cleanly into uint8 [0, 255]
    return np.clip(dist * 2.2, 0, 255).astype(np.uint8)


def _otsu_with_offset(
    intensity: np.ndarray,
    threshold_adjustment: int = 0,
    manual_threshold: Optional[int] = None,
    min_floor: int = 18,
) -> Tuple[np.ndarray, int]:
    """Binarize a 0..255 foreground map using Otsu + offset or an explicit manual threshold."""
    if manual_threshold is not None:
        t_val = int(np.clip(manual_threshold, 1, 254))
    else:
        otsu_t, _ = cv2.threshold(intensity, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t_val = int(np.clip(round(otsu_t) + int(threshold_adjustment), min_floor, 245))
    binary = ((intensity >= t_val) & (intensity >= min_floor)).astype(np.uint8) * 255
    return binary, t_val


def _remove_small_specks(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Remove tiny isolated noise specks without eroding thin digit strokes."""
    if min_area <= 1:
        return binary
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    cleaned = np.zeros_like(binary)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == lbl] = 255
    return cleaned


def _analyze_image(rgb: np.ndarray, gray: np.ndarray, options: PreprocessingOptions) -> ImageCharacteristics:
    """Analyze image luminance, shadows, color contrast, noise, and background complexity."""
    border_gray = _sample_border_band(gray)
    border_mean = float(np.mean(border_gray))
    border_med = float(np.median(border_gray))
    border_std = float(np.std(border_gray))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    border_lab = _sample_border_band(lab).astype(np.float32)
    border_lab_std = float(np.mean(np.std(border_lab, axis=0)))
    border_sat_med = float(np.median(_sample_border_band(hsv[:, :, 1])))

    # Polarity determination
    if options.inversion_mode == BG_INVERSION_LIGHT_BG:
        dark_on_light = True
    elif options.inversion_mode == BG_INVERSION_DARK_BG:
        dark_on_light = False
    else:
        dark_on_light = border_med > 127.0

    # Background surface & shadow gradient check
    bg_surf = _estimate_background_surface(gray, dark_on_light=dark_on_light)
    surf_spread = float(np.percentile(bg_surf, 92) - np.percentile(bg_surf, 8))
    has_shadow = (border_std > 16.0 or surf_spread > 34.0) and border_lab_std < 22.0

    # Color foreground check (e.g., yellow/blue/green ink on white/neutral paper)
    bg_lab_med = np.median(border_lab, axis=0)
    lab_dist = np.linalg.norm(lab.astype(np.float32) - bg_lab_med.reshape(1, 1, 3), axis=2)
    color_p98 = float(np.percentile(lab_dist, 98))
    luma_contrast = float(np.percentile(np.abs(gray.astype(np.float32) - border_med), 98))
    is_colored_fg = (color_p98 > 32.0 and color_p98 > luma_contrast * 1.15) or (
        float(np.percentile(hsv[:, :, 1], 97)) > border_sat_med + 55.0 and border_lab_std < 15.0
    )

    # Complex / cluttered background check
    edges = cv2.Canny(gray, 50, 150)
    border_edges = _sample_border_band(edges)
    border_edge_density = float(np.mean(border_edges > 0))
    total_edge_density = float(np.mean(edges > 0))
    is_complex_bg = (
        border_lab_std > 16.5
        or border_std > 28.0
        or border_edge_density > 0.08
        or (total_edge_density > 0.16 and border_lab_std > 11.0)
    )

    is_uniform_bg = border_std < 14.0 and border_lab_std < 11.0 and not is_complex_bg
    noise_est = _estimate_noise_level(gray)
    polarity = "dark_on_light" if dark_on_light else "light_on_dark"
    if is_colored_fg and luma_contrast < 40.0:
        polarity = "color_contrast"

    return ImageCharacteristics(
        is_uniform_bg=is_uniform_bg,
        has_shadow_gradient=has_shadow,
        is_colored_foreground=is_colored_fg,
        is_complex_background=is_complex_bg,
        noise_estimate=round(noise_est, 2),
        border_mean_luma=round(border_mean, 2),
        border_std_luma=round(border_std, 2),
        fg_polarity=polarity,
    )


def prepare_uploaded_foreground(
    image: Union[np.ndarray, Image.Image],
    options: Optional[PreprocessingOptions] = None,
) -> UploadedForegroundResult:
    """Run adaptive background suppression and binarization for uploaded or canvas images."""
    opts = options or PreprocessingOptions()
    rgb_raw, _ = _to_grayscale(image)
    rgb = _apply_crop_and_scale(rgb_raw, opts.crop_box)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    chars = _analyze_image(rgb, gray, opts)
    steps: list[str] = []

    if opts.crop_box is not None:
        steps.append("Crop applied")

    # Apply requested or adaptive noise reduction before feature extraction
    rgb_proc, denoised_rgb = _apply_noise_reduction(rgb, opts.noise_reduction, chars.noise_estimate)
    gray_proc = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2GRAY)
    if denoised_rgb:
        steps.append(f"Noise reduction ({opts.noise_reduction})")

    dark_on_light = chars.fg_polarity == "dark_on_light"
    if opts.inversion_mode == BG_INVERSION_LIGHT_BG:
        dark_on_light = True
    elif opts.inversion_mode == BG_INVERSION_DARK_BG:
        dark_on_light = False

    # Branch 0: Color-Based Extraction mode (HSV wraparound masking + tolerances)
    if opts.mode == PREP_MODE_COLOR:
        hsv_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2HSV)
        target_rgb: Optional[Tuple[int, int, int]] = None
        target_hsv: Optional[Tuple[int, int, int]] = None
        color_source = ""

        if opts.color_preset in COLOR_PRESET_HEX:
            target_rgb = _parse_hex_color(COLOR_PRESET_HEX[opts.color_preset])
            if target_rgb is not None:
                target_hsv = _rgb_to_hsv_tuple(target_rgb)
                color_source = f"preset '{opts.color_preset}'"
        elif opts.color_preset == COLOR_PRESET_CUSTOM and opts.target_color_hex:
            target_rgb = _parse_hex_color(opts.target_color_hex)
            if target_rgb is not None:
                target_hsv = _rgb_to_hsv_tuple(target_rgb)
                color_source = f"custom {opts.target_color_hex.upper()}"
        else:
            suggestions = suggest_foreground_colors(rgb, top_k=1)
            if suggestions:
                target_hsv = suggestions[0].hsv
                target_rgb = _parse_hex_color(suggestions[0].hex_color)
                color_source = f"auto dominant ({suggestions[0].name} {suggestions[0].hex_color})"
            elif opts.target_color_hex:
                target_rgb = _parse_hex_color(opts.target_color_hex)
                if target_rgb is not None:
                    target_hsv = _rgb_to_hsv_tuple(target_rgb)
                    color_source = f"selected {opts.target_color_hex.upper()}"

        if target_hsv is not None:
            selected_hex = _rgb_to_hex(target_rgb) if target_rgb is not None else None
            # If target color is near-grayscale (low saturation), use Lab/value distance
            if target_hsv[1] < 35 and target_rgb is not None:
                target_patch = np.array([[target_rgb]], dtype=np.uint8)
                target_lab = cv2.cvtColor(target_patch, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
                lab_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2LAB).astype(np.float32)
                dist = np.linalg.norm(lab_img - target_lab.reshape(1, 1, 3), axis=2)
                bg_suppressed = np.clip(255.0 - dist * 2.4, 0, 255).astype(np.uint8)
                binary_mask, t_val = _otsu_with_offset(
                    bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=25
                )
                hsv_summary = f"Near-neutral Lab match (T={t_val})"
            else:
                binary_mask, hsv_summary = _hsv_in_range_wraparound(
                    hsv_img,
                    target_hsv,
                    opts.hue_tolerance,
                    opts.saturation_tolerance,
                    opts.brightness_tolerance,
                )
                bg_suppressed = _compute_hsv_saliency(
                    hsv_img,
                    target_hsv,
                    opts.hue_tolerance,
                    opts.saturation_tolerance,
                    opts.brightness_tolerance,
                )
                if opts.manual_threshold is not None or opts.threshold_adjustment != 0:
                    # Respect manual threshold adjustment if user shifted it
                    adj_t = int(np.clip(128 + opts.threshold_adjustment, 20, 235)) if opts.manual_threshold is None else opts.manual_threshold
                    binary_mask = cv2.bitwise_and(binary_mask, (bg_suppressed >= adj_t).astype(np.uint8) * 255)

            min_speck = max(10, int(0.00025 * gray_proc.size))
            binary_mask = _remove_small_specks(binary_mask, min_speck)
            if opts.noise_reduction in (NOISE_MEDIUM, NOISE_STRONG):
                k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k_open)
                steps.append("Light morphological opening (2x2)")

            # Normalize matched foreground strokes cleanly to full MNIST-like intensity while zeroing background clutter
            if np.any(binary_mask > 0):
                peak = max(1.0, float(np.max(bg_suppressed[binary_mask > 0])))
                rescaled = np.clip(bg_suppressed.astype(np.float32) * (255.0 / peak), 220.0, 255.0)
                bg_suppressed = np.where(binary_mask > 0, rescaled, bg_suppressed // 4).astype(np.uint8)
            else:
                bg_suppressed = (bg_suppressed // 4).astype(np.uint8)
            steps.append(f"HSV color extraction ({color_source}: {hsv_summary})")
            chars.method_used = f"HSV Color-Based Extraction ({color_source})"
            chars.steps_applied = steps
            chars.selected_color_hex = selected_hex
            chars.hsv_bounds_summary = hsv_summary
            is_blank = int(np.count_nonzero(binary_mask)) < 8
            return UploadedForegroundResult(
                original=rgb,
                bg_suppressed=bg_suppressed,
                binary_mask=binary_mask,
                grayscale_norm=bg_suppressed,
                is_blank=is_blank,
                was_inverted=False,
                characteristics=chars,
                is_complex_scene=False,
            )

    # Branch 1: Explicit custom target foreground color (when outside Color-Based Extraction mode)
    if opts.foreground_mode == FG_COLOR_CUSTOM and opts.target_color_hex:
        target_rgb = _parse_hex_color(opts.target_color_hex)
        if target_rgb is not None:
            target_patch = np.array([[target_rgb]], dtype=np.uint8)
            target_lab = cv2.cvtColor(target_patch, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
            lab_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2LAB).astype(np.float32)
            dist = np.linalg.norm(lab_img - target_lab.reshape(1, 1, 3), axis=2)
            bg_suppressed = np.clip(255.0 - dist * 2.4, 0, 255).astype(np.uint8)
            binary_mask, t_val = _otsu_with_offset(
                bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=25
            )
            steps.append(f"Target color Lab distance (T={t_val})")
            chars.method_used = "Custom target foreground color"
            chars.steps_applied = steps
            is_blank = int(np.count_nonzero(binary_mask)) < 6 or float(np.max(bg_suppressed)) < 30
            return UploadedForegroundResult(
                original=rgb,
                bg_suppressed=bg_suppressed,
                binary_mask=binary_mask,
                grayscale_norm=bg_suppressed,
                is_blank=is_blank,
                was_inverted=dark_on_light,
                characteristics=chars,
                is_complex_scene=chars.is_complex_background,
            )

    # Branch 2: Clean handwritten image mode (fast, preserves crisp thin strokes)
    if opts.mode == PREP_MODE_CLEAN or (not opts.is_uploaded and opts.mode == PREP_MODE_AUTO and chars.is_uniform_bg):
        gray_norm = (255 - gray_proc) if dark_on_light else gray_proc.copy()
        use_color = (
            opts.foreground_mode == FG_COLOR_HSV_COLOR
            or (opts.foreground_mode == FG_COLOR_AUTO and chars.is_colored_foreground)
        )
        if use_color and opts.foreground_mode != FG_COLOR_LUMINANCE:
            lab_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2LAB)
            color_map = _compute_lab_border_distance(lab_img, k_clusters=2)
            hsv_s = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2HSV)[:, :, 1]
            bg_suppressed = np.maximum(gray_norm, np.maximum(color_map, (hsv_s * 0.7).astype(np.uint8)))
            steps.append("Color + luminance foreground contrast")
        else:
            # Subtract uniform border floor so off-white paper becomes pure 0
            border_floor = int(np.percentile(_sample_border_band(gray_norm), 85))
            if border_floor < 65:
                bg_suppressed = np.clip(gray_norm.astype(np.int16) - border_floor, 0, 255).astype(np.uint8)
            else:
                bg_suppressed = gray_norm
            steps.append("Polarity normalization")

        if float(np.max(bg_suppressed)) < 22:
            blank = np.zeros_like(gray_proc)
            chars.method_used = "Blank input"
            chars.steps_applied = steps
            return UploadedForegroundResult(
                original=rgb,
                bg_suppressed=blank,
                binary_mask=blank,
                grayscale_norm=blank,
                is_blank=True,
                was_inverted=dark_on_light,
                characteristics=chars,
            )

        if opts.manual_threshold is not None or opts.threshold_adjustment != 0 or opts.is_uploaded:
            binary_mask, t_val = _otsu_with_offset(
                bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=20
            )
            steps.append(f"Otsu thresholding (T={t_val})")
        else:
            binary_mask = (bg_suppressed > 20).astype(np.uint8) * 255
            steps.append("Threshold > 20")

        chars.method_used = "Clean Otsu + polarity normalization" if opts.is_uploaded else "Clean canvas pipeline"
        chars.steps_applied = steps
        is_blank = int(np.count_nonzero(binary_mask)) < 4
        return UploadedForegroundResult(
            original=rgb,
            bg_suppressed=bg_suppressed,
            binary_mask=binary_mask,
            grayscale_norm=bg_suppressed,
            is_blank=is_blank,
            was_inverted=dark_on_light,
            characteristics=chars,
            is_complex_scene=False,
        )

    # Branch 3: Complex background — Experimental mode
    if opts.mode == PREP_MODE_COMPLEX:
        lab_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2LAB)
        hsv_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2HSV)

        # Suppress border color clusters in Lab space
        color_saliency = _compute_lab_border_distance(lab_img, k_clusters=4)

        # Local illumination-corrected luminance difference
        bg_surf = _estimate_background_surface(gray_proc, dark_on_light=dark_on_light)
        if dark_on_light:
            luma_diff = np.clip(bg_surf.astype(np.int16) - gray_proc.astype(np.int16), 0, 255).astype(np.uint8)
        else:
            luma_diff = np.clip(gray_proc.astype(np.int16) - bg_surf.astype(np.int16), 0, 255).astype(np.uint8)

        if opts.foreground_mode == FG_COLOR_LUMINANCE:
            bg_suppressed = luma_diff
            steps.append("Local illumination suppression (luminance)")
        elif opts.foreground_mode == FG_COLOR_HSV_COLOR:
            sat_diff = cv2.absdiff(hsv_img[:, :, 1], int(np.median(_sample_border_band(hsv_img[:, :, 1]))))
            bg_suppressed = np.maximum(color_saliency, sat_diff)
            steps.append("HSV/Lab border-cluster suppression")
        else:
            bg_suppressed = np.maximum(luma_diff, (color_saliency.astype(np.float32) * 0.95).astype(np.uint8))
            steps.append("Multi-cue Lab + illumination background suppression")

        binary_mask, t_val = _otsu_with_offset(
            bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=24
        )
        steps.append(f"Otsu thresholding (T={t_val})")

        # Clean tiny specks via area filter without merging digits
        min_speck = max(12, int(0.0003 * gray_proc.size))
        binary_mask = _remove_small_specks(binary_mask, min_speck)
        if opts.noise_reduction in (NOISE_MEDIUM, NOISE_STRONG):
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k_open)
            steps.append("Light morphological opening (2x2)")

        chars.method_used = "Complex background suppression (Experimental)"
        chars.steps_applied = steps
        is_blank = int(np.count_nonzero(binary_mask)) < 8 or float(np.max(bg_suppressed)) < 25
        return UploadedForegroundResult(
            original=rgb,
            bg_suppressed=bg_suppressed,
            binary_mask=binary_mask,
            grayscale_norm=bg_suppressed,
            is_blank=is_blank,
            was_inverted=dark_on_light,
            characteristics=chars,
            is_complex_scene=True,
            complexity_warning=(
                "Complex background preprocessing is experimental and may fail on decorative or textured scenes."
            ),
        )

    # Branch 4: Automatic mode on uploaded / non-uniform / shadowed / colored images
    lab_img = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2LAB)
    gray_norm = (255 - gray_proc) if dark_on_light else gray_proc.copy()

    if chars.has_shadow_gradient and not chars.is_complex_background:
        # Shadow / uneven illumination pipeline: morphological surface subtraction + adaptive threshold
        bg_surf = _estimate_background_surface(gray_proc, dark_on_light=dark_on_light)
        if dark_on_light:
            luma_fg = np.clip(bg_surf.astype(np.int16) - gray_proc.astype(np.int16), 0, 255).astype(np.uint8)
        else:
            luma_fg = np.clip(gray_proc.astype(np.int16) - bg_surf.astype(np.int16), 0, 255).astype(np.uint8)

        if chars.is_colored_foreground and opts.foreground_mode != FG_COLOR_LUMINANCE:
            color_fg = _compute_lab_border_distance(lab_img, k_clusters=2)
            bg_suppressed = np.maximum(luma_fg, color_fg)
        else:
            bg_suppressed = luma_fg

        # Contrast stretch slightly if faint strokes in shadow
        max_fg = float(np.max(bg_suppressed))
        if max_fg > 20:
            otsu_mask, t_val = _otsu_with_offset(
                bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=18
            )
            # Combine with adaptive threshold on illumination-corrected image to keep sharp strokes
            block_size = max(15, (min(gray_proc.shape) // 8) | 1)
            block_size = min(block_size, 51)
            inv_corrected = 255 - bg_suppressed
            adap = cv2.adaptiveThreshold(
                inv_corrected, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 8
            )
            binary_mask = cv2.bitwise_or(otsu_mask, cv2.bitwise_and(adap, (bg_suppressed > 15).astype(np.uint8) * 255))
            binary_mask = _remove_small_specks(binary_mask, max(8, int(0.00025 * gray_proc.size)))
            steps.append(f"Shadow illumination suppression + Adaptive/Otsu (T={t_val})")
        else:
            binary_mask = np.zeros_like(gray_proc)
        chars.method_used = "Adaptive shadow suppression + Otsu"
    elif chars.is_complex_background:
        # Complex scene in Automatic mode: suppress border palette, remain conservative
        color_saliency = _compute_lab_border_distance(lab_img, k_clusters=4)
        bg_surf = _estimate_background_surface(gray_proc, dark_on_light=dark_on_light)
        luma_fg = (
            np.clip(bg_surf.astype(np.int16) - gray_proc.astype(np.int16), 0, 255).astype(np.uint8)
            if dark_on_light
            else np.clip(gray_proc.astype(np.int16) - bg_surf.astype(np.int16), 0, 255).astype(np.uint8)
        )
        bg_suppressed = np.maximum(luma_fg, (color_saliency.astype(np.float32) * 0.9).astype(np.uint8))
        binary_mask, t_val = _otsu_with_offset(
            bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=25
        )
        binary_mask = _remove_small_specks(binary_mask, max(12, int(0.0003 * gray_proc.size)))
        steps.append(f"Complex background suppression (T={t_val})")
        chars.method_used = "Automatic complex-scene suppression"
    else:
        # Colored ink or mildly uneven uniform paper
        if (
            opts.foreground_mode == FG_COLOR_HSV_COLOR
            or (opts.foreground_mode == FG_COLOR_AUTO and chars.is_colored_foreground)
        ) and opts.foreground_mode != FG_COLOR_LUMINANCE:
            color_fg = _compute_lab_border_distance(lab_img, k_clusters=2)
            hsv_s = cv2.cvtColor(rgb_proc, cv2.COLOR_RGB2HSV)[:, :, 1]
            bg_suppressed = np.maximum(gray_norm, np.maximum(color_fg, (hsv_s * 0.7).astype(np.uint8)))
            steps.append("Color distance + luminance contrast")
            chars.method_used = "Color-aware Otsu thresholding"
        else:
            border_floor = int(np.percentile(_sample_border_band(gray_norm), 85))
            bg_suppressed = np.clip(gray_norm.astype(np.int16) - min(border_floor, 60), 0, 255).astype(np.uint8)
            steps.append("Background floor subtraction")
            chars.method_used = "Otsu thresholding"

        binary_mask, t_val = _otsu_with_offset(
            bg_suppressed, opts.threshold_adjustment, opts.manual_threshold, min_floor=20
        )
        binary_mask = _remove_small_specks(binary_mask, max(6, int(0.0002 * gray_proc.size)))
        steps.append(f"Otsu threshold (T={t_val})")

    chars.steps_applied = steps
    is_blank = int(np.count_nonzero(binary_mask)) < 4 or float(np.max(bg_suppressed)) < 22
    complexity_warn = (
        "Complex or decorative background detected. If recognition fails, crop around the digits or try 'Complex background — Experimental'."
        if chars.is_complex_background
        else ""
    )

    return UploadedForegroundResult(
        original=rgb,
        bg_suppressed=bg_suppressed,
        binary_mask=binary_mask,
        grayscale_norm=bg_suppressed,
        is_blank=is_blank,
        was_inverted=dark_on_light,
        characteristics=chars,
        is_complex_scene=chars.is_complex_background,
        complexity_warning=complexity_warn,
    )


def normalize_cropped_digit(
    cropped_fg: np.ndarray,
    original_rgb: np.ndarray,
    grayscale_norm: np.ndarray,
    was_inverted: bool,
    bg_suppressed: Optional[np.ndarray] = None,
    binary_mask: Optional[np.ndarray] = None,
    characteristics: Optional[ImageCharacteristics] = None,
) -> PreprocessingResult:
    """Normalize a single isolated foreground crop into a 28x28x1 MNIST-aligned tensor."""
    coords = cv2.findNonZero((cropped_fg > 18).astype(np.uint8))
    if coords is None or np.max(cropped_fg) < 22:
        blank_28 = np.zeros(IMAGE_SIZE, dtype=np.uint8)
        return PreprocessingResult(
            original=original_rgb,
            grayscale=grayscale_norm,
            cropped=blank_28,
            centered=blank_28,
            model_input=None,
            is_blank=True,
            was_inverted=was_inverted,
            bg_suppressed=bg_suppressed,
            binary_mask=binary_mask,
            characteristics=characteristics,
        )

    x, y, w, h = cv2.boundingRect(coords)
    cropped = cropped_fg[y : y + h, x : x + w]

    # Preserve aspect ratio and fit within 20x20 box
    target_box = 20
    if w > h:
        new_w = target_box
        new_h = max(1, int(round((h / w) * target_box)))
    else:
        new_h = target_box
        new_w = max(1, int(round((w / h) * target_box)))

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros(IMAGE_SIZE, dtype=np.uint8)
    pad_top = (IMAGE_SIZE[0] - new_h) // 2
    pad_left = (IMAGE_SIZE[1] - new_w) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    cy, cx = _compute_center_of_mass(canvas)
    shift_y = int(round(IMAGE_SIZE[0] / 2.0 - cy))
    shift_x = int(round(IMAGE_SIZE[1] / 2.0 - cx))
    translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    centered = cv2.warpAffine(
        canvas,
        translation_matrix,
        IMAGE_SIZE,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    model_input = (centered.astype(np.float32) / 255.0).reshape(1, *INPUT_SHAPE)

    return PreprocessingResult(
        original=original_rgb,
        grayscale=grayscale_norm,
        cropped=cropped,
        centered=centered,
        model_input=model_input,
        is_blank=False,
        was_inverted=was_inverted,
        bg_suppressed=bg_suppressed,
        binary_mask=binary_mask,
        characteristics=characteristics,
    )


def preprocess_digit(
    image: Union[np.ndarray, Image.Image],
    options: Optional[PreprocessingOptions] = None,
) -> PreprocessingResult:
    """Run preprocessing on a single drawn or uploaded digit."""
    if options is None or not options.is_uploaded:
        original_rgb, gray = _to_grayscale(image)
        was_inverted = _needs_inversion(gray)
        gray_norm = 255 - gray if was_inverted else gray.copy()
        _, thresh = cv2.threshold(gray_norm, 20, 255, cv2.THRESH_TOZERO)
        binary = (thresh > 20).astype(np.uint8) * 255
        return normalize_cropped_digit(
            cropped_fg=thresh,
            original_rgb=original_rgb,
            grayscale_norm=gray_norm,
            was_inverted=was_inverted,
            bg_suppressed=thresh,
            binary_mask=binary,
        )

    fg = prepare_uploaded_foreground(image, options)
    if fg.is_blank:
        blank_28 = np.zeros(IMAGE_SIZE, dtype=np.uint8)
        return PreprocessingResult(
            original=fg.original,
            grayscale=fg.grayscale_norm,
            cropped=blank_28,
            centered=blank_28,
            model_input=None,
            is_blank=True,
            was_inverted=fg.was_inverted,
            bg_suppressed=fg.bg_suppressed,
            binary_mask=fg.binary_mask,
            characteristics=fg.characteristics,
        )

    masked_fg = cv2.bitwise_and(fg.bg_suppressed, fg.binary_mask)
    return normalize_cropped_digit(
        cropped_fg=masked_fg,
        original_rgb=fg.original,
        grayscale_norm=fg.grayscale_norm,
        was_inverted=fg.was_inverted,
        bg_suppressed=fg.bg_suppressed,
        binary_mask=fg.binary_mask,
        characteristics=fg.characteristics,
    )
