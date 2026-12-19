"""Recognition Studio: mode-aware drawing and image recognition."""

import hashlib
from dataclasses import asdict
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from components.cards import render_empty_state, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from utils.arithmetic_parser import safe_evaluate_expression
from utils.database import insert_prediction
from utils.dispatcher import (
    MODE_EXPR,
    MODE_MULTI,
    MODE_SINGLE,
    ExpressionRecognitionResult,
    MultiDigitRecognitionResult,
    SingleDigitRecognitionResult,
    dispatch_recognition,
)
from utils.explainability import compute_gradcam
from utils.model_loader import load_operator_model, load_trained_model, load_validator_model
from utils.orientation import (
    conservative_automatic_angle,
    estimate_deskew,
    estimate_orientation,
    exif_corrected_rgb,
    rotate_from_source,
)
from utils.preprocessing import (
    BG_INVERSION_AUTO,
    COLOR_PRESET_AUTO,
    COLOR_PRESET_CUSTOM,
    COLOR_PRESET_HEX,
    COLOR_PRESETS,
    FG_COLOR_AUTO,
    FG_COLOR_CUSTOM,
    FOREGROUND_OPTIONS,
    INVERSION_OPTIONS,
    NOISE_AUTO,
    NOISE_OPTIONS,
    PREP_MODE_AUTO,
    PREP_MODE_COLOR,
    PREP_MODE_COMPLEX,
    PREPROCESSING_MODES,
    PreprocessingOptions,
    suggest_foreground_colors,
)
from utils.segmentation import SegmentationResult, segment_digits
from utils.visualization import plot_probability_distribution

apply_theme("Recognition Studio")
render_sidebar()
render_page_header(
    "Recognition Studio",
    "Draw or upload an input, inspect preprocessing stages, and recognize it with validation.",
)

model, model_error = load_trained_model()
if model_error:
    st.error(model_error)
    st.stop()
validator_model, _ = load_validator_model()
operator_model, operator_error = load_operator_model()

for key, default in {
    "recognition_result": None,
    "recognition_mode": None,
    "last_saved_prediction": None,
    "canvas_generation": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

mode = st.radio(
    "Recognition Mode",
    [MODE_SINGLE, MODE_MULTI, MODE_EXPR],
    horizontal=True,
    key="recognition_mode_selector",
)
if mode != st.session_state.recognition_mode:
    st.session_state.recognition_result = None
    st.session_state.last_saved_prediction = None
    st.session_state.canvas_generation += 1
    st.session_state.recognition_mode = mode

if mode == MODE_EXPR and operator_model is None:
    st.warning(f"Expression prediction is disabled. {operator_error or 'Operator model unavailable.'}")
    st.caption("No digit-only fallback is used for mathematical expressions.")

width, height = {MODE_SINGLE: (280, 280), MODE_MULTI: (560, 240), MODE_EXPR: (620, 220)}[mode]
st.caption(
    {
        MODE_SINGLE: "Draw or upload one handwritten digit.",
        MODE_MULTI: "Draw or upload digits left to right with visible gaps.",
        MODE_EXPR: "Draw or upload an arithmetic expression. Operators need distinct strokes; ÷ dots are grouped with the bar.",
    }[mode]
)


def _render_rejected_guidance(reasons: list[str]) -> None:
    """Display clear rejection banner and actionable recovery instructions."""
    st.error("Unable to reliably recognize input.")
    st.markdown("**Input validation status:** `Rejected`")
    if reasons:
        for r in reasons:
            st.caption(f"• {r}")
    st.info(
        "**How to improve recognition:**\n"
        "- Crop the image tightly around the digits.\n"
        "- Use a plain, uniform background with clear contrast.\n"
        "- Separate touching or overlapping digits.\n"
        "- Adjust preprocessing settings (mode, threshold, inversion, foreground color, or noise reduction)."
    )


def _render_processing_stages(
    original: np.ndarray,
    bg_suppressed: np.ndarray | None,
    binary_mask: np.ndarray | None,
    annotated: np.ndarray | None,
    uploaded_original: np.ndarray | None = None,
    applied_angle: float | None = None,
    exif_orientation: int | None = None,
) -> None:
    """Render the upload orientation, corrected image, foreground, and segmentation stages."""
    st.markdown("#### Processing Stages")
    st.caption("Original Image → Orientation Correction → Foreground Extraction → Segmentation → Character Preprocessing → Recognition")
    stages: list[tuple[np.ndarray, str]] = []
    if uploaded_original is not None:
        stages.append((uploaded_original, "1. Original Upload"))
        angle_text = f" ({applied_angle:+.1f}°)" if applied_angle is not None else ""
        exif_text = f" · EXIF tag {exif_orientation} normalized" if exif_orientation not in (None, 1) else " · EXIF normalized"
        stages.append((original, f"2. Orientation Corrected{angle_text}{exif_text}"))
    else:
        stages.append((original, "1. Original"))
    if bg_suppressed is not None:
        stages.append((bg_suppressed, "3. Foreground Extraction" if uploaded_original is not None else "2. Background Suppression"))
    if binary_mask is not None:
        stages.append((binary_mask, "4. Binary Mask" if uploaded_original is not None else "3. Binary Image"))
    if annotated is not None:
        stages.append((annotated, "5. Segmentation" if uploaded_original is not None else "4. Segmentation"))

    cols = st.columns(len(stages))
    for col, (img_arr, label) in zip(cols, stages):
        with col:
            st.image(img_arr, caption=label, use_column_width=True)


def _build_upload_options(mode_key: str, pil_image: Image.Image) -> PreprocessingOptions:
    """Render upload preprocessing mode and optional advanced controls."""
    prep_mode = st.radio(
        "Preprocessing Mode",
        PREPROCESSING_MODES,
        index=0,
        key=f"prep_mode_{mode_key}",
        help="Automatic adapts to shadows and grayscale/color contrast; Color-Based Extraction uses HSV masking with wraparound.",
    )
    if prep_mode == PREP_MODE_COMPLEX:
        st.caption(
            "**Experimental:** Complex background suppression uses multi-cue Lab/HSV border filtering. "
            "Cluttered or decorative images that cannot be cleanly segmented will still be rejected."
        )

    crop_box = None
    threshold_adj = 0
    manual_thresh = None
    inv_mode = BG_INVERSION_AUTO
    fg_mode = FG_COLOR_AUTO
    target_hex = None
    noise_level = NOISE_AUTO
    color_preset = COLOR_PRESET_AUTO
    hue_tol = 16
    sat_tol = 155
    val_tol = 185

    if prep_mode == PREP_MODE_COLOR:
        st.markdown("##### HSV Color-Based Extraction")
        suggestions = suggest_foreground_colors(pil_image, top_k=3)
        if suggestions:
            st.caption("Suggested dominant foreground colors (click to apply):")
            s_cols = st.columns(len(suggestions))
            for idx, sug in enumerate(suggestions):
                with s_cols[idx]:
                    if st.button(
                        f"{sug.name} ({sug.hex_color})",
                        key=f"sug_btn_{mode_key}_{idx}",
                        use_container_width=True,
                    ):
                        st.session_state[f"color_preset_{mode_key}"] = COLOR_PRESET_CUSTOM
                        st.session_state[f"color_hex_{mode_key}"] = sug.hex_color
                        st.rerun()

        c_sel1, c_sel2 = st.columns([1.3, 1])
        with c_sel1:
            color_preset = st.selectbox(
                "Target Foreground Color",
                COLOR_PRESETS,
                index=0,
                key=f"color_preset_{mode_key}",
            )
        with c_sel2:
            default_picker_hex = (
                suggestions[0].hex_color
                if suggestions
                else COLOR_PRESET_HEX.get(color_preset, "#F97316")
            )
            if color_preset in COLOR_PRESET_HEX:
                default_picker_hex = COLOR_PRESET_HEX[color_preset]
            if color_preset == COLOR_PRESET_CUSTOM:
                target_hex = st.color_picker(
                    "Foreground Color Picker",
                    value=st.session_state.get(f"color_hex_{mode_key}", default_picker_hex),
                    key=f"color_hex_{mode_key}",
                )
            else:
                st.color_picker(
                    "Active Color Preview",
                    value=default_picker_hex,
                    disabled=True,
                    key=f"color_preview_{mode_key}_{color_preset}_{default_picker_hex}",
                )

        t1, t2, t3 = st.columns(3)
        with t1:
            hue_tol = st.slider("Hue Tolerance (±)", 2, 60, 16, 1, key=f"hue_tol_{mode_key}")
        with t2:
            sat_tol = st.slider("Saturation Tol.", 20, 220, 155, 5, key=f"sat_tol_{mode_key}")
        with t3:
            val_tol = st.slider("Brightness Tol.", 20, 220, 185, 5, key=f"val_tol_{mode_key}")

    with st.expander("Advanced Preprocessing Controls", expanded=False):
        st.caption("Fine-tune cropping, thresholding, polarity, foreground color, and denoising before prediction.")
        c_l, c_r, c_t, c_b = st.columns(4)
        with c_l:
            crop_l = st.slider("Crop Left (%)", 0, 45, 0, 1, key=f"crop_l_{mode_key}")
        with c_r:
            crop_r = st.slider("Crop Right (%)", 0, 45, 0, 1, key=f"crop_r_{mode_key}")
        with c_t:
            crop_t = st.slider("Crop Top (%)", 0, 45, 0, 1, key=f"crop_t_{mode_key}")
        with c_b:
            crop_b = st.slider("Crop Bottom (%)", 0, 45, 0, 1, key=f"crop_b_{mode_key}")

        if (crop_l + crop_r) < 90 and (crop_t + crop_b) < 90 and any((crop_l, crop_r, crop_t, crop_b)):
            crop_box = (crop_l / 100.0, crop_t / 100.0, 1.0 - crop_r / 100.0, 1.0 - crop_b / 100.0)
        elif (crop_l + crop_r) >= 90 or (crop_t + crop_b) >= 90:
            st.warning("Crop margins are too large; reset crop margins below 90% total.")

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            threshold_adj = st.slider(
                "Threshold Adjustment",
                -60,
                60,
                0,
                2,
                key=f"thresh_adj_{mode_key}",
                help="Negative values keep fainter strokes; positive values suppress more background.",
            )
        with t_col2:
            use_manual_t = st.checkbox("Manual Threshold Override", value=False, key=f"use_man_t_{mode_key}")
            if use_manual_t:
                manual_thresh = st.slider("Manual Threshold", 10, 245, 128, 2, key=f"man_t_{mode_key}")

        inv_mode = st.selectbox("Background Inversion", INVERSION_OPTIONS, index=0, key=f"inv_mode_{mode_key}")
        if prep_mode != PREP_MODE_COLOR:
            fg_mode = st.selectbox("Foreground Color Selection", FOREGROUND_OPTIONS, index=0, key=f"fg_mode_{mode_key}")
            if fg_mode == FG_COLOR_CUSTOM:
                target_hex = st.color_picker("Target Foreground Color", "#1E3A8A", key=f"fg_hex_{mode_key}")
        noise_level = st.selectbox("Noise Reduction", NOISE_OPTIONS, index=0, key=f"noise_{mode_key}")

    return PreprocessingOptions(
        mode=prep_mode,
        is_uploaded=True,
        crop_box=crop_box,
        threshold_adjustment=threshold_adj,
        manual_threshold=manual_thresh,
        inversion_mode=inv_mode,
        foreground_mode=fg_mode,
        target_color_hex=target_hex,
        noise_reduction=noise_level,
        color_preset=color_preset,
        hue_tolerance=hue_tol,
        saturation_tolerance=sat_tol,
        brightness_tolerance=val_tol,
    )


col_input, col_result = st.columns([1, 1])
input_image = None
input_type = "drawing"
explicit_predict = False
live_predict = False
active_prep_options: PreprocessingOptions | None = None
active_orientation_metadata: dict | None = None

with col_input:
    draw_tab, upload_tab = st.tabs(["Draw Input", "Upload Image"])
    with draw_tab:
        stroke = st.slider("Brush Size", 6, 30, 16 if mode != MODE_SINGLE else 18, 2)
        live = st.toggle("Live Preview", value=False)
        canvas = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=stroke,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=height,
            width=width,
            drawing_mode="freedraw",
            key=f"canvas_{mode}_{st.session_state.canvas_generation}",
        )
        c1, c2 = st.columns(2)
        with c1:
            explicit_predict = st.button(
                "Predict & Save",
                type="primary",
                use_container_width=True,
                disabled=(mode == MODE_EXPR and operator_model is None),
            )
        with c2:
            if st.button("Clear Canvas", use_container_width=True):
                st.session_state.canvas_generation += 1
                st.session_state.recognition_result = None
                st.session_state.last_saved_prediction = None
                st.rerun()
        if canvas.image_data is not None and (explicit_predict or live):
            input_image = canvas.image_data.astype("uint8")
            live_predict = live and not explicit_predict

    with upload_tab:
        uploaded = st.file_uploader(
            "Upload an image of handwritten or printed digits",
            type=["png", "jpg", "jpeg"],
            key=f"upload_{mode}",
        )
        if uploaded:
            try:
                raw_image = Image.open(uploaded)
                raw_display = raw_image.convert("RGB")
                exif_orientation = raw_image.getexif().get(274)
                pil_image = exif_corrected_rgb(raw_image)
                upload_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
                upload_opts = _build_upload_options(mode, pil_image)

                orientation_key = f"orientation_{mode}_{upload_digest[:16]}"
                rotation_key = f"{orientation_key}_manual"
                fine_key = f"{orientation_key}_fine"
                auto_key = f"{orientation_key}_automatic"
                deskew_key = f"{orientation_key}_deskew"
                for state_key, default in ((rotation_key, 0), (fine_key, 0), (auto_key, False), (deskew_key, False)):
                    if state_key not in st.session_state:
                        st.session_state[state_key] = default

                st.markdown("##### Orientation")
                rot_cols = st.columns(4)
                rotate_actions = [("↶ 90°", 90), ("↷ 90°", -90), ("180°", 180), ("Reset", 0)]
                for col, (label, degrees_delta) in zip(rot_cols, rotate_actions):
                    with col:
                        if st.button(label, key=f"{orientation_key}_button_{label}", help=f"{label} from the original upload", use_container_width=True):
                            st.session_state[rotation_key] = 0 if label == "Reset" else (st.session_state[rotation_key] + degrees_delta) % 360
                            if label == "Reset":
                                st.session_state[fine_key] = 0
                                st.session_state[auto_key] = False
                                st.session_state[deskew_key] = False
                            st.session_state.recognition_result = None
                            st.session_state.last_saved_prediction = None
                            st.rerun()

                orient_cols = st.columns(2)
                with orient_cols[0]:
                    auto_orientation = st.toggle("Automatic orientation correction", key=auto_key,
                                                 help="Ranks 0°, 90°, 180°, and 270° using geometry, segmentation, digit validation, and CNN output.")
                with orient_cols[1]:
                    auto_deskew = st.toggle("Deskew slight number tilt", key=deskew_key,
                                            help="Uses the shared line of digit-region centers; individual digit shapes are not deskewed.")
                fine_angle = st.slider("Fine rotation", -45, 45, key=fine_key, help="Additional rotation applied to the original upload.")

                orientation_estimate = None
                automatic_angle = 0
                if auto_orientation:
                    options_hash = hashlib.sha256(repr(asdict(upload_opts)).encode("utf-8")).hexdigest()[:12]
                    estimate_cache_key = f"{orientation_key}_estimate_{options_hash}"
                    orientation_estimate = st.session_state.get(estimate_cache_key)
                    if orientation_estimate is None:
                        orientation_estimate = estimate_orientation(
                            pil_image, mode, model, validator_model, operator_model, upload_opts
                        )
                        st.session_state[estimate_cache_key] = orientation_estimate
                    automatic_angle = conservative_automatic_angle(orientation_estimate)
                    if orientation_estimate.ambiguous:
                        if automatic_angle != orientation_estimate.applied_angle:
                            st.warning(
                                "0° and 180° are similarly plausible. The EXIF-corrected original is kept in place; "
                                "use the rotation buttons if it is upside down. " + orientation_estimate.ambiguity_reason
                            )
                        else:
                            st.warning("Automatic orientation is ambiguous. Check the corrected preview and use the rotation buttons if needed. " + orientation_estimate.ambiguity_reason)
                    st.caption("Candidate scores (geometry 40%, segmentation 25%, validation 20%, CNN 15%): " +
                               " · ".join(f"{candidate.angle}° {candidate.score:.3f}" for candidate in orientation_estimate.candidates))

                manual_angle = int(st.session_state[rotation_key]) + int(fine_angle)
                base_angle = automatic_angle + manual_angle
                orientation_view = rotate_from_source(pil_image, base_angle)
                deskew_estimate = estimate_deskew(orientation_view, upload_opts) if auto_deskew else None
                deskew_angle = deskew_estimate.applied_angle if deskew_estimate and deskew_estimate.reliable else 0.0
                corrected_image = rotate_from_source(pil_image, base_angle + deskew_angle)
                applied_angle = base_angle + deskew_angle
                if deskew_estimate:
                    if deskew_estimate.reliable:
                        st.caption(f"Deskew correction: {deskew_angle:+.2f}°. {deskew_estimate.reason}")
                    elif len(deskew_estimate.reason):
                        st.caption(f"Deskew left unchanged: {deskew_estimate.reason}")

                settings_payload = (mode, upload_digest, repr(asdict(upload_opts)), auto_orientation,
                                    automatic_angle, int(st.session_state[rotation_key]), int(fine_angle),
                                    auto_deskew, round(deskew_angle, 3))
                settings_signature = hashlib.sha256(repr(settings_payload).encode("utf-8")).hexdigest()
                prior_signature = st.session_state.get("upload_settings_signature")
                prior_result = st.session_state.get("recognition_result")
                prior_orientation = (prior_result or {}).get("orientation") or {}
                if prior_result is not None and prior_orientation.get("upload_digest") != upload_digest:
                    st.session_state.recognition_result = None
                    st.session_state.last_saved_prediction = None
                if prior_signature is not None and prior_signature != settings_signature:
                    st.session_state.recognition_result = None
                    st.session_state.last_saved_prediction = None
                st.session_state.upload_settings_signature = settings_signature

                st.image(raw_display, caption=f"Original upload · EXIF orientation {exif_orientation or 'not set'}", use_column_width=True)
                exif_caption = f"EXIF tag {exif_orientation} normalized · " if exif_orientation not in (None, 1) else "EXIF normalized · "
                st.image(corrected_image, caption=f"Corrected preview · {exif_caption}rotation {applied_angle:+.1f}°", use_column_width=True)

                # Live preprocessing preview before running recognition
                preview_seg: SegmentationResult = segment_digits(
                    corrected_image,
                    allow_flat_symbols=(mode == MODE_EXPR),
                    prep_options=upload_opts,
                )
                st.markdown("##### Pre-Recognition Preview")
                mask_caption = "Extracted Foreground Mask" if upload_opts.mode == PREP_MODE_COLOR else "Binary Preview"
                p1, p2 = st.columns(2)
                with p1:
                    st.image(
                        preview_seg.binary_mask if preview_seg.binary_mask is not None else preview_seg.grayscale,
                        caption=mask_caption,
                        use_column_width=True,
                    )
                with p2:
                    st.image(preview_seg.annotated_image, caption="Segmentation Preview", use_column_width=True)

                if preview_seg.characteristics is not None:
                    st.caption(f"Pipeline selected: `{preview_seg.characteristics.method_used}` · Regions: {len(preview_seg.digits)}")
                    if preview_seg.characteristics.hsv_bounds_summary:
                        st.caption(f"HSV mask bounds: `{preview_seg.characteristics.hsv_bounds_summary}`")
                if preview_seg.complexity_warning:
                    st.warning(preview_seg.complexity_warning)
                if preview_seg.segmentation_failed and preview_seg.ambiguity_reason:
                    st.warning(preview_seg.ambiguity_reason)

                if st.button(
                    "Predict Uploaded Image",
                    type="primary",
                    use_container_width=True,
                    disabled=(mode == MODE_EXPR and operator_model is None),
                ):
                    input_image = corrected_image
                    input_type = "upload"
                    explicit_predict = True
                    active_prep_options = upload_opts
                    active_orientation_metadata = {
                        "uploaded_original": np.asarray(raw_display),
                        "corrected_image": np.asarray(corrected_image),
                        "applied_angle": applied_angle,
                        "exif_orientation": exif_orientation,
                        "upload_digest": upload_digest,
                        "automatic_estimate": orientation_estimate,
                        "deskew_estimate": deskew_estimate,
                    }
            except Exception:
                st.error("Invalid or corrupted image. Upload a valid PNG or JPG image.")

if (explicit_predict or live_predict) and input_image is not None:
    result = dispatch_recognition(
        mode,
        input_image,
        model,
        validator_model,
        operator_model,
        prep_options=active_prep_options,
    )
    st.session_state.recognition_result = {
        "mode": mode,
        "input_hash": result.input_hash,
        "result": result,
        "orientation": active_orientation_metadata,
    }

    # Only save strictly reliable, validated predictions to Prediction History
    if explicit_predict and result.input_hash and st.session_state.last_saved_prediction != (mode, result.input_hash):
        if isinstance(result, SingleDigitRecognitionResult) and result.is_reliable and result.prediction is not None:
            pred = result.prediction
            insert_prediction(
                pred.predicted_digit,
                pred.confidence,
                pred.inference_time_ms,
                input_type,
                result.prep.centered,
                str(pred.predicted_digit),
                [pred.confidence],
                "single",
            )
            st.session_state.last_saved_prediction = (mode, result.input_hash)
        elif (
            isinstance(result, MultiDigitRecognitionResult)
            and result.is_reliable
            and result.prediction is not None
            and result.prediction.all_valid
        ):
            out = result.prediction
            insert_prediction(
                int(out.number_str[0]),
                min(p.confidence for p in out.digit_predictions),
                out.total_inference_time_ms,
                input_type,
                result.segmentation.digits[0].centered,
                out.number_str,
                [p.confidence for p in out.digit_predictions],
                "multi",
            )
            st.session_state.last_saved_prediction = (mode, result.input_hash)
        elif (
            isinstance(result, ExpressionRecognitionResult)
            and result.is_reliable
            and result.tokens
            and result.calculated_result is not None
        ):
            first_digit = next((int(t.symbol) for t in result.tokens if t.kind == "digit"), 0)
            insert_prediction(
                first_digit,
                min(t.confidence for t in result.tokens),
                result.total_inference_time_ms,
                input_type,
                result.tokens[0].centered_img,
                result.expression_str,
                [t.confidence for t in result.tokens],
                "expression",
            )
            st.session_state.last_saved_prediction = (mode, result.input_hash)

stored = st.session_state.recognition_result
if stored and stored["mode"] != mode:
    st.session_state.recognition_result = None
    stored = None

with col_result:
    if stored is None:
        render_empty_state("Awaiting Input", "Draw or upload an image to see its mode-specific recognition result.")
    else:
        result = stored["result"]
        orientation = stored.get("orientation") or {}
        uploaded_original = orientation.get("uploaded_original")
        applied_angle = orientation.get("applied_angle")
        exif_orientation = orientation.get("exif_orientation")
        if getattr(result, "is_experimental_mode", False):
            st.info("Experimental mode active: Complex background suppression.")

        if result.is_blank:
            st.warning(result.error_message or "The input appears blank. Add a handwritten mark and predict again.")

        elif isinstance(result, SingleDigitRecognitionResult):
            if result.multi_digit_warning:
                st.warning("Multiple separated marks detected. Multi-Digit mode may fit this input better.")

            if not result.is_reliable or result.prediction is None:
                _render_rejected_guidance(result.rejection_reasons)
                seg_obj = result.segmentation
                _render_processing_stages(
                    result.prep.original,
                    result.prep.bg_suppressed,
                    result.prep.binary_mask,
                    seg_obj.annotated_image if seg_obj is not None else None,
                    uploaded_original,
                    applied_angle,
                    exif_orientation,
                )
                with st.expander("Diagnostic Details (Rejected Candidate — Do Not Rely On)", expanded=False):
                    st.caption(
                        "CNN softmax confidence reflects model activation on the extracted crop, NOT whether the input is a valid digit."
                    )
                    st.write(f"- **Input validation status:** `{result.validation_status}`")
                    st.write(f"- **Digit validator score:** `{result.validator_score:.3f}`")
                    if result.candidate_prediction is not None:
                        cand = result.candidate_prediction
                        st.write(f"- **Rejected candidate digit:** `{cand.predicted_digit}`")
                        st.write(f"- **CNN softmax confidence:** `{cand.confidence:.2%}`")
                    if result.prep.centered is not None:
                        st.image(result.prep.centered, caption="Extracted 28×28 input fed to CNN", width=96)
            else:
                pred = result.prediction
                r1, r2 = st.columns(2)
                with r1:
                    st.metric("Predicted digit", pred.predicted_digit)
                with r2:
                    st.metric("CNN confidence", f"{pred.confidence:.2%}")
                st.markdown(f"**Input validation status:** `Accepted` (validator score `{result.validator_score:.3f}`)")
                st.caption("CNN softmax confidence describes model activation; input validation checks digit plausibility.")
                st.write("Top three classes:", ", ".join(f"{d}: {p:.1%}" for d, p in pred.top_3))
                st.plotly_chart(plot_probability_distribution(pred.probabilities, pred.predicted_digit), use_container_width=True)

                p = result.prep
                seg_obj = result.segmentation
                _render_processing_stages(
                    p.original,
                    p.bg_suppressed,
                    p.binary_mask,
                    seg_obj.annotated_image if seg_obj is not None else None,
                    uploaded_original,
                    applied_angle,
                    exif_orientation,
                )
                st.markdown("#### 5. Individual Digit & 6. Recognition")
                d_col1, d_col2 = st.columns(2)
                with d_col1:
                    st.image([p.cropped, p.centered], caption=["Cropped", "Centered 28×28"], width=110)
                with d_col2:
                    try:
                        _, overlay, cls, layer = compute_gradcam(model, p.model_input, class_idx=pred.predicted_digit)
                        st.image(overlay, caption=f"Grad-CAM · class {cls} · {layer}", width=130)
                    except Exception:
                        pass

        elif isinstance(result, MultiDigitRecognitionResult):
            seg = result.segmentation
            out = result.prediction
            cand_out = result.candidate_prediction

            if not result.is_reliable or out is None:
                _render_rejected_guidance(result.rejection_reasons)
                _render_processing_stages(
                    seg.original,
                    seg.bg_suppressed,
                    seg.binary_mask,
                    seg.annotated_image,
                    uploaded_original,
                    applied_angle,
                    exif_orientation,
                )
                with st.expander("Diagnostic Details (Rejected Candidates — Do Not Rely On)", expanded=False):
                    st.caption(
                        "Rejected candidate predictions are suppressed from the main result and not saved to history. "
                        "CNN softmax confidence is distinct from input validation status."
                    )
                    st.write(f"- **Input validation status:** `{result.validation_status}`")
                    st.write(f"- **Detected regions:** `{len(seg.digits)}` (filtered clutter: `{seg.filtered_components_count}`)")
                    if cand_out is not None:
                        st.write(f"- **Rejected candidate string:** `{cand_out.number_str}`")
                        cols = st.columns(min(5, max(1, len(seg.digits))))
                        for i, (digit, pred, valid) in enumerate(
                            zip(seg.digits, cand_out.digit_predictions, cand_out.digit_validities)
                        ):
                            with cols[i % len(cols)]:
                                st.image(digit.centered, caption=f"#{i+1} · box {digit.bbox}", width=84)
                                st.caption(
                                    f"Cand: {pred.predicted_digit} | CNN: {pred.confidence:.1%} | "
                                    f"Validation: {'Accepted' if valid[0] else 'Rejected'} ({valid[1]:.2f})"
                                )
            else:
                r1, r2 = st.columns(2)
                with r1:
                    st.metric("Recognized number", out.number_str)
                with r2:
                    min_conf = min(p.confidence for p in out.digit_predictions)
                    st.metric("Min CNN confidence", f"{min_conf:.2%}")
                st.markdown(f"**Input validation status:** `Accepted` ({len(seg.digits)} digits · {out.total_inference_time_ms:.1f} ms)")
                st.caption("CNN softmax confidence is shown per digit; every segmented digit passed input validation.")

                _render_processing_stages(
                    seg.original,
                    seg.bg_suppressed,
                    seg.binary_mask,
                    seg.annotated_image,
                    uploaded_original,
                    applied_angle,
                    exif_orientation,
                )
                st.markdown("#### 5. Individual Digits & 6. Recognition")
                cols = st.columns(min(5, max(1, len(seg.digits))))
                for i, (digit, pred, valid) in enumerate(
                    zip(seg.digits, out.digit_predictions, out.digit_validities)
                ):
                    with cols[i % len(cols)]:
                        st.image(digit.centered, caption=f"#{i+1} · box {digit.bbox}", width=90)
                        st.write(
                            f"**{pred.predicted_digit}** · CNN {pred.confidence:.1%} · "
                            f"Validation: {'Accepted' if valid[0] else 'Rejected'}"
                        )

        elif isinstance(result, ExpressionRecognitionResult):
            seg = result.segmentation
            if not result.is_reliable:
                _render_rejected_guidance(result.rejection_reasons)
                _render_processing_stages(
                    seg.original,
                    seg.bg_suppressed,
                    seg.binary_mask,
                    seg.annotated_image,
                    uploaded_original,
                    applied_angle,
                    exif_orientation,
                )
                if result.tokens:
                    with st.expander("Diagnostic Details (Rejected Expression Candidates)", expanded=False):
                        st.write(f"- **Input validation status:** `{result.validation_status}`")
                        st.write(f"- **Rejected candidate expression:** `{result.expression_str}`")
                        chars = st.columns(min(6, max(1, len(result.tokens))))
                        for i, token in enumerate(result.tokens):
                            with chars[i % len(chars)]:
                                st.image(token.centered_img, caption=f"{i+1}: {token.symbol}", width=72)
                                st.caption(
                                    f"CNN: {token.confidence:.1%} | "
                                    f"{'Accepted' if token.is_valid else 'Rejected'}"
                                )
            else:
                _render_processing_stages(
                    seg.original,
                    seg.bg_suppressed,
                    seg.binary_mask,
                    seg.annotated_image,
                    uploaded_original,
                    applied_angle,
                    exif_orientation,
                )
                st.markdown("#### 5. Individual Characters & 6. Recognition")
                edited = st.text_input(
                    "Recognized expression (editable)",
                    value=result.expression_str,
                    key=f"expr_edit_{result.input_hash}",
                )
                value, steps, error = safe_evaluate_expression(edited)
                st.markdown("**Input validation status:** `Accepted`")
                st.write("Arithmetic validation:", "Valid" if error is None else f"Invalid · {error}")
                if error is None:
                    st.metric("Calculated result", f"{value:g}")
                chars = st.columns(min(6, max(1, len(result.tokens))))
                for i, token in enumerate(result.tokens):
                    with chars[i % len(chars)]:
                        st.image(token.centered_img, caption=f"{i+1}: {token.symbol} · {token.kind}", width=72)
                        st.caption(f"CNN confidence {token.confidence:.1%}")
                        if token.operator_probabilities:
                            st.caption("Operator scores: " + " · ".join(
                                f"{symbol} {score:.1%}" for symbol, score in token.operator_probabilities.items()
                            ))
                if steps:
                    st.caption(" · ".join(steps))

if mode == MODE_EXPR and operator_model is not None:
    metrics_path = __import__("config").REPORTS_DIR / "operator_metrics.json"
    if metrics_path.exists():
        st.caption("Operator model validation is based on the recorded held-out synthetic operator set; it does not establish handwritten field accuracy.")
