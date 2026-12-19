"""DigitVision AI — Overview Dashboard (Home Page)."""

import base64
import json
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from components.cards import render_empty_state, render_metric_card, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from config import (
    DATASET_META_PATH,
    EVALUATION_METRICS_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    TEST_CSV_PATH,
)
from utils.database import fetch_predictions, format_local_timestamp, get_prediction_stats, init_db

apply_theme("Overview")
render_sidebar()
init_db()


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> Optional[Dict[str, Any]]:
    from pathlib import Path

    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_sample_mnist_digits(num_samples: int = 10) -> list[tuple[int, np.ndarray]]:
    if not TEST_CSV_PATH.exists():
        return []
    df = pd.read_csv(TEST_CSV_PATH, nrows=200)
    samples = []
    for digit in range(num_samples):
        row = df[df["label"] == digit].iloc[0]
        img = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
        samples.append((digit, img))
    return samples


render_page_header(
    "DigitVision AI",
    "Intelligent Handwritten Digit Recognition System powered by a Convolutional Neural Network trained on MNIST.",
)

eval_metrics = load_json_artifact(str(EVALUATION_METRICS_PATH))
dataset_meta = load_json_artifact(str(DATASET_META_PATH))
pred_stats = get_prediction_stats()

model_status = "Ready" if MODEL_PATH.exists() else "Not Trained"
test_acc_str = (
    f"{eval_metrics['test_accuracy'] * 100:.2f}%"
    if eval_metrics and "test_accuracy" in eval_metrics
    else "N/A"
)
total_images_str = (
    f"{dataset_meta['total_samples']:,}"
    if dataset_meta and "total_samples" in dataset_meta
    else "N/A"
)
avg_inf_str = (
    f"{pred_stats['avg_inference_ms']:.1f} ms"
    if pred_stats["total_predictions"] > 0
    else "—"
)

# Top KPI Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    render_metric_card("Model Status", model_status, "Architecture: CNN (28x28x1)")
with col2:
    render_metric_card("Test Accuracy", test_acc_str, "Evaluated on 10,000 MNIST images")
with col3:
    render_metric_card("Dataset Images", total_images_str, f"{NUM_CLASSES} classes (digits 0–9)")
with col4:
    render_metric_card(
        "Total Predictions",
        f"{pred_stats['total_predictions']:,}",
        f"Avg inference: {avg_inf_str}",
    )

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# Quick Action & System Overview
left_col, right_col = st.columns([1.4, 1])

with left_col:
    st.markdown("### Recent Prediction Activity")
    recent = fetch_predictions(limit=5)
    if not recent:
        render_empty_state(
            "No predictions recorded yet",
            "Open the Recognition Studio to draw or upload a handwritten digit.",
        )
    else:
        for rec in recent:
            conf_pct = min(rec["confidence"] * 100, 99.99)
            badge_cls = "dv-badge-accent"
            pred_display = rec.get("predicted_text") or str(rec["predicted_digit"])
            local_ts = format_local_timestamp(rec["timestamp"])
            st.markdown(
                f"""
                <div class="dv-card" style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.6rem; padding:0.75rem 1rem;">
                    <div style="display:flex; align-items:center; gap:0.85rem;">
                        <img src="data:image/png;base64,{rec['thumbnail_b64']}" width="36" height="36" style="border-radius:6px; border:1px solid #27272A; background:#000;" />
                        <div>
                            <div style="font-weight:600; color:#FAFAFA; font-size:0.95rem;">Predicted: {pred_display}</div>
                            <div style="font-size:0.76rem; color:#A1A1AA;">{rec['input_type'].capitalize()} · {local_ts}</div>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <span class="dv-badge {badge_cls}">{conf_pct:.2f}%</span>
                        <div style="font-size:0.74rem; color:#A1A1AA; margin-top:0.2rem;">{rec['inference_time_ms']:.1f} ms</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with right_col:
    st.markdown("### Quick Actions")
    st.markdown(
        """
        <div class="dv-card" style="margin-bottom: 1rem;">
            <div style="font-weight:600; font-size:1rem; color:#FAFAFA; margin-bottom:0.4rem;">
                Launch Recognition Studio
            </div>
            <div style="font-size:0.86rem; color:#A1A1AA; margin-bottom:0.9rem;">
                Draw digits on an interactive canvas or upload handwritten images to inspect real-time CNN predictions and preprocessing stages.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Recognition Studio", type="primary", use_container_width=True):
        st.switch_page("pages/01_Digit_Recognition.py")

    if not MODEL_PATH.exists():
        st.warning(
            "Model file not found. Run `python prepare_dataset.py`, `python train_model.py`, and `python evaluate_model.py`."
        )

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# Sample MNIST Digits
st.markdown("### Sample MNIST Handwritten Digits")
samples = load_sample_mnist_digits(10)
if samples:
    cols = st.columns(10)
    for idx, (digit, img) in enumerate(samples):
        with cols[idx]:
            st.image(img, caption=f"Label: {digit}", use_column_width=True)
else:
    render_empty_state(
        "Dataset not prepared",
        "Run `python prepare_dataset.py` to generate `dataset/mnist_train.csv` and `dataset/mnist_test.csv`.",
    )
