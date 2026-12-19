"""Page — CNN vs ANN Model Comparison."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.cards import render_empty_state, render_metric_card, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from config import REPORTS_DIR, THEME

apply_theme("Model Comparison")
render_sidebar()

render_page_header(
    "CNN vs ANN Model Comparison",
    "Controlled benchmark comparing the Convolutional Neural Network against an Artificial Neural Network baseline on MNIST.",
)

comp_path = REPORTS_DIR / "model_comparison.json"
ann_path = REPORTS_DIR / "ann_evaluation_metrics.json"

if not comp_path.exists() or not ann_path.exists():
    render_empty_state(
        "Comparison Artifacts Missing",
        "Run `python train_ann.py` to train the ANN baseline and generate benchmark metrics.",
    )
    st.stop()

comp = json.loads(comp_path.read_text(encoding="utf-8"))
cnn = comp["cnn"]
ann = comp["ann"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card("CNN Test Accuracy", f"{cnn['test_accuracy']*100:.2f}%", f"Loss: {cnn['test_loss']:.4f}")
with c2:
    render_metric_card("ANN Test Accuracy", f"{ann['test_accuracy']*100:.2f}%", f"Loss: {ann['test_loss']:.4f}")
with c3:
    render_metric_card("Parameters (CNN / ANN)", f"{cnn['total_parameters']:,} / {ann['total_parameters']:,}", f"Size: {cnn['model_size_kb']} KB vs {ann['model_size_kb']} KB")
with c4:
    render_metric_card("Latency (CNN / ANN)", f"{cnn['avg_inference_ms']} ms / {ann['avg_inference_ms']} ms", "Single-sample CPU average")

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# Bar charts
col1, col2 = st.columns(2)
with col1:
    fig_acc = go.Figure(
        data=[
            go.Bar(name="CNN", x=["Accuracy", "Precision", "Recall", "F1-Score"], y=[cnn["test_accuracy"]*100, cnn["precision"]*100, cnn["recall"]*100, cnn["f1_score"]*100], marker_color=THEME["accent_primary"]),
            go.Bar(name="ANN", x=["Accuracy", "Precision", "Recall", "F1-Score"], y=[ann["test_accuracy"]*100, ann["precision"]*100, ann["recall"]*100, ann["f1_score"]*100], marker_color=THEME["accent_secondary"]),
        ]
    )
    fig_acc.update_layout(
        title="Performance Metrics (%)",
        barmode="group",
        yaxis_range=[95, 100.5],
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font={"color": THEME["text_secondary"]},
        height=350,
    )
    st.plotly_chart(fig_acc, use_container_width=True)

with col2:
    fig_res = go.Figure(
        data=[
            go.Bar(name="CNN", x=["Train Time (s)", "Avg Inference (ms)"], y=[cnn["training_duration_seconds"], cnn["avg_inference_ms"]], marker_color=THEME["accent_primary"]),
            go.Bar(name="ANN", x=["Train Time (s)", "Avg Inference (ms)"], y=[ann["training_duration_seconds"], ann["avg_inference_ms"]], marker_color=THEME["accent_secondary"]),
        ]
    )
    fig_res.update_layout(
        title="Training & Inference Speed",
        barmode="group",
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font={"color": THEME["text_secondary"]},
        height=350,
    )
    st.plotly_chart(fig_res, use_container_width=True)

st.markdown("### Architectural Differences")
st.markdown(
    """
    - **CNN (`DigitVision_CNN`)**: Uses 2D spatial convolutions (`3×3` kernels), Batch Normalization, and MaxPooling to preserve 2D spatial structure and translation invariance, achieving higher accuracy with fewer parameters.
    - **ANN (`DigitVision_ANN`)**: Flattens the `28×28` image into a 784-element 1D vector, losing explicit 2D neighborhood relationships and requiring more dense parameters.
    """
)
