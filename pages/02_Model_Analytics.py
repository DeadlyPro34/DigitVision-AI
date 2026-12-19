"""Page 3 — Model Analytics dashboard."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from components.cards import render_empty_state, render_metric_card, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from config import (
    CLASSIFICATION_REPORT_PATH,
    EVALUATION_METRICS_PATH,
    TEST_CSV_PATH,
    TRAINING_HISTORY_PATH,
)
from utils.visualization import (
    plot_confusion_matrix_plotly,
    plot_per_class_metrics,
    plot_training_curves,
)

apply_theme("Model Analytics")
render_sidebar()

render_page_header(
    "Model Analytics",
    "Evaluation metrics, training curves, confusion matrix, and per-class performance from the trained CNN.",
)


@st.cache_data(show_spinner=False)
def _load_json(path_str: str) -> Optional[Dict[str, Any]]:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_test_images_by_indices(indices: tuple[int, ...]) -> Dict[int, np.ndarray]:
    if not TEST_CSV_PATH.exists() or not indices:
        return {}
    df = pd.read_csv(TEST_CSV_PATH)
    result = {}
    for idx in indices:
        if 0 <= idx < len(df):
            result[idx] = df.iloc[idx, 1:].values.astype(np.uint8).reshape(28, 28)
    return result


eval_metrics = _load_json(str(EVALUATION_METRICS_PATH))
train_history = _load_json(str(TRAINING_HISTORY_PATH))
cls_report = _load_json(str(CLASSIFICATION_REPORT_PATH))

if not eval_metrics or not train_history:
    render_empty_state(
        "Evaluation Artifacts Not Found",
        "Run `python train_model.py` and `python evaluate_model.py` to generate real evaluation metrics.",
    )
    st.stop()

# KPI Row 1
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card(
        "Test Accuracy",
        f"{eval_metrics['test_accuracy'] * 100:.2f}%",
        f"Test Loss: {eval_metrics['test_loss']:.4f}",
    )
with c2:
    render_metric_card(
        "Train / Val Accuracy",
        f"{train_history['final_train_accuracy'] * 100:.2f}% / {train_history['final_val_accuracy'] * 100:.2f}%",
        f"Epochs: {train_history['epochs_completed']} / {train_history['max_epochs']}",
    )
with c3:
    render_metric_card(
        "Weighted F1-Score",
        f"{eval_metrics['f1_score_weighted'] * 100:.2f}%",
        f"Precision: {eval_metrics['precision_weighted'] * 100:.2f}% · Recall: {eval_metrics['recall_weighted'] * 100:.2f}%",
    )
with c4:
    render_metric_card(
        "Model Parameters",
        f"{eval_metrics['total_parameters']:,}",
        f"Training Time: {train_history['training_duration_seconds']:.1f}s",
    )

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# Training Curves
acc_fig, loss_fig = plot_training_curves(train_history)
curve_col1, curve_col2 = st.columns(2)
with curve_col1:
    st.plotly_chart(acc_fig, use_container_width=True)
with curve_col2:
    st.plotly_chart(loss_fig, use_container_width=True)

# Confusion Matrix & Per-class Metrics
cm_col, cls_col = st.columns([1.05, 1])
with cm_col:
    st.plotly_chart(
        plot_confusion_matrix_plotly(eval_metrics["confusion_matrix"]),
        use_container_width=True,
    )
with cls_col:
    if cls_report:
        st.plotly_chart(plot_per_class_metrics(cls_report), use_container_width=True)

    # Digit-wise accuracy table
    per_class_acc = eval_metrics.get("per_class_accuracy", {})
    if per_class_acc:
        acc_df = pd.DataFrame(
            [
                {"Digit": k, "Accuracy (%)": round(v * 100, 2)}
                for k, v in per_class_acc.items()
            ]
        )
        st.dataframe(acc_df, use_container_width=True, hide_index=True)

# Sample Correct & Misclassified Examples
st.markdown("### Test Set Prediction Examples")
tab_correct, tab_mis = st.tabs(["Correctly Classified", "Misclassified"])

with tab_correct:
    correct_samples = eval_metrics.get("correct_samples", [])[:10]
    imgs = _load_test_images_by_indices(tuple(s["index"] for s in correct_samples))
    if correct_samples and imgs:
        cols = st.columns(5)
        for i, sample in enumerate(correct_samples):
            with cols[i % 5]:
                st.image(
                    imgs[sample["index"]],
                    caption=f"True: {sample['true_label']} | Pred: {sample['predicted_label']} ({sample['confidence']*100:.1f}%)",
                    use_column_width=True,
                )

with tab_mis:
    mis_samples = eval_metrics.get("misclassified_samples", [])[:10]
    imgs = _load_test_images_by_indices(tuple(s["index"] for s in mis_samples))
    if mis_samples and imgs:
        cols = st.columns(5)
        for i, sample in enumerate(mis_samples):
            with cols[i % 5]:
                st.image(
                    imgs[sample["index"]],
                    caption=f"True: {sample['true_label']} | Pred: {sample['predicted_label']} ({sample['confidence']*100:.1f}%)",
                    use_column_width=True,
                )
    else:
        st.info("No misclassified samples recorded.")
