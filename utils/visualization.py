"""Plotly dark-theme chart builders for DigitVision AI."""

from typing import Dict, List

import numpy as np
import plotly.graph_objects as go

from config import THEME


def _base_layout(title: str = "", height: int = 340) -> dict:
    return {
        "title": {"text": title, "font": {"color": THEME["text_primary"], "size": 15}},
        "paper_bgcolor": THEME["bg_card"],
        "plot_bgcolor": THEME["bg_card"],
        "font": {"color": THEME["text_secondary"], "family": "Inter, sans-serif"},
        "height": height,
        "margin": {"l": 40, "r": 20, "t": 45, "b": 40},
        "xaxis": {"gridcolor": THEME["border"], "zerolinecolor": THEME["border"]},
        "yaxis": {"gridcolor": THEME["border"], "zerolinecolor": THEME["border"]},
    }


def plot_probability_distribution(probabilities: List[float], predicted_digit: int) -> go.Figure:
    """Create a horizontal or vertical bar chart for 0-9 class probabilities."""
    digits = [str(i) for i in range(10)]
    colors = [
        THEME["accent_primary"] if i == predicted_digit else "#3F3F46"
        for i in range(10)
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=digits,
                y=[p * 100 for p in probabilities],
                marker_color=colors,
                text=[f"{p * 100:.1f}%" for p in probabilities],
                textposition="outside",
                textfont={"color": THEME["text_primary"], "size": 11},
            )
        ]
    )
    layout = _base_layout("Class Probability Distribution (%)", height=300)
    layout["yaxis"]["range"] = [0, 112]
    layout["xaxis"]["title"] = "Digit Class"
    layout["yaxis"]["title"] = "Probability (%)"
    fig.update_layout(**layout)
    return fig


def plot_training_curves(history: Dict) -> tuple[go.Figure, go.Figure]:
    """Create Training vs Validation Accuracy and Loss Plotly figures."""
    epochs = list(range(1, len(history["accuracy"]) + 1))

    acc_fig = go.Figure()
    acc_fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[v * 100 for v in history["accuracy"]],
            mode="lines+markers",
            name="Train Accuracy",
            line={"color": THEME["accent_primary"], "width": 2.5},
        )
    )
    acc_fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[v * 100 for v in history["val_accuracy"]],
            mode="lines+markers",
            name="Validation Accuracy",
            line={"color": THEME["success"], "width": 2.5},
        )
    )
    acc_layout = _base_layout("Training vs Validation Accuracy (%)", height=340)
    acc_layout["xaxis"]["title"] = "Epoch"
    acc_layout["yaxis"]["title"] = "Accuracy (%)"
    acc_fig.update_layout(**acc_layout)

    loss_fig = go.Figure()
    loss_fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["loss"],
            mode="lines+markers",
            name="Train Loss",
            line={"color": THEME["accent_secondary"], "width": 2.5},
        )
    )
    loss_fig.add_trace(
        go.Scatter(
            x=epochs,
            y=history["val_loss"],
            mode="lines+markers",
            name="Validation Loss",
            line={"color": THEME["warning"], "width": 2.5},
        )
    )
    loss_layout = _base_layout("Training vs Validation Loss", height=340)
    loss_layout["xaxis"]["title"] = "Epoch"
    loss_layout["yaxis"]["title"] = "Loss"
    loss_fig.update_layout(**loss_layout)

    return acc_fig, loss_fig


def plot_confusion_matrix_plotly(cm: List[List[int]]) -> go.Figure:
    """Create an interactive dark-themed confusion matrix heatmap."""
    z = np.array(cm)
    labels = [str(i) for i in range(10)]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale="Purples",
            text=z,
            texttemplate="%{text}",
            textfont={"size": 11},
            hoverongaps=False,
        )
    )
    layout = _base_layout("Confusion Matrix (MNIST Test Set)", height=460)
    layout["xaxis"]["title"] = "Predicted Digit"
    layout["yaxis"]["title"] = "True Digit"
    layout["yaxis"]["autorange"] = "reversed"
    fig.update_layout(**layout)
    return fig


def plot_per_class_metrics(cls_report: Dict) -> go.Figure:
    """Create grouped bar chart of per-class precision, recall, and F1-score."""
    digits = [str(i) for i in range(10)]
    precisions = [cls_report[d]["precision"] * 100 for d in digits]
    recalls = [cls_report[d]["recall"] * 100 for d in digits]
    f1s = [cls_report[d]["f1-score"] * 100 for d in digits]

    fig = go.Figure(
        data=[
            go.Bar(name="Precision", x=digits, y=precisions, marker_color=THEME["accent_primary"]),
            go.Bar(name="Recall", x=digits, y=recalls, marker_color=THEME["accent_secondary"]),
            go.Bar(name="F1-Score", x=digits, y=f1s, marker_color=THEME["success"]),
        ]
    )
    layout = _base_layout("Per-Class Precision, Recall & F1-Score (%)", height=360)
    layout["barmode"] = "group"
    layout["yaxis"]["range"] = [90, 101]
    layout["xaxis"]["title"] = "Digit Class"
    layout["yaxis"]["title"] = "Score (%)"
    fig.update_layout(**layout)
    return fig


def plot_class_distribution(dist: Dict[str, int], title: str) -> go.Figure:
    """Create class distribution bar chart for Dataset Explorer."""
    digits = [str(i) for i in range(10)]
    counts = [dist.get(d, 0) for d in digits]
    fig = go.Figure(
        data=[
            go.Bar(
                x=digits,
                y=counts,
                marker_color=THEME["accent_primary"],
                text=counts,
                textposition="outside",
                textfont={"color": THEME["text_primary"], "size": 11},
            )
        ]
    )
    layout = _base_layout(title, height=330)
    layout["xaxis"]["title"] = "Digit Class"
    layout["yaxis"]["title"] = "Sample Count"
    fig.update_layout(**layout)
    return fig
