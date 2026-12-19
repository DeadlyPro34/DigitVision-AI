"""Page 4 — Dataset Explorer for MNIST."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from components.cards import render_empty_state, render_metric_card, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from config import DATASET_META_PATH, TEST_CSV_PATH, THEME, TRAIN_CSV_PATH
from utils.visualization import plot_class_distribution

apply_theme("Dataset Explorer")
render_sidebar()

render_page_header(
    "Dataset Explorer",
    "Explore the official MNIST handwritten digit dataset (60,000 training and 10,000 testing images).",
)


@st.cache_data(show_spinner=False)
def load_metadata(path_str: str) -> Optional[Dict[str, Any]]:
    p = Path(path_str)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sample_subset(split: str, digit_filter: Optional[int], sample_seed: int) -> pd.DataFrame:
    path = TRAIN_CSV_PATH if split == "Train (60,000)" else TEST_CSV_PATH
    if not path.exists():
        return pd.DataFrame()
    # Read only a slice or chunk to keep UI fast
    df = pd.read_csv(path, nrows=5000)
    if digit_filter is not None:
        df = df[df["label"] == digit_filter]
    if len(df) == 0:
        return df
    return df.sample(n=min(12, len(df)), random_state=sample_seed)


meta = load_metadata(str(DATASET_META_PATH))
if not meta:
    render_empty_state(
        "Dataset Metadata Not Found",
        "Run `python prepare_dataset.py` to download and export the MNIST dataset.",
    )
    st.stop()

# Dataset KPIs
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card("Total Samples", f"{meta['total_samples']:,}", "Official MNIST")
with c2:
    render_metric_card("Training Split", f"{meta['train_samples']:,}", "85.7% of dataset")
with c3:
    render_metric_card("Testing Split", f"{meta['test_samples']:,}", "14.3% of dataset")
with c4:
    render_metric_card("Image Dimensions", "28 × 28 × 1", "Grayscale (0–255)")

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# Class Distribution Charts
dist_col1, dist_col2 = st.columns(2)
with dist_col1:
    st.plotly_chart(
        plot_class_distribution(meta["train_class_distribution"], "Training Set Class Distribution"),
        use_container_width=True,
    )
with dist_col2:
    st.plotly_chart(
        plot_class_distribution(meta["test_class_distribution"], "Testing Set Class Distribution"),
        use_container_width=True,
    )

st.markdown("### Interactive Sample Inspector")
ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1])
with ctrl1:
    split_choice = st.selectbox("Dataset Split", ["Train (60,000)", "Test (10,000)"])
with ctrl2:
    digit_choice = st.selectbox("Filter by Digit", ["All"] + list(range(10)))
with ctrl3:
    if "explorer_seed" not in st.session_state:
        st.session_state.explorer_seed = 42
    if st.button("Refresh Random Samples", use_container_width=True):
        st.session_state.explorer_seed += 1

digit_filter = None if digit_choice == "All" else int(digit_choice)
subset = load_sample_subset(split_choice, digit_filter, st.session_state.explorer_seed)

if subset.empty:
    render_empty_state("No samples found", "Ensure the CSV dataset files exist in `dataset/`.")
else:
    cols = st.columns(6)
    for i, (_, row) in enumerate(subset.iterrows()):
        img = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
        with cols[i % 6]:
            st.image(img, caption=f"Label: {int(row['label'])}", use_column_width=True)

    # Pixel intensity inspection for the first sample
    st.markdown("### Pixel Intensity Heatmap (First Sample)")
    first_row = subset.iloc[0]
    first_img = first_row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
    fig = px.imshow(
        first_img,
        color_continuous_scale="Purples",
        labels={"color": "Intensity"},
        title=f"28×28 Pixel Intensity Matrix (Digit: {int(first_row['label'])})",
    )
    fig.update_layout(
        paper_bgcolor=THEME["bg_card"],
        plot_bgcolor=THEME["bg_card"],
        font={"color": THEME["text_secondary"]},
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

st.caption(f"Source Attribution: {meta.get('source', 'MNIST')}")
