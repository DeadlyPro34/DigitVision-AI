"""Page — Explainable AI (Grad-CAM & CNN Feature Maps)."""

import numpy as np
import pandas as pd
import streamlit as st

from components.cards import render_empty_state, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from config import TEST_CSV_PATH
from utils.explainability import compute_gradcam, extract_feature_maps, get_conv_layer_names
from utils.model_loader import get_model_layer_summary, load_trained_model
from utils.prediction import predict_digit

apply_theme("Explainable AI")
render_sidebar()

render_page_header(
    "Explainable AI (Grad-CAM & Feature Maps)",
    "Inspect spatial attention heatmaps (Grad-CAM) and intermediate convolutional layer activations.",
)

model, err = load_trained_model()
if err:
    st.error(err)
    st.stop()

if not TEST_CSV_PATH.exists():
    render_empty_state("Test Dataset Missing", "Run `python prepare_dataset.py` first.")
    st.stop()


@st.cache_data(show_spinner=False)
def _load_sample_digits() -> pd.DataFrame:
    return pd.read_csv(TEST_CSV_PATH, nrows=100)


df = _load_sample_digits()
sample_idx = st.slider("Select MNIST Test Sample Index", min_value=0, max_value=len(df) - 1, value=0)
row = df.iloc[sample_idx]
true_label = int(row["label"])
img_28 = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
tensor = (img_28.astype(np.float32) / 255.0).reshape(1, 28, 28, 1)

pred = predict_digit(model, tensor)
conv_layers = get_conv_layer_names(model)
selected_layer = st.selectbox("Select Convolutional Layer", options=conv_layers, index=len(conv_layers) - 1)

# Grad-CAM
heatmap, overlay, target_cls, used_layer = compute_gradcam(model, tensor, class_idx=pred.predicted_digit, layer_name=selected_layer)

st.markdown("### Grad-CAM Spatial Explanation")
g1, g2, g3, g4 = st.columns(4)
with g1:
    st.image(img_28, caption=f"Input Digit (True: {true_label})", use_column_width=True)
with g2:
    st.image((heatmap * 255).astype(np.uint8), caption=f"Grad-CAM Heatmap ({used_layer})", use_column_width=True)
with g3:
    st.image(overlay, caption=f"Overlay (Pred: {target_cls}, {min(pred.confidence*100, 99.99):.2f}%)", use_column_width=True)
with g4:
    st.info(
        "Grad-CAM uses gradients flowing into the selected convolutional layer to highlight regions that "
        "most influenced the predicted class. It explains model focus, not ground-truth correctness."
    )

# Feature Maps
st.markdown("### Intermediate CNN Feature Maps")
maps, meta = extract_feature_maps(model, tensor, selected_layer, max_filters=16)
st.caption(
    f"Layer: `{meta['layer_name']}` · Output Shape: `{meta['output_shape']}` · "
    f"Showing {meta['displayed_filters']} of {meta['total_filters']} filters · Parameters: {meta['parameters']:,}"
)
cols = st.columns(8)
for i, fmap in enumerate(maps):
    with cols[i % 8]:
        st.image(fmap, caption=f"F{i+1}", use_column_width=True)

st.markdown("### Dynamic Model Architecture")
st.dataframe(pd.DataFrame(get_model_layer_summary(model)), use_container_width=True, hide_index=True)
