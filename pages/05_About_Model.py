"""Page 6 — About the Model (Educational & Architecture Overview)."""

import pandas as pd
import streamlit as st

from components.cards import render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from utils.model_loader import get_model_layer_summary, load_trained_model

apply_theme("About the Model")
render_sidebar()

render_page_header(
    "About the Model",
    "Understanding how DigitVision AI's Convolutional Neural Network processes and classifies handwritten digits.",
)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        """
        ### What is Handwritten Digit Recognition?
        Handwritten digit recognition is the task of classifying images of handwritten numbers (0–9) into their corresponding numeric classes. Because human handwriting varies widely in stroke thickness, slant, scale, and centering, rule-based algorithms struggle—making deep learning ideal.

        ### Why Convolutional Neural Networks (CNNs)?
        CNNs are specialized neural networks for grid-like data such as images. Instead of treating every pixel independently, CNNs use learnable **convolutional filters** that detect spatial hierarchies:
        - **Early layers** detect edges, corners, and stroke segments.
        - **Deeper layers** combine those primitives into loops, curves, and digit-specific shapes.

        ### Key Building Blocks
        - **Conv2D (3×3, ReLU):** Slides learnable kernels across the image to extract feature maps, using ReLU (`max(0, x)`) for non-linearity.
        - **Batch Normalization:** Stabilizes and accelerates training by normalizing layer activations.
        - **MaxPooling2D (2×2):** Downsamples feature maps, reducing computation and adding translation invariance.
        - **Dropout (0.3):** Randomly deactivates 30% of neurons during training to prevent overfitting.
        - **Softmax Output:** Converts raw logits into a 10-class probability distribution summing to 100%.
        """
    )

with col2:
    st.markdown(
        """
        ### Image Preprocessing Pipeline
        Real-world drawings and uploaded photos differ from raw MNIST images. Before inference, DigitVision AI:
        1. Converts the input to grayscale and composites transparent backgrounds.
        2. Automatically detects and inverts light backgrounds to match MNIST (white digit on black background).
        3. Crops tightly to the digit's bounding box across all strokes.
        4. Resizes to fit within a 20×20 box while preserving aspect ratio.
        5. Pads to 28×28 and centers the digit using its **center of mass**.
        6. Normalizes pixel intensities to `[0, 1]`.

        ### Confidence vs. Real-World Accuracy
        - **Model Confidence** is the Softmax probability assigned to the top class for a single input. A high confidence score does not guarantee correctness on out-of-distribution inputs (e.g., non-digit doodles).
        - **Test Accuracy** is the measured percentage of correct predictions across the 10,000 unseen MNIST test images.

        ### Model Limitations
        - Trained exclusively on single-digit 28×28 grayscale images; multi-digit numbers are not segmented.
        - Extreme rotations (>30°), heavy background clutter, or non-digit symbols may produce high-confidence misclassifications.
        """
    )

st.markdown("### CNN Architecture & Layer Summary")
model, err = load_trained_model()
if model is not None:
    layer_rows = get_model_layer_summary(model)
    st.dataframe(pd.DataFrame(layer_rows), use_container_width=True, hide_index=True)
else:
    st.info("Train the model (`python train_model.py`) to inspect live layer shapes and parameter counts.")
