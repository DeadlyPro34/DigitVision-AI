"""Sidebar branding and system status component."""

import streamlit as st

from config import MODEL_PATH


def render_sidebar() -> None:
    """Render consistent DigitVision AI branding and model status in the sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.5rem 0 1rem 0; border-bottom: 1px solid #27272A; margin-bottom: 1rem;">
                <div style="font-size: 1.15rem; font-weight: 700; color: #FAFAFA; letter-spacing: -0.02em;">
                    DigitVision AI
                </div>
                <div style="font-size: 0.78rem; color: #A1A1AA; margin-top: 0.15rem;">
                    Handwritten Digit Recognition
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        model_ready = MODEL_PATH.exists()
        status_color = "#22C55E" if model_ready else "#EF4444"
        status_text = "Model Ready" if model_ready else "Model Missing"

        st.markdown(
            f"""
            <div style="background:#18181B; border:1px solid #27272A; border-radius:8px; padding:0.75rem; margin-top:1rem;">
                <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.05em; color:#A1A1AA;">
                    System Status
                </div>
                <div style="display:flex; align-items:center; gap:0.45rem; margin-top:0.35rem; font-size:0.85rem; font-weight:600; color:#FAFAFA;">
                    <span style="width:8px; height:8px; border-radius:50%; background:{status_color}; display:inline-block;"></span>
                    {status_text}
                </div>
                <div style="font-size:0.75rem; color:#A1A1AA; margin-top:0.25rem;">
                    CNN (MNIST 28x28)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
