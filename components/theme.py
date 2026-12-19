"""Theme injection and page configuration helpers."""

import streamlit as st

from config import ASSETS_DIR


def apply_theme(page_title: str = "DigitVision AI", layout: str = "wide") -> None:
    """Configure Streamlit page settings and inject custom dark SaaS CSS."""
    st.set_page_config(
        page_title=f"{page_title} | DigitVision AI",
        layout=layout,
        initial_sidebar_state="expanded",
    )

    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
