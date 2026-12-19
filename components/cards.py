"""Reusable UI card components for DigitVision AI."""

from typing import Optional

import streamlit as st


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent page header."""
    st.markdown(
        f"""
        <div class="dv-page-header">
            <h1 class="dv-page-title">{title}</h1>
            <div class="dv-page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    subtext: Optional[str] = None,
) -> None:
    """Render a dark-themed metric card."""
    sub_html = f'<div class="dv-metric-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="dv-card">
            <div class="dv-metric-label">{label}</div>
            <div class="dv-metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a clean empty state container."""
    st.markdown(
        f"""
        <div class="dv-empty-state">
            <div style="font-size:1.05rem;font-weight:600;color:#FAFAFA;margin-bottom:0.35rem;">{title}</div>
            <div style="font-size:0.88rem;color:#A1A1AA;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
