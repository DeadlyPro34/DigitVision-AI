"""Page 5 — Prediction History backed by SQLite."""

import pandas as pd
import streamlit as st

from components.cards import render_empty_state, render_page_header
from components.sidebar import render_sidebar
from components.theme import apply_theme
from utils.database import (
    clear_predictions,
    delete_prediction,
    fetch_predictions,
    format_local_timestamp,
    init_db,
)

apply_theme("Prediction History")
render_sidebar()
init_db()

render_page_header(
    "Prediction History",
    "Browse, filter, export, and manage locally stored handwritten digit predictions.",
)

# Filters
f1, f2, f3, f4 = st.columns([1, 1, 1.2, 1])
with f1:
    digit_opt = st.selectbox("Filter by Digit", ["All"] + list(range(10)))
with f2:
    type_opt = st.selectbox("Input Type", ["All", "Drawing", "Upload"])
with f3:
    min_conf = st.slider("Min Confidence (%)", min_value=0, max_value=100, value=0, step=5)
with f4:
    sort_order = st.selectbox("Sort by Date", ["Newest First", "Oldest First"])

digit_filter = None if digit_opt == "All" else int(digit_opt)
records = fetch_predictions(
    digit_filter=digit_filter,
    input_type_filter=type_opt,
    min_confidence=min_conf / 100.0,
    sort_desc=(sort_order == "Newest First"),
)

# Action bar
act1, act2, act3 = st.columns([1, 1, 2])
with act1:
    if records:
        export_df = pd.DataFrame(records).drop(columns=["thumbnail_b64"], errors="ignore")
        st.download_button(
            "Export History (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="digitvision_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
with act2:
    if records:
        if "confirm_clear" not in st.session_state:
            st.session_state.confirm_clear = False
        if not st.session_state.confirm_clear:
            if st.button("Clear All History", use_container_width=True):
                st.session_state.confirm_clear = True
                st.rerun()
        else:
            if st.button("Confirm Clear All", type="primary", use_container_width=True):
                clear_predictions()
                st.session_state.confirm_clear = False
                st.rerun()

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

if not records:
    render_empty_state(
        "No Matching Predictions",
        "Try adjusting your filters or make a new prediction in the Recognition Studio.",
    )
else:
    for rec in records:
        conf_pct = min(rec["confidence"] * 100, 99.99)
        badge_cls = "dv-badge-accent"
        pred_display = rec.get("predicted_text") or str(rec["predicted_digit"])
        local_ts = format_local_timestamp(rec["timestamp"])
        mode_label = (rec.get("mode") or "single").capitalize()
        fb_text = rec["feedback_status"].capitalize()
        if rec["correct_digit"] is not None:
            fb_text += f" (Actual: {rec['correct_digit']})"

        row_col1, row_col2 = st.columns([6, 1])
        with row_col1:
            st.markdown(
                f"""
                <div class="dv-card" style="display:flex; align-items:center; justify-content:space-between; padding:0.7rem 1rem; margin-bottom:0.5rem;">
                    <div style="display:flex; align-items:center; gap:0.9rem;">
                        <img src="data:image/png;base64,{rec['thumbnail_b64']}" width="40" height="40" style="border-radius:6px; border:1px solid #27272A; background:#000;" />
                        <div>
                            <div style="font-weight:600; color:#FAFAFA;">
                                ID #{rec['id']} · Predicted: <span style="color:#8B5CF6;">{pred_display}</span>
                            </div>
                            <div style="font-size:0.78rem; color:#A1A1AA;">
                                {mode_label} · {rec['input_type'].capitalize()} · {local_ts} · Feedback: {fb_text}
                            </div>
                        </div>
                    </div>
                    <div style="text-align:right;">
                        <span class="dv-badge {badge_cls}">{conf_pct:.2f}%</span>
                        <div style="font-size:0.75rem; color:#A1A1AA; margin-top:0.2rem;">{rec['inference_time_ms']:.1f} ms</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with row_col2:
            if st.button("Delete", key=f"del_{rec['id']}", use_container_width=True):
                delete_prediction(rec["id"])
                st.rerun()
