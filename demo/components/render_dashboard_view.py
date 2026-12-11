"""Experiment summary dashboard component."""

from pathlib import Path
import pandas as pd
import streamlit as st

from utils.parse_uploaded_dataset import parse_uploaded_dataset
from errors.dispatch_judge_error import dispatch_judge_error


def render_dashboard_view() -> None:
    """Visualize aggregate Personalization & Explanation scores."""
    st.subheader("Summary Dashboard")

    exp_csv = Path(__file__).resolve().parents[2] / "exp" / "evaluation_summary.csv"
    bundled_csv = Path(__file__).resolve().parents[2] / "llm_crs_experiment" / "evaluation_summary.csv"
    default_csv = exp_csv if exp_csv.exists() else bundled_csv
    uploaded = st.file_uploader("Upload Summary (.csv / .json)", type=["csv", "json"], key="dashboard_uploader")

    try:
        if uploaded is not None:
            df = pd.DataFrame(parse_uploaded_dataset(uploaded))
        elif default_csv.exists():
            df = pd.read_csv(default_csv)
        else:
            st.info("Unggah `evaluation_summary.csv` untuk melihat grafik.")
            return

        st.dataframe(df, use_container_width=True)
        score_cols = [c for c in df.columns if "score" in c.lower()]
        idx_col = "model_name" if "model_name" in df.columns else ("model" if "model" in df.columns else None)
        if score_cols and idx_col:
            st.bar_chart(df.set_index(idx_col)[score_cols])
    except Exception as exc:
        dispatch_judge_error(exc)
