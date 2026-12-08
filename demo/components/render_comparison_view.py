"""Side-by-side model comparison component."""

import streamlit as st

from utils.run_judge_evaluation import run_judge_evaluation
from errors.dispatch_judge_error import dispatch_judge_error
from components.render_score_card import render_score_card


def render_comparison_view(api_keys: list[str], judge_model: str, judge_prompt: str) -> None:
    """Compare two CRS model responses side-by-side on the same context."""
    st.subheader("Side-by-Side Model Comparison")
    user_profile = st.text_area("User Profile", value="Music Preferences: Indie pop, chillwave, acoustic.", height=70)
    dialogue_context = st.text_area(
        "Dialogue Context & Track Metadata",
        value="User: Cariin lagu yang santai buat nemenin kerja malam.\n"
              "[Recommended Track Metadata]\nTitle: Sunset Lover | Artist: Petit Biscuit | Genres: Chillwave",
        height=90,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        resp_a = st.text_area("Response Model A (mis. Llama-3.2-1B)", height=110, key="cmp_resp_a")
    with col_b:
        resp_b = st.text_area("Response Model B (mis. Gemma-4-E4B)", height=110, key="cmp_resp_b")

    if st.button("Bandingkan Kedua Model", type="primary"):
        res_col_a, res_col_b = st.columns(2)
        with res_col_a:
            try:
                with st.spinner("Menilai Model A..."):
                    score_a = run_judge_evaluation(
                        api_keys, judge_model, judge_prompt, user_profile, dialogue_context, resp_a
                    )
                render_score_card(score_a, title="Skor Model A")
            except Exception as exc:
                dispatch_judge_error(exc)

        with res_col_b:
            try:
                with st.spinner("Menilai Model B..."):
                    score_b = run_judge_evaluation(
                        api_keys, judge_model, judge_prompt, user_profile, dialogue_context, resp_b
                    )
                render_score_card(score_b, title="Skor Model B")
            except Exception as exc:
                dispatch_judge_error(exc)
