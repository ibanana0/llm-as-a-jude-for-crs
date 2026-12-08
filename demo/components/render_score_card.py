"""Reusable score card component for displaying JudgeScore results."""

import streamlit as st


def render_score_card(score: dict, title: str = "Hasil Evaluasi LLM-as-a-Judge") -> None:
    """Render personalization and explanation scores with their rationales."""
    st.subheader(title)
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Personalization Quality",
            value=f"{score.get('personalization_score', '-')}/5",
        )
        st.info(score.get("personalization_reason", "Tidak ada alasan."))

    with col2:
        st.metric(
            label="Explanation Quality",
            value=f"{score.get('explanation_score', '-')}/5",
        )
        st.info(score.get("explanation_reason", "Tidak ada alasan."))
