"""Prompt and rubric modal editor."""

import streamlit as st


@st.dialog("Prompt & Rubric")
def render_rubric_inspector(judge_prompt: str) -> None:
    """View and edit the LLM-as-a-Judge prompt template in a modal."""
    edited = st.text_area("Judge Prompt Template", value=judge_prompt, height=400)
    if st.button("Simpan Prompt", type="primary"):
        st.session_state["custom_judge_prompt"] = edited
        st.rerun()
