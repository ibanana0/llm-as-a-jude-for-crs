"""Inline credentials and model configuration form."""

import os
import streamlit as st

from errors.dispatch_judge_error import dispatch_judge_error
from utils.generate_crs_response import get_local_inference_status, login_hf, resolve_hf_token


def render_api_key_sidebar() -> tuple[list[str], str]:
    """Render inline configuration for Gemini API keys, Judge model, and HF token."""
    if "api_keys" not in st.session_state:
        env_keys = os.getenv("GEMINI_API_KEYS") or os.getenv("GEMINI_API_KEY") or ""
        st.session_state.api_keys = [k.strip() for k in env_keys.split(",") if k.strip()]

    col_key, col_model, col_add, col_clear = st.columns([3, 2, 1, 1])
    with col_key:
        new_key = st.text_input("Gemini API Key (bisa pisah koma)", type="password")
    with col_model:
        judge_model = st.selectbox(
            "Judge Model",
            options=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
            index=0,
        )
    with col_add:
        st.write("")
        st.write("")
        if st.button("Set Key", use_container_width=True):
            keys = [k.strip() for k in new_key.split(",") if k.strip()]
            for k in keys:
                if k not in st.session_state.api_keys:
                    st.session_state.api_keys.append(k)
    with col_clear:
        st.write("")
        st.write("")
        if st.button("Clear", use_container_width=True):
            st.session_state.api_keys = []

    detected_hf = resolve_hf_token(st.session_state.get("hf_token_input", ""))
    col_hf, col_hf_btn, col_hf_gen = st.columns([3, 1, 1])
    with col_hf:
        hf_input = st.text_input(
            "Hugging Face Token",
            value=detected_hf,
            type="password",
            key="hf_token_field",
        )
    with col_hf_btn:
        st.write("")
        st.write("")
        if st.button("Login HF", use_container_width=True):
            try:
                login_hf(hf_input)
                st.session_state["hf_token_input"] = hf_input
                st.success("HF Connected")
            except Exception as exc:
                dispatch_judge_error(exc)
    with col_hf_gen:
        st.write("")
        st.write("")
        st.link_button("Ambil Token HF", "https://huggingface.co/settings/tokens", use_container_width=True)

    status_parts = []
    if st.session_state.api_keys:
        status_parts.append(f"Gemini Keys: {len(st.session_state.api_keys)}")
    if detected_hf:
        status_parts.append("HF Token: Ready")
    status_parts.append(f"Inference: {get_local_inference_status()}")
    if status_parts:
        st.caption(" | ".join(status_parts))

    return st.session_state.api_keys, judge_model
