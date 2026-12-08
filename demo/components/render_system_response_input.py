"""Step 2: System Response input (Manual, Pre-generated Experiment, or Live HF Generate)."""

import streamlit as st

from errors.dispatch_judge_error import dispatch_judge_error
from utils.generate_crs_response import CRS_MODELS, generate_crs_response, resolve_hf_token
from utils.load_experiment_responses import load_experiment_responses


def render_system_response_input(
    user_profile: str,
    dialogue_context: str,
    session_id: str = "",
) -> str:
    """Render Step 2 System Response controls with Manual, Experiment, or Live HF Generate."""
    mode = st.radio(
        "Sumber Response",
        options=["Input Manual", "Hasil Eksperimen", "Generate Live (HF)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if mode == "Hasil Eksperimen":
        exp_responses = load_experiment_responses(session_id)
        if not exp_responses:
            st.warning("Belum ada respons pre-generated di `llm_crs_experiment/response/`.")
        else:
            selected_model = st.selectbox("Pilih Model", options=list(exp_responses.keys()))
            st.session_state["active_system_response"] = exp_responses[selected_model]

    elif mode == "Generate Live (HF)":
        col_m, col_btn = st.columns([3, 1])
        with col_m:
            model_name = st.selectbox("Model CRS", options=CRS_MODELS)
        with col_btn:
            st.write("")
            st.write("")
            if st.button("Generate", use_container_width=True):
                try:
                    token = resolve_hf_token(st.session_state.get("hf_token_field", ""))
                    with st.spinner(f"Generating ({model_name})..."):
                        generated = generate_crs_response(
                            model_name=model_name,
                            user_profile=user_profile,
                            dialogue_context=dialogue_context,
                            hf_token=token,
                        )
                    st.session_state["active_system_response"] = generated
                except Exception as exc:
                    dispatch_judge_error(exc)

    else:
        if "active_system_response" in st.session_state and st.session_state.get("last_resp_mode") != "Input Manual":
            st.session_state["active_system_response"] = ""

    st.session_state["last_resp_mode"] = mode
    val = st.session_state.get("active_system_response", "")
    updated = st.text_area("System Response", value=val, height=120)
    st.session_state["active_system_response"] = updated
    return updated
