"""Minimalist 3-step single-page Streamlit app for LLM-as-a-Judge."""

import streamlit as st

from components import (
    render_api_key_sidebar,
    render_comparison_view,
    render_dashboard_view,
    render_dataset_uploader,
    render_manual_input_form,
    render_rubric_inspector,
    render_score_card,
    render_system_response_input,
)
from errors import dispatch_judge_error
from utils import (
    download_hf_dataset,
    load_judge_prompt,
    load_random_local_dataset,
    run_judge_evaluation,
)

st.set_page_config(page_title="Judge", layout="wide")

col_title, col_rubric = st.columns([5, 1])
with col_title:
    st.title("Judge")
with col_rubric:
    try:
        default_prompt = load_judge_prompt()
    except Exception as exc:
        dispatch_judge_error(exc)
        st.stop()
    judge_prompt = st.session_state.get("custom_judge_prompt", default_prompt)
    st.write("")
    if st.button("Prompt & Rubric", use_container_width=True):
        render_rubric_inspector(judge_prompt)

api_keys, judge_model = render_api_key_sidebar()

st.divider()
st.subheader("1. Input Data")

input_mode = st.radio(
    "Sumber Data",
    options=["Input Manual", "Random dari datasets/", "Drag & Drop"],
    horizontal=True,
    label_visibility="collapsed",
)

session_id = ""
user_profile, dialogue_context = "", ""

if input_mode == "Input Manual":
    user_profile, dialogue_context, _ = render_manual_input_form()

elif input_mode == "Random dari datasets/":
    col_rand, col_dl = st.columns(2)
    with col_rand:
        if st.button("Ambil Random Sample", use_container_width=True):
            try:
                st.session_state["rand_sample"] = load_random_local_dataset()
            except Exception as exc:
                dispatch_judge_error(exc)
    with col_dl:
        if st.button("Download Dataset", use_container_width=True):
            try:
                with st.spinner("Mengunduh dataset..."):
                    path = download_hf_dataset()
                st.success(f"Tersimpan di {path}")
            except Exception as exc:
                dispatch_judge_error(exc)

    if "rand_sample" in st.session_state:
        sample = st.session_state["rand_sample"]
        session_id = sample.get("session_id", "")
        user_profile = st.text_area("User Profile", value=sample["user_profile"], height=80)
        dialogue_context = st.text_area("Dialogue Context", value=sample["dialogue_context"], height=120)

else:
    uploaded_data = render_dataset_uploader()
    if uploaded_data is not None:
        user_profile, dialogue_context, _ = uploaded_data

st.divider()
st.subheader("2. Input Response")
assistant_response = render_system_response_input(
    user_profile=user_profile,
    dialogue_context=dialogue_context,
    session_id=session_id,
)

if st.button("Evaluate", type="primary"):
    try:
        with st.spinner("Evaluating..."):
            score = run_judge_evaluation(
                api_keys=api_keys,
                judge_model=judge_model,
                judge_prompt_template=judge_prompt,
                user_profile=user_profile,
                dialogue_context=dialogue_context,
                assistant_response=assistant_response,
            )
        st.session_state["last_score"] = score
    except Exception as exc:
        dispatch_judge_error(exc)

if "last_score" in st.session_state:
    st.divider()
    st.subheader("3. Output Evaluasi")
    render_score_card(st.session_state["last_score"], title="")

    col_cmp, col_dash = st.columns(2)
    with col_cmp:
        if st.button("Side-by-Side Comparison", use_container_width=True):
            st.session_state["show_compare"] = not st.session_state.get("show_compare", False)
    with col_dash:
        if st.button("Summary Dashboard", use_container_width=True):
            st.session_state["show_dashboard"] = not st.session_state.get("show_dashboard", False)

    if st.session_state.get("show_compare"):
        st.divider()
        render_comparison_view(api_keys=api_keys, judge_model=judge_model, judge_prompt=judge_prompt)

    if st.session_state.get("show_dashboard"):
        st.divider()
        render_dashboard_view()
