"""Drag-and-drop Hugging Face dataset uploader without any database."""

import json
import streamlit as st

from utils.parse_uploaded_dataset import parse_uploaded_dataset
from errors.dispatch_judge_error import dispatch_judge_error


def render_dataset_uploader() -> tuple[str, str, str] | None:
    """Allow user to drag-and-drop JSON/JSONL/CSV from Hugging Face and pick a session."""
    uploaded = st.file_uploader(
        "Drag & drop data dari Hugging Face (.json, .jsonl, .csv)",
        type=["json", "jsonl", "csv"],
        key="hf_dataset_uploader",
    )
    if uploaded is None:
        return None

    try:
        records = parse_uploaded_dataset(uploaded)
    except Exception as exc:
        dispatch_judge_error(exc)
        return None

    st.success(f"Berhasil memuat {len(records)} baris data dari `{uploaded.name}`.")
    idx = st.number_input("Pilih indeks sesi", min_value=0, max_value=len(records) - 1, value=0, step=1)
    record = records[int(idx)]

    with st.expander("Preview Raw Record"):
        st.json(record)

    user_profile = str(record.get("user_profile", record.get("user_metadata", "No user profile")))
    dialogue_context = str(
        record.get("dialogue_context", record.get("conversations", json.dumps(record, ensure_ascii=False)))
    )
    return user_profile, dialogue_context, ""
