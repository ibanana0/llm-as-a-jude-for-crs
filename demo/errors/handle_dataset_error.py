"""Handler for missing local dataset or Hugging Face authentication errors."""

import streamlit as st


def handle_dataset_error(exc: Exception) -> None:
    """Display error when local dataset is missing or Hugging Face login is required."""
    msg = str(exc).lower()
    if any(token in msg for token in ("401", "403", "token", "login", "auth", "gated")):
        st.error("Akses Hugging Face membutuhkan login.")
        st.code("huggingface-cli login", language="bash")
    else:
        st.error(f"Dataset error: {exc}")
