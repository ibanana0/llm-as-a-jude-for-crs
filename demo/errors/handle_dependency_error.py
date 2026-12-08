"""Handler for missing local dependencies (e.g. torch, transformers)."""

import streamlit as st


def handle_dependency_error(exc: Exception) -> None:
    """Display a clear message when optional local inference libraries are missing."""
    st.error(
        "Dependensi lokal belum lengkap (misalnya `torch` / `transformers`). "
        "Gunakan mode **Hasil Eksperimen** atau jalankan di Google Colab GPU."
    )
    with st.expander("Detail Error (Dependency)"):
        st.code(str(exc))
