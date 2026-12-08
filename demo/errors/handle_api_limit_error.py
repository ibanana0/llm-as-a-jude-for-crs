"""Handler for API rate-limit / quota exhaustion errors."""

import streamlit as st


def handle_api_limit_error(exc: Exception) -> None:
    """Display a clear message when the Gemini API key hits rate/quota limits."""
    st.error(
        "Gemini API Key terkena limit (429 / Quota Exhausted). "
        "Tambahkan atau ganti Gemini API Key pada form konfigurasi di atas, lalu coba lagi."
    )
    with st.expander("Detail Error (API Limit)"):
        st.code(str(exc))
