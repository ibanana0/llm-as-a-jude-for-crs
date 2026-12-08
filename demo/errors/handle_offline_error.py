"""Handler for offline / network connectivity errors."""

import streamlit as st


def handle_offline_error(exc: Exception) -> None:
    """Display a clear message when the app cannot reach the API."""
    st.error(
        "Koneksi terputus / Offline. Pastikan perangkat terhubung ke internet "
        "dan tidak diblokir oleh firewall/proxy."
    )
    with st.expander("Detail Error (Network / Offline)"):
        st.code(str(exc))
