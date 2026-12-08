"""Handler for invalid user input or malformed uploaded data."""

import streamlit as st


def handle_invalid_input_error(exc: Exception) -> None:
    """Display a clear message when input fields or uploaded files are invalid."""
    st.warning(
        "Input atau format data tidak valid. Periksa kembali field yang diisi "
        "atau pastikan file yang diunggah berformat JSON / JSONL / CSV yang sesuai."
    )
    with st.expander("Detail Error (Invalid Input)"):
        st.code(str(exc))
