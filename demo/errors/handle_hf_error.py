"""Handler for Hugging Face API, auth, gated model, and credit errors."""

import streamlit as st


def handle_hf_error(exc: Exception) -> None:
    """Display clear error message for Hugging Face inference/auth issues."""
    msg = str(exc).lower()
    if "402" in msg or "payment required" in msg or "credit" in msg:
        st.error(
            "Kredit / kuota Hugging Face Inference API habis (402 Payment Required). "
            "Gunakan mode **Hasil Eksperimen** (sudah tersedia untuk semua 4 model) atau jalankan di Colab GPU."
        )
    elif "model_not_supported" in msg or "not supported by any provider" in msg:
        st.error(
            "Model ini tidak tersedia di provider Hugging Face Inference API gratis. "
            "Gunakan mode **Hasil Eksperimen** atau jalankan inferensi lokal di Colab GPU."
        )
    elif any(k in msg for k in ("401", "403", "gated", "unauthorized")):
        st.error(
            "Akses model Hugging Face ditolak (401/403). Pastikan token valid dan akses gated model sudah disetujui."
        )
    else:
        st.error(f"Hugging Face Error: {exc}")

    with st.expander("Detail Error (Hugging Face)"):
        st.code(str(exc))
