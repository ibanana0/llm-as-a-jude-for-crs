"""Hugging Face token detection, login, and CRS response generation."""

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

CRS_MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
]


def resolve_hf_token(manual_token: str = "") -> str:
    """Resolve HF token from manual input, env/.env, Colab userdata, or local HF cache."""
    token = manual_token.strip() or os.getenv("HF_TOKEN", "").strip()
    if not token:
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT_DIR / ".env")
            token = os.getenv("HF_TOKEN", "").strip()
        except ImportError:
            pass

    if not token:
        try:
            from google.colab import userdata  # type: ignore
            token = (userdata.get("HF_TOKEN") or "").strip()
        except Exception:
            pass

    if not token:
        try:
            from huggingface_hub import get_token
            token = (get_token() or "").strip()
        except Exception:
            pass

    return token


def login_hf(token: str) -> bool:
    """Authenticate with Hugging Face using a token and store it in env/cache."""
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("HF Token kosong. Ambil token dari Hugging Face lalu tempel di field HF Token.")

    os.environ["HF_TOKEN"] = cleaned
    try:
        from huggingface_hub import login
        login(token=cleaned, add_to_git_credential=False)
    except ImportError as exc:
        raise ImportError("Package `huggingface_hub` belum terinstall.") from exc
    return True


def generate_crs_response(
    model_name: str,
    user_profile: str,
    dialogue_context: str,
    hf_token: str = "",
) -> str:
    """Generate a conversational music recommendation response via Hugging Face."""
    token = resolve_hf_token(hf_token)
    if token:
        login_hf(token)

    prompt = (
        f"User Profile:\n{user_profile}\n\n"
        f"Dialogue Context:\n{dialogue_context}\n\n"
        "Generate a personalized music recommendation response with a clear explanation:"
    )

    try:
        from llm_call.hf import HF_LLM_Client
        client = HF_LLM_Client(model_name=model_name)
        return client.chat_completion(prompt)
    except ImportError:
        pass

    if not token:
        raise ValueError("HF_TOKEN dibutuhkan untuk Hugging Face Inference API.")

    from huggingface_hub import InferenceClient
    inf_client = InferenceClient(token=token)
    out = inf_client.chat_completion(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
    )
    return out.choices[0].message.content or ""
