"""Hugging Face token detection, login, and CRS response generation."""

import gc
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

CRS_SYSTEM_PROMPT = (
    "You are a music recommendation assistant. Generate an appropriate response "
    "about the track that has already been recommended, considering the recommended item, "
    "user demographics, and user query."
)

# Keep only one active local model in memory/VRAM so switching models on a 15GB T4 GPU does not OOM.
_ACTIVE_LOCAL_CLIENT: dict[str, object] = {"key": None, "client": None}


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
    os.environ["HUGGING_FACE_HUB_TOKEN"] = cleaned
    try:
        from huggingface_hub import login
        login(token=cleaned, add_to_git_credential=False)
    except ImportError as exc:
        raise ImportError("Package `huggingface_hub` belum terinstall.") from exc
    return True


def _ensure_hf_env_auth(hf_token: str = "") -> str:
    """Ensure HF token is exported to env and logged into HF cache when needed."""
    token = resolve_hf_token(hf_token)
    if not token:
        return ""

    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token

    try:
        from huggingface_hub import get_token
        cached = (get_token() or "").strip()
    except Exception:
        cached = ""

    if cached != token:
        login_hf(token)

    return token


def _detect_local_inference_config(model_name: str) -> tuple[str, bool]:
    """Select device and 4-bit quantization matching scripts/infer.sh on CUDA GPUs."""
    import torch

    if torch.cuda.is_available():
        use_4bit = any(tag in model_name.lower() for tag in ("gemma", "e4b", "e2b"))
        return "cuda", use_4bit
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", False
    return "cpu", False


def _get_local_client(model_name: str):
    """Load HF_LLM_Client locally (cached one model at a time to avoid GPU OOM)."""
    from llm_call.hf import HF_LLM_Client

    device, load_in_4bit = _detect_local_inference_config(model_name)
    cache_key = (model_name, device, load_in_4bit)
    if _ACTIVE_LOCAL_CLIENT["key"] == cache_key and _ACTIVE_LOCAL_CLIENT["client"] is not None:
        return _ACTIVE_LOCAL_CLIENT["client"]

    if _ACTIVE_LOCAL_CLIENT["client"] is not None:
        _ACTIVE_LOCAL_CLIENT["client"] = None
        _ACTIVE_LOCAL_CLIENT["key"] = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    client = HF_LLM_Client(
        model_name=model_name,
        device=device,
        load_in_4bit=load_in_4bit,
    )
    _ACTIVE_LOCAL_CLIENT["key"] = cache_key
    _ACTIVE_LOCAL_CLIENT["client"] = client
    return client


def get_local_inference_status() -> str:
    """Return a short human-readable description of local inference availability."""
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError:
        return "API Fallback (torch/transformers belum terinstall)"

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        return f"Local GPU ({gpu_name})"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "Local MPS (Apple GPU)"
    return "Local CPU"


def generate_crs_response(
    model_name: str,
    user_profile: str,
    dialogue_context: str,
    hf_token: str = "",
) -> str:
    """Generate a CRS response locally via HF_LLM_Client (Colab/GPU) or HF Inference API fallback."""
    token = _ensure_hf_env_auth(hf_token)

    system_content = f"{CRS_SYSTEM_PROMPT}\n\n{user_profile}".strip()
    user_content = dialogue_context.strip() or "Please recommend a suitable song."
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    try:
        client = _get_local_client(model_name)
        _, output_text = client.chat_completion(messages, max_new_tokens=1024)
        return output_text
    except ImportError:
        pass

    if not token:
        raise ValueError("HF_TOKEN dibutuhkan untuk akses model Hugging Face.")

    from huggingface_hub import InferenceClient
    inf_client = InferenceClient(token=token)
    out = inf_client.chat_completion(
        model=model_name,
        messages=messages,
        max_tokens=256,
    )
    return out.choices[0].message.content or ""
