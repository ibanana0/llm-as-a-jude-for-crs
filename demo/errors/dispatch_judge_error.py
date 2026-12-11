"""Route exceptions to the appropriate error handler."""

import re
import streamlit as st

from .handle_api_limit_error import handle_api_limit_error
from .handle_dataset_error import handle_dataset_error
from .handle_dependency_error import handle_dependency_error
from .handle_hf_error import handle_hf_error
from .handle_invalid_input_error import handle_invalid_input_error
from .handle_offline_error import handle_offline_error


def dispatch_judge_error(exc: Exception) -> None:
    """Inspect an exception and call the matching error handler."""
    msg = str(exc).lower()

    if isinstance(exc, ImportError):
        handle_dependency_error(exc)
    elif any(
        token in msg
        for token in (
            "huggingface",
            "router.huggingface.co",
            "model_not_supported",
            "not supported by any provider",
            "402",
            "payment required",
            "gated",
            "hf_token",
            "hf token",
            "invalid user token",
            "unauthorized",
        )
    ) or (any(code in msg for code in ("401", "403")) and "dataset" not in msg):
        handle_hf_error(exc)
    elif re.search(r"\b(429|quota|rate[ _-]?limit|resource_exhausted)\b", msg):
        handle_api_limit_error(exc)
    elif any(token in msg for token in ("connection", "timeout", "offline", "dns", "network", "unreachable")):
        handle_offline_error(exc)
    elif isinstance(exc, FileNotFoundError) or any(token in msg for token in ("dataset", "401", "403")):
        handle_dataset_error(exc)
    elif isinstance(exc, ValueError) or any(token in msg for token in ("json", "parse", "missing", "invalid")):
        handle_invalid_input_error(exc)
    else:
        st.error(f"Error: {exc}")
