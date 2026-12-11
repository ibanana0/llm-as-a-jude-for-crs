"""Run scripts/infer.sh batch inference from the Streamlit demo."""

from collections.abc import Callable
import os
from pathlib import Path
import subprocess
import sys

from utils.generate_crs_response import _ensure_hf_env_auth

ROOT_DIR = Path(__file__).resolve().parents[2]
INFER_SCRIPT = ROOT_DIR / "scripts" / "infer.sh"


def run_infer_script(
    hf_token: str = "",
    on_output: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    """Execute scripts/infer.sh with HF auth env and return (exit_code, logs)."""
    if not INFER_SCRIPT.exists():
        raise FileNotFoundError(f"Script tidak ditemukan: {INFER_SCRIPT}")

    try:
        import torch
        import transformers  # noqa: F401
        import datasets  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Dependensi batch inference (`torch`, `transformers`, `datasets`) belum lengkap. "
            "Jalankan `pip install -r requirements.txt` di environment GPU/Colab."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU tidak terdeteksi. `scripts/infer.sh` membutuhkan CUDA GPU (misalnya Google Colab T4) "
            "karena menjalankan `--device cuda` dan `--load_in_4bit`."
        )

    token = _ensure_hf_env_auth(hf_token)
    if not token:
        raise ValueError("HF Token dibutuhkan sebelum menjalankan `scripts/infer.sh`.")

    env = os.environ.copy()
    env["HF_TOKEN"] = token
    env["HUGGING_FACE_HUB_TOKEN"] = token
    env["PYTHONUNBUFFERED"] = "1"
    python_bin_dir = str(Path(sys.executable).parent)
    env["PATH"] = f"{python_bin_dir}{os.pathsep}{env.get('PATH', '')}"

    process = subprocess.Popen(
        ["bash", str(INFER_SCRIPT)],
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    lines: list[str] = []
    if process.stdout is not None:
        for line in process.stdout:
            lines.append(line.rstrip("\n"))
            if on_output is not None:
                on_output("\n".join(lines[-40:]))

    exit_code = process.wait()
    full_log = "\n".join(lines)
    if exit_code != 0:
        tail = "\n".join(lines[-20:])
        raise RuntimeError(f"`scripts/infer.sh` gagal (exit code {exit_code}):\n{tail}")

    return exit_code, full_log
