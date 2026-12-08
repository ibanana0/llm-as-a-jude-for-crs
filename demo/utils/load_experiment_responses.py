"""Load pre-generated CRS model responses from llm_crs_experiment/response/."""

from pathlib import Path


def load_experiment_responses(session_id: str = "") -> dict[str, str]:
    """Return {model_name: response_text} for a session_id in llm_crs_experiment/response/."""
    base_dir = Path(__file__).resolve().parents[2] / "llm_crs_experiment" / "response"
    if not base_dir.exists():
        return {}

    target_dir = base_dir / session_id if session_id else None
    if target_dir is None or not target_dir.exists():
        session_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir()])
        if not session_dirs:
            return {}
        target_dir = session_dirs[0]

    responses: dict[str, str] = {}
    for txt_file in sorted(target_dir.glob("*.txt")):
        responses[txt_file.stem] = txt_file.read_text(encoding="utf-8").strip()
    return responses
