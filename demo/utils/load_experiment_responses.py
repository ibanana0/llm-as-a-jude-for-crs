"""Load pre-generated CRS model responses from exp/response/ and llm_crs_experiment/response/."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _candidate_response_dirs() -> list[Path]:
    """Return response root directories, preferring live exp/ outputs over bundled backups."""
    return [
        ROOT_DIR / "exp" / "response",
        ROOT_DIR / "llm_crs_experiment" / "response",
    ]


def load_experiment_responses(session_id: str = "") -> dict[str, str]:
    """Return {model_name: response_text} for a session_id across exp/ and llm_crs_experiment/."""
    existing_roots = [d for d in _candidate_response_dirs() if d.exists()]
    if not existing_roots:
        return {}

    target_dirs: list[Path] = []
    if session_id:
        target_dirs = [root / session_id for root in existing_roots if (root / session_id).is_dir()]

    if not target_dirs:
        for root in existing_roots:
            session_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
            if session_dirs:
                fallback_sid = session_dirs[0].name
                target_dirs = [r / fallback_sid for r in existing_roots if (r / fallback_sid).is_dir()]
                break

    responses: dict[str, str] = {}
    # Read bundled backup first so live exp/response outputs override/supplement it.
    for target_dir in reversed(target_dirs):
        for txt_file in sorted(target_dir.glob("*.txt")):
            responses[txt_file.stem] = txt_file.read_text(encoding="utf-8").strip()
    return responses
