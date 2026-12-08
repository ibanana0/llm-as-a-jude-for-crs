"""Load the domain-specific LLM-as-a-Judge prompt template."""

from pathlib import Path


def load_judge_prompt(prompt_path: Path | None = None) -> str:
    """Read judge_prompt.txt from the repository root."""
    if prompt_path is None:
        prompt_path = Path(__file__).resolve().parents[2] / "prompt" / "judge_prompt.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template tidak ditemukan di: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")
