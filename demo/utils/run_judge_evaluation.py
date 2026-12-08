"""Run LLM-as-a-Judge evaluation using the repository's eval_llm_as_a_judge module."""

import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm_call.gemini import Gemini_LLM_Client  # noqa: E402

REQUIRED_SCORE_FIELDS = (
    "personalization_score",
    "personalization_reason",
    "explanation_score",
    "explanation_reason",
)


def run_judge_evaluation(
    api_keys: list[str],
    judge_model: str,
    judge_prompt_template: str,
    user_profile: str,
    dialogue_context: str,
    assistant_response: str,
    max_retries: int = 2,
) -> dict:
    """Execute Gemini LLM-as-a-Judge with plug-and-play API keys."""
    valid_keys = [k.strip() for k in api_keys if k.strip()]
    if not valid_keys:
        raise ValueError("API Key kosong. Masukkan minimal 1 Gemini API Key di sidebar.")

    if not assistant_response.strip():
        raise ValueError("System Response tidak boleh kosong.")

    client = Gemini_LLM_Client(
        model_name=judge_model,
        api_keys=",".join(valid_keys),
        min_interval_per_key=1.0,
    )
    prompt = (
        judge_prompt_template
        .replace("{user_profile}", user_profile)
        .replace("{dialogue_context}", dialogue_context)
        .replace("{assistant_response}", assistant_response)
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            score = json.loads(client.chat_completion(prompt))
            missing = [key for key in REQUIRED_SCORE_FIELDS if key not in score]
            if missing:
                raise ValueError(f"Missing score fields: {', '.join(missing)}")
            return score
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Judge failed after {max_retries} attempts: {last_error}") from last_error
