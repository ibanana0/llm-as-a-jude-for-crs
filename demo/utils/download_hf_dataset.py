"""Download TalkPlay sample dataset from Hugging Face into datasets/."""

import json
from pathlib import Path


def download_hf_dataset(datasets_dir: Path | None = None, limit: int = 20) -> Path:
    """Download TalkPlayData-Challenge-Blind-A sample to datasets/talkplay_sample.json."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Package `datasets` belum terinstall. Jalankan `pip install datasets`."
        ) from exc

    if datasets_dir is None:
        datasets_dir = Path(__file__).resolve().parents[2] / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("talkpl-ai/TalkPlayData-Challenge-Blind-A", split="test")
    records = [dict(row) for row in ds.select(range(min(limit, len(ds))))]

    out_path = datasets_dir / "talkplay_sample.json"
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
