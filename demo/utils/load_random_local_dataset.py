"""Load a random record from datasets/ or llm_crs_experiment/."""

import csv
import json
import random
from pathlib import Path


def load_random_local_dataset(datasets_dir: Path | None = None) -> dict[str, str]:
    """Pick a random JSON/JSONL/CSV record and return normalized session fields."""
    root_dir = Path(__file__).resolve().parents[2]
    if datasets_dir is None:
        datasets_dir = root_dir / "datasets"

    if not datasets_dir.exists():
        raise FileNotFoundError(
            "Folder `datasets/` belum ditemukan. Klik tombol 'Download Dataset' terlebih dahulu."
        )

    files = [
        p for p in datasets_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".csv"}
    ]
    if not files:
        raise FileNotFoundError(
            "Folder `datasets/` kosong. Klik tombol 'Download Dataset' atau unggah file."
        )

    chosen = random.choice(files)
    raw = chosen.read_text(encoding="utf-8")

    if chosen.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    elif chosen.suffix.lower() == ".json":
        data = json.loads(raw)
        records = data if isinstance(data, list) else [data]
    else:
        records = list(csv.DictReader(raw.splitlines()))

    if not records:
        raise ValueError(f"File dataset `{chosen.name}` kosong.")

    record = random.choice(records)
    session_id = str(record.get("session_id", record.get("id", ""))).strip()
    user_profile = str(
        record.get("user_profile")
        or record.get("user_metadata")
        or (f"User ID: {record['user_id']}" if "user_id" in record else "No user profile provided.")
    )

    convs = record.get("conversations")
    if isinstance(convs, list) and convs:
        turns = []
        for turn in convs:
            if isinstance(turn, dict):
                role = turn.get("role", "user")
                content = turn.get("content", turn.get("text", ""))
                turns.append((role, str(content)))
            else:
                turns.append(("turn", str(turn)))

        if turns and turns[-1][0] in ("assistant", "system", "model"):
            turns = turns[:-1]

        dialogue_context = "\n".join(f"{r}: {c}" for r, c in turns)
    else:
        dialogue_context = str(
            record.get("dialogue_context")
            or convs
            or json.dumps(record, ensure_ascii=False)
        )

    return {
        "session_id": session_id,
        "user_profile": user_profile,
        "dialogue_context": dialogue_context,
    }
