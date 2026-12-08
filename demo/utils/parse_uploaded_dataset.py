"""Parse drag-and-drop Hugging Face dataset files (JSON, JSONL, CSV)."""

import csv
import io
import json
from typing import Any


def parse_uploaded_dataset(uploaded_file: Any) -> list[dict]:
    """Read an uploaded JSON, JSONL, or CSV file into a list of session records."""
    if uploaded_file is None:
        return []

    filename = uploaded_file.name.lower()
    raw_text = uploaded_file.getvalue().decode("utf-8")

    if filename.endswith(".jsonl"):
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    elif filename.endswith(".json"):
        data = json.loads(raw_text)
        records = data if isinstance(data, list) else [data]
    elif filename.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(raw_text))
        records = list(reader)
    else:
        raise ValueError(f"Format file tidak didukung: {uploaded_file.name}. Gunakan .json, .jsonl, atau .csv.")

    if not records:
        raise ValueError("File yang diunggah kosong.")
    return records
