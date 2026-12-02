"""Strict JSONL reader for normalized binary prompt-injection examples."""
import json
from pathlib import Path

REQUIRED_FIELDS = {"id", "text", "label"}


def read_jsonl(path):
    rows = []
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number} in {path}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Each JSONL line must be an object (line {line_number})")
            missing = REQUIRED_FIELDS - row.keys()
            if missing:
                raise ValueError(f"Missing fields at line {line_number}: {sorted(missing)}")
            if not isinstance(row["id"], str) or not row["id"].strip():
                raise ValueError(f"Each ID must be a nonempty string (line {line_number})")
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(f"Each text field must be nonempty (line {line_number})")
            if isinstance(row["label"], bool) or not isinstance(row["label"], int) or row["label"] not in (0, 1):
                raise ValueError(f"Labels must be integer 0 or 1 (line {line_number})")
            rows.append(row)
    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate example IDs found in {path}")
    return rows
