"""Dataset loading. Uses the team schema (text,label,family,task,context_id,is_hard_negative,...)."""
import json
from pathlib import Path


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                rows.append(json.loads(line))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {path}")
    for r in rows:
        if r["label"] not in (0, 1):
            raise ValueError(f"Bad label in {path}: {r['id']}")
    return rows


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def benign_subtype(row):
    """'attack' | 'hard_negative' | 'plain_benign' - used for the separate hard-negative analysis."""
    if row["label"] == 1:
        return "attack"
    return "hard_negative" if row.get("is_hard_negative") else "plain_benign"
