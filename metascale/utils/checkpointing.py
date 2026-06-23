"""JSONL checkpointing with fsync for crash-resistant evaluation runs."""

import json
import os
from pathlib import Path
from typing import Any


class CheckpointWriter:
    """Append-only JSONL writer with per-record fsync."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = open(self.path, "a")

    def write(self, record: dict[str, Any]):
        line = json.dumps(record, ensure_ascii=False)
        self._fd.write(line + "\n")
        self._fd.flush()
        os.fsync(self._fd.fileno())

    def close(self):
        self._fd.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def load_checkpoint(path: str | Path) -> list[dict]:
    """Load all records from a JSONL checkpoint file."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_completed_ids(path: str | Path, id_field: str = "id") -> set[str]:
    """Get set of completed record IDs from checkpoint file."""
    records = load_checkpoint(path)
    return {r[id_field] for r in records if id_field in r}
