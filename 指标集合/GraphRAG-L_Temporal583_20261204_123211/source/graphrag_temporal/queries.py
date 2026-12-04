"""Load only the frozen 583 public queries; no answers or evidence are read."""

import json
from pathlib import Path

from .common import PROFILE, V3_ROOT, sha256


def read_queries():
    contract = json.loads((V3_ROOT / "provenance/online_inputs.json").read_text())
    path = Path(contract["path"])
    expected = V3_ROOT / "inputs/online/questions_583.jsonl"
    if contract["profile"] != PROFILE or path.resolve() != expected.resolve() or sha256(path) != contract["sha256"]:
        raise ValueError("Frozen V3 query path/profile/hash changed")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 583 or any(set(row) != {"question_id", "query"} for row in rows):
        raise ValueError("Online inputs must contain 583 ID/query-only rows")
    if [row["question_id"] for row in rows] != contract["question_ids"] or len({row["query"] for row in rows}) != 583:
        raise ValueError("Original V3 question IDs/order/text changed")
    return rows
