"""Paths and immutable-input checks, without credentials or evaluation imports."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT = ROOT / "experiments/graphrag"
V3_ROOT = EXPERIMENT / "v3"
PROFILE = "Temporal583-GoldDocUnion305-v3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def read_frozen_build_inputs():
    """Read only frozen V3 windows, public metadata and their public scope contract."""
    manifest = json.loads((V3_ROOT / "provenance/build_inputs.json").read_text())
    allowed = [V3_ROOT / "inputs/build/windows_381.jsonl",
               V3_ROOT / "inputs/build/public_metadata_305.jsonl",
               V3_ROOT / "inputs/build/build_scope.json"]
    if (manifest["corpus_profile"], manifest["document_count"], manifest["window_count"]) != (PROFILE, 305, 381):
        raise ValueError("Expected the V3 305-document / 381-window profile")
    rows = []
    if len(manifest["inputs"]) != len(allowed):
        raise ValueError("Unexpected build input count")
    for entry, expected_path in zip(manifest["inputs"], allowed, strict=True):
        path = Path(entry["path"])
        if path.resolve() != expected_path.resolve() or sha256(path) != entry["sha256"]:
            raise ValueError("Frozen public build input path/hash changed")
        with path.open(encoding="utf-8") as stream:
            rows.append(json.load(stream) if path.suffix == ".json" else
                        [json.loads(line) for line in stream if line.strip()])
    if len(rows[0]) != 381 or len(rows[1]) != 305:
        raise ValueError("Expected exactly 381 windows and 305 public metadata rows")
    return rows
