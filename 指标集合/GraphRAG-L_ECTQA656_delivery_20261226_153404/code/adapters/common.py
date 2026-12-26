import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT.parent / "baseline_handoff_3057212701c8"
INPUT = ROOT / "input"
CHECK = ROOT / "preflight"
REPO = ROOT.parent / "GraphRAG-L"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_upstream():
    """Scope the cross-account Git exception to these two read-only checks."""
    require(REPO.is_dir() and (REPO / ".git").is_dir() and REPO.resolve() == REPO
            and (REPO / ".git").resolve() == REPO / ".git", "Unexpected GraphRAG checkout")
    cmd = ["git", "--no-optional-locks", "-c", "safe.directory=",
           "-c", f"safe.directory={REPO.as_posix()}", "-c", "core.fsmonitor=false",
           "-C", str(REPO)]
    commit = subprocess.check_output([*cmd, "rev-parse", "HEAD"], encoding="utf-8").strip()
    require(commit == BASE["methods"]["GraphRAG-L"]["commit"], "GraphRAG commit mismatch")
    changes = subprocess.check_output([*cmd, "status", "--porcelain", "--untracked-files=no"])
    require(not changes.strip(), "GraphRAG tracked files changed")
    return commit


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


require(sha(PACK / "manifest.json") == "3057212701c83e5f68fb9d37d9942fe5decc2a2816eda56b1491d16a1314b78e", "handoff revision")
MANIFEST = read(PACK / "manifest.json")
require(sha(PACK / "config.json") == MANIFEST["config.json"],
        "baseline configuration checksum mismatch")
BASE = read(PACK / "config.json")
EMBED = BASE["common"]["model_roles"]["embedding"]


def validate_source(path):
    expected = MANIFEST["data/ect384/" + path.name]
    require(sha(path) == expected, f"checksum mismatch: {path}")
    return expected
