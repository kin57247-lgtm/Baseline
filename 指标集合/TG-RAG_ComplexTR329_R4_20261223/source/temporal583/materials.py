"""Material preparation. Only the isolated vendor verifier opens evaluation data."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "temporal583"
MANIFEST = "8ac6e04c60a2d43b9626d5ba7bb8e6dc8ad1243e47dacbe90c31a4d45fa056bd"
INPUTS = ("documents.jsonl", "windows.jsonl", "queries.jsonl")


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")


def sources():
    files = [ROOT / n for n in ("build_graph.py", "query_graph.py", "requirements.txt")]
    for directory in ("tgrag", "temporal583"):
        files.extend(p for p in (ROOT / directory).rglob("*") if p.suffix in (".py", ".yaml"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def prepare():
    package = ROOT.parent / "Temporal583_ComplexTR329_基线补实验交接_20261207"
    manifest = package / "manifest.json"
    check(sha(manifest) == MANIFEST, "Unexpected handoff manifest")
    records = read(manifest)["files"]
    check(sha(package / "verify_handoff.py") == records["verify_handoff.py"]["sha256"],
          "Verifier changed")
    result = subprocess.check_output([sys.executable, "-I", "-B", "-X", "utf8", "verify_handoff.py"],
                                     cwd=package)
    verified = json.loads(result)
    check(verified["verified"], "Vendor verification failed")
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}"]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    cfg = read(package / "baseline_config.json")
    check(commit == cfg["methods"]["TG-RAG"]["commit"], "Unexpected TG-RAG revision")
    subprocess.run([*git, "diff", "--exit-code", commit, "--", "tgrag/configs"], cwd=ROOT, check=True)
    inputs = RUN / "input"
    inputs.mkdir(parents=True, exist_ok=True)
    for name in (*INPUTS, "baseline_config.json"):
        rel = "data/temporal305/" + name if name in INPUTS else name
        dest = inputs / name if name in INPUTS else RUN / name
        data = (package / rel).read_bytes()
        check(digest(data) == records[rel]["sha256"], rel)
        if not dest.exists():
            dest.write_bytes(data)
        check(sha(dest) == digest(data), f"Staged input changed: {name}")
    check({p.name for p in inputs.iterdir()} == set(INPUTS), "Unexpected file in input")
    lock = dict(official_commit=commit, manifest_sha256=MANIFEST, verifier=verified,
                hashes={n: records[n]["sha256"] for n in (
                    "baseline_config.json", "evaluation/temporal583_labels.jsonl",
                    *("data/temporal305/" + name for name in INPUTS))},
                source_sha256=sources(), expected=read(manifest)["stats"]["Temporal583"])
    key = digest(json.dumps(lock, sort_keys=True).encode())
    folder = RUN / key[:16]
    folder.mkdir(exist_ok=True)
    target = folder / "freeze.json"
    if target.exists():
        check(read(target) == lock, "Freeze mismatch")
    else:
        save(target, lock)
    print(f"Verified handoff. Freeze: {folder}", flush=True)
    return folder


def validate(folder):
    lock = read(folder / "freeze.json")
    check(digest(json.dumps(lock, sort_keys=True).encode())[:16] == folder.name, "Changed freeze")
    check(lock["source_sha256"] == sources(), "Sources changed since preparation")
    check(sha(RUN / "baseline_config.json") == lock["hashes"]["baseline_config.json"], "Config drift")
    for name in INPUTS:
        check(sha(RUN / "input" / name) == lock["hashes"]["data/temporal305/" + name], name)
    return read(RUN / "baseline_config.json"), lock["expected"]


if __name__ == "__main__":
    path = prepare()
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "temporal583.preflight", path.name],
                   cwd=ROOT, check=True)
