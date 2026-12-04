"""Small helpers for pinned, hash-verified public downloads and local manifests."""

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def get_json(url):
    result = subprocess.run(
        ["curl", "-fLsS", "--connect-timeout", "15", "--max-time", "90", url],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def download_verified(url, destination, expected_hash, *, fallback_urls=()):
    """Resume public GETs, then publish only files matching the reference hash."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        actual = sha256(destination)
        if actual != expected_hash:
            raise ValueError(f"Existing file hash mismatch: {destination}: {actual}")
        print(f"Verified existing {destination.name}", flush=True)
        return {"action": "verified_existing", "download_url": None}
    partial = destination.with_name(destination.name + ".part")
    acquisition = {"action": "verified_existing_partial", "download_url": None}
    if not partial.exists() or sha256(partial) != expected_hash:
        candidates = [url, *fallback_urls]
        for i, candidate in enumerate(candidates):
            print(f"Downloading {destination.name} from {candidate}", flush=True)
            try:
                subprocess.run([
                    "curl", "-fLsS", "--connect-timeout", "15", "--max-time", "1800",
                    "--retry", "2", "--retry-all-errors", "--retry-delay", "2", "--speed-limit", "1024",
                    "--speed-time", "90", "-C", "-", "-o", str(partial), candidate,
                ], check=True)
                acquisition = {"action": "downloaded_or_resumed", "download_url": candidate}
                break
            except subprocess.CalledProcessError:
                if i == len(candidates) - 1:
                    raise
                print("Transfer failed; trying another URL for the same pinned, hash-verified file.", flush=True)
    actual = sha256(partial)
    if actual != expected_hash:
        raise ValueError(f"Downloaded file hash mismatch: {partial}: {actual}")
    partial.replace(destination)
    print(f"SHA256 OK: {destination.name} ({destination.stat().st_size:,} bytes)", flush=True)
    return acquisition
