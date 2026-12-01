"""Read the explicitly selected API env file without exporting or logging secrets."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

DEFAULT_API_ENV_FILE = Path(__file__).resolve().parents[2] / "api.env"
API_FIELDS = (
    "TH_RAG_BUILD_URL", "TH_RAG_BUILD_API_KEY",
    "TH_RAG_ONLINE_URL", "TH_RAG_ONLINE_API_KEY",
    "TH_RAG_BUILD_CONTEXT_TOKENS", "TH_RAG_ONLINE_CONTEXT_TOKENS",
    "TH_RAG_BUILD_MAX_OUTPUT_TOKENS", "TH_RAG_ONLINE_MAX_OUTPUT_TOKENS",
    "TH_RAG_BUILD_CAPACITY_SOURCE", "TH_RAG_ONLINE_CAPACITY_SOURCE",
)


def api_env_path(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("TH_RAG_API_ENV_FILE") or DEFAULT_API_ENV_FILE).expanduser().resolve()


def read_api_environment(path: str | Path | None = None, *, file_only=False) -> dict[str, str]:
    """Explicit process environment wins; reread the file for each new config.

    No shell is executed and interpolation is disabled, so '$' in keys stays
    literal. Credentials never enter os.environ through this reader.
    """
    selected = api_env_path(path)
    explicit = path is not None or bool(os.environ.get("TH_RAG_API_ENV_FILE"))
    if explicit and not selected.is_file():
        raise FileNotFoundError(f"API environment file does not exist: {selected}")
    if selected.exists() and not selected.is_file():
        raise ValueError("API environment path must point to a file")
    file_values = dotenv_values(selected, interpolate=False) if selected.is_file() else {}
    settings = {name: ((file_values.get(name) or "") if file_only else
                      os.environ.get(name, file_values.get(name) or "")).strip() for name in API_FIELDS}
    for name in ("TH_RAG_BUILD_URL", "TH_RAG_ONLINE_URL"):
        if settings[name]:
            url = urlsplit(settings[name])
            if (url.scheme != "https" or not url.hostname or url.username or url.password
                    or url.query or url.fragment or not url.path.endswith("/chat/completions")):
                raise ValueError(f"{name} must be a full HTTPS /chat/completions URL without credentials or query parameters")
    for name in API_FIELDS:
        if name.endswith("_TOKENS") and settings[name]:
            if not settings[name].isascii() or not settings[name].isdigit():
                raise ValueError(f"{name} must be a nonnegative integer")
    return settings


def configuration_status(path: str | Path | None = None) -> dict:
    """Diagnostic output contains field names and booleans only."""
    selected = api_env_path(path)
    settings = read_api_environment(path)
    required = API_FIELDS[:4]
    ready = all(settings[name] for name in required)
    capacity_ready = all(settings[name] and settings[name] != "0" for name in API_FIELDS[4:])
    return {"file": str(selected), "file_exists": selected.is_file(),
            "fields": {name: bool(value) and value != "0" for name, value in settings.items()},
            "url_and_key_ready": ready, "capacity_configured": capacity_ready,
            "network_requests": 0}
