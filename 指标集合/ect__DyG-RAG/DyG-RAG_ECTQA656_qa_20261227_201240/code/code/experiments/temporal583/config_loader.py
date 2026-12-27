"""Shared, read-only loader for the frozen Temporal583 experiment config."""

import json
import os
from pathlib import Path

from dotenv import dotenv_values


CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config() -> dict:
    path = Path(os.environ.get("DYGRAG_CONFIG_PATH", CONFIG_PATH)).resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def load_credential_values(config: dict | None = None) -> dict[str, str]:
    """Read only the configured .env file. Callers must never log these values."""
    config = config or load_config()
    path = Path(config["execution_controls"]["credential_env_file"])
    if not path.is_file():
        return {}
    allowed = {
        config["models"][role]["api_key_env"]
        for role in ("build_llm", "online_llm")
    }
    return {
        key: value.strip()
        for key, value in dotenv_values(path).items()
        if key in allowed and isinstance(value, str) and value.strip()
    }
