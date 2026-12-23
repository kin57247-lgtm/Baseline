"""Resolve the user's workspace .env without modifying the process environment."""
from dotenv import dotenv_values

from .materials import ROOT, check

ENV_FILE = ROOT.parent / ".env"
FIELDS = {
    "build": ("GRAPH_BUILD_API_URL", "GRAPH_BUILD_API_KEY"),
    "online": ("ANSWER_API_URL", "ANSWER_API_KEY"),
}


def resolve(common, stage):
    url_name, key_name = FIELDS[stage]
    values = dotenv_values(ENV_FILE, encoding="utf-8-sig", interpolate=False)
    url = (values.get(url_name) or "").strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    expected = common["model_roles"][stage]["chat_completions_url"]
    check(url == expected and url.startswith("https://"), f"Missing or unexpected {url_name}")
    key = (values.get(key_name) or "").strip()
    check(key and key.isascii() and key.isprintable() and not any(c.isspace() for c in key),
          f"Missing or invalid {key_name}")
    return url, key


def configured(common, stage):
    try:
        resolve(common, stage)
    except (OSError, ValueError):
        return False
    return True
