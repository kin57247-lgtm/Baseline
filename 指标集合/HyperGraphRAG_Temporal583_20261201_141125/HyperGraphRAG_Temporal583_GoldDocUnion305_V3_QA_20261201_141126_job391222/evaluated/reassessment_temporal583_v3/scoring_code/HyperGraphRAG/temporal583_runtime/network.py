"""Explicit HTTP transport for an optional local SSH SOCKS tunnel."""
import os
from urllib.parse import urlsplit

import httpx2 as httpx


def proxy_url():
    value = os.environ.get("TH_RAG_PROXY_URL", "").strip()
    if not value:
        return None
    try:
        parsed = urlsplit(value)
        valid = (parsed.scheme == "socks5h" and parsed.hostname == "127.0.0.1"
                 and parsed.port is not None and 1 <= parsed.port <= 65535
                 and not parsed.username and not parsed.password
                 and not parsed.path and not parsed.query and not parsed.fragment)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("TH_RAG_PROXY_URL must be socks5h://127.0.0.1:<port>")
    return value


def make_http_transport():
    # Passing a transport explicitly bypasses Client's environment proxy lookup.
    # socks5h carries the original hostname to SSH; compute DNS is not needed.
    return httpx.HTTPTransport(proxy=proxy_url(), retries=0, trust_env=False)
