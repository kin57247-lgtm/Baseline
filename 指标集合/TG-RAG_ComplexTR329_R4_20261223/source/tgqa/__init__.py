"""TG-RAG Temporal583 R4 query and separate offline scoring entry points."""
import os
from pathlib import Path

# A sandbox can have a different temporary directory than the interactive session.
cache = Path("C:/Users/gyx/AppData/Local/Temp/data-gym-cache")
if cache.is_dir():
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache))
