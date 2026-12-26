"""Process-local safeguards for the three preparation commands only."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  MPLCONFIGDIR=str(ROOT / "cache" / "matplotlib"),
                  CUDA_MODULE_LOADING="LAZY", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                  LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHON_DOTENV_DISABLED="1",
                  HF_HUB_DISABLE_TELEMETRY="1", NUMBA_CACHE_DIR=str(ROOT / "cache" / "numba"))


def offline_guard(event, args):
    # Windows asyncio creates an internal loopback socket pair.
    if (event == "socket.connect" and isinstance(args[1], tuple)
            and args[1][0] not in ("127.0.0.1", "::1")):
        raise RuntimeError("No network connections allowed during preparation")
    if event == "open" and isinstance(args[0], (str, bytes)):
        p = Path(os.fsdecode(args[0]))
        if (p.name.lower() == ".env" and not (Path(sys.argv[0]).name == "03_check_local_credentials.py" and p.resolve()==ROOT.parent/".env")) or ("evaluation" in map(str.lower, p.parts)
                                        and p.resolve().is_relative_to(ROOT.parent)):
            raise PermissionError("Credentials and evaluation files excluded")


sys.addaudithook(offline_guard)
