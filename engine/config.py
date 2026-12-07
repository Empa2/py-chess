"""Process-wide options for explicitly tuned Numba kernels.

Set CHESS_NRT before importing engine. Numba's private _nrt option is
experimental; use CHESS_NRT=1 for its normal runtime management.
"""
import os
import sys
from pathlib import Path

_raw = os.environ.get("CHESS_NRT", "0").strip().lower()
if _raw not in ("0", "1", "on", "off", "true", "false"):
    raise ValueError("CHESS_NRT must be 0/1 or off/on")
USE_NRT = _raw in ("1", "on", "true")
NRT_MODE = "on" if USE_NRT else "off"

# Keep the two compiled configurations separate, even when a caller supplies
# NUMBA_CACHE_DIR. Avoid nesting when a subprocess inherits the selected path.
_base = Path(os.environ.get("NUMBA_CACHE_DIR") or
             Path(__file__).resolve().parents[1] / ".numba_cache").resolve()
if _base.name in ("nrt-on", "nrt-off") and _base.parent.name == "v18-integrated":
    _base = _base.parent.parent
CACHE_DIR = _base / "v18-integrated" / ("nrt-" + NRT_MODE)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"] = str(CACHE_DIR)
# Some clients import Numba before engine. Set the live config as well,
# before importing any of our own decorated functions.
if "numba" in sys.modules:
    sys.modules["numba"].config.CACHE_DIR = str(CACHE_DIR)
