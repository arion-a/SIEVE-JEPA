"""Puts the code folders on sys.path and defines where checkpoints and results live. Entry scripts import it first."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CKPT, RESULTS = ROOT / "checkpoints", ROOT / "results"
for p in (ROOT / "src", ROOT / "third_party", ROOT / "third_party" / "synthetic"):
    if str(p) not in sys.path:
        sys.path.append(str(p))
sys.dont_write_bytecode = True
