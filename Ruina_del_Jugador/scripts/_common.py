import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # allow running scripts without installing the package
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
SEED = 2026
