"""Central configuration for The Misconception Tax research pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

for directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

AUDIT_CSV = DATA_RAW_DIR / "audit_master.csv"
RESPONSES_CSV = DATA_RAW_DIR / "responses_master.csv"
TWOTIER_CSV = DATA_RAW_DIR / "twotier_master.csv"

CONDITIONS = ["Human", "LLM_ZeroShot", "LLM_MisconceptionAware"]
MAX_BLANK_RATIO = 0.50
MAX_FLATLINE_RATIO = 0.80
NFD_THRESHOLD = 0.05
ALPHA_LEVEL = 0.05
