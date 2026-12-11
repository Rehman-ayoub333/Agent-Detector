"""Repository paths, resolved from this file's location (no CWD assumptions)."""

from pathlib import Path

# src/agentdoctor/paths.py -> src/agentdoctor -> src -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIGS_DIR = REPO_ROOT / "configs"
PROMPTS_DIR = REPO_ROOT / "prompts"
DOCS_DIR = REPO_ROOT / "docs"
LOGS_DIR = REPO_ROOT / "logs"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"
RESULTS_DIR = REPO_ROOT / "results"

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"

DB_PATH = DATA_DIR / "agentdoctor.db"
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"
LOG_PATH = LOGS_DIR / "agentdoctor.jsonl"


def ensure_dirs() -> None:
    """Create the output directories that commands write into."""
    for d in (RAW_DIR, SPLITS_DIR, LOGS_DIR, REPORTS_DIR, RESULTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
