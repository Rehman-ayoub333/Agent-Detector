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

#: Where the exploratory scripts keep work they do not want to repeat — cross-validation repeats,
#: downloaded dataset metadata, label-budget draws. **Git-ignored and regenerable by definition:**
#: every file in here can be rebuilt by re-running the script that wrote it, which is why it is a
#: cache and not a result.
#:
#: Five scripts used to hard-code a path under a Windows user's `AppData\\Local\\Temp` **including
#: the session id of the chat that happened to write them**, so the cache was unreadable on any
#: other machine and on any later session: the first re-run on a clean checkout would silently
#: recompute hours of folds, or - worse for `check_traceelephant.py` - re-download a 600 MB file.
CACHE_DIR = DATA_DIR / "cache"

DB_PATH = DATA_DIR / "agentdoctor.db"
MANIFEST_PATH = RAW_DIR / "MANIFEST.json"
LOG_PATH = LOGS_DIR / "agentdoctor.jsonl"


def ensure_dirs() -> None:
    """Create the output directories that commands write into."""
    for d in (RAW_DIR, SPLITS_DIR, LOGS_DIR, REPORTS_DIR, RESULTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
