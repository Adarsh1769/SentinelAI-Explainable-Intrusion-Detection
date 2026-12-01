"""Central configuration for SentinelAI."""

from pathlib import Path
import os

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.getenv("SENTINELAI_MODELS_DIR", PROJECT_ROOT / "models"))
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def resolve_database_path(database_path: str | Path | None = None) -> Path:
    """Resolve the database path from an override or project-root default."""
    configured = database_path
    if configured is None:
        configured = os.getenv("SENTINELAI_DB_PATH", "").strip()
    if configured is None or not str(configured).strip():
        configured = DATA_DIR / "sentinelai.db"

    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


DATABASE_PATH = resolve_database_path()
RANDOM_SEED = int(os.getenv("SENTINELAI_RANDOM_SEED", "42"))
TEST_SIZE = 0.20

CICIDS2017_LABEL_COLUMN = "Label"
DEFAULT_LABEL_COLUMN = CICIDS2017_LABEL_COLUMN
