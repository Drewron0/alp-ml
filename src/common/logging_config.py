from __future__ import annotations

import logging
import os

from src.config import get_log_level

# Environment guards for noisy third-party telemetry

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")


def configure_logging(level_override: str | None = None) -> None:
    """Configure root logging once without attaching duplicate stream handlers."""
    level_name = (level_override or get_log_level()).upper()
    level = getattr(logging, level_name, logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root.setLevel(level)
    logging.getLogger("alembic").setLevel(logging.WARNING)
    logging.getLogger("mlflow").setLevel(logging.WARNING)
