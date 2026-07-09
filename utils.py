from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from config import CONFIG, AppConfig


def ensure_directories(config: AppConfig = CONFIG) -> None:
    """Create all runtime directories if they do not exist."""

    for path in (config.capture_dir, config.temp_dir, config.logs_dir, config.debug_dir):
        path.mkdir(parents=True, exist_ok=True)


def setup_logging(config: AppConfig = CONFIG) -> logging.Logger:
    """Configure console and file logging."""

    ensure_directories(config)

    logger = logging.getLogger("ocr_voice_glasses")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_file = config.logs_dir / "app.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def timestamp_name(suffix: str = ".jpg") -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S") + suffix


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    return " ".join(text.strip().split())


def is_valid_ocr_text(text: str | None, min_length: int) -> bool:
    return len(normalize_text(text)) >= min_length


def safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
