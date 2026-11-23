"""
Logging infrastructure for Phishing Website Detection Framework.

Configures a thread-safe rotating file logger writing to results/logs/
combined with formatted standard console output.
"""

import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from src.config import LOGS_DIR


def get_logger(
    name: str = "PhishDetection",
    log_file_name: str = "app.log",
    level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,  # 5 MB
    backup_count: int = 5,
) -> logging.Logger:
    """
    Initializes and returns a configured logger instance with both console
    and rotating file handlers.

    Args:
        name: Hierarchy namespace for the logger.
        log_file_name: Name of the log file inside results/logs/.
        level: Logging verbosity threshold (default: logging.INFO).
        max_bytes: Maximum size per log file before rotation triggers.
        backup_count: Number of historical rotated log files to retain.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers if logger was previously instantiated
    if not logger.handlers:
        # Standard formatting: Timestamp | Level | Component | Message
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 1. Console Stream Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # 2. Rotating File Handler
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path: Path = LOGS_DIR / log_file_name
        file_handler = RotatingFileHandler(
            filename=str(log_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
