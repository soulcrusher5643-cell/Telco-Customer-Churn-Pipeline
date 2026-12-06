"""Logging utilities for console and file output."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def configure_logging(
    log_file: Path | str | None = Path("logs/pipeline.log"),
    level: int = logging.INFO,
    logger_name: str = "telco_churn",
) -> logging.Logger:
    """Configure a logger that writes formatted records to both console and a file.

    Args:
        log_file: Destination path for the log file. If ``None``, only console
            logging is configured.
        level: Minimum logging severity level.
        logger_name: Name of the logger to configure.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    # Clear pre-existing handlers so repeated invocations remain idempotent.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
