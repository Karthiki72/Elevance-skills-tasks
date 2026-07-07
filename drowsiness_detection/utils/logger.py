"""
utils/logger.py  —  Centralised logging setup.
Every module imports `get_logger(__name__)` to get a consistent logger.
"""

import logging
import os
from datetime import datetime


def get_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    """
    Return a logger that writes to both stdout and a timestamped log file.

    Parameters
    ----------
    name    : module name (use __name__)
    log_dir : directory where log files are stored
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)-8s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler — one file per process start
    log_file = os.path.join(
        log_dir, f"{name.replace('.', '_')}_{datetime.now():%Y%m%d_%H%M%S}.log"
    )
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
