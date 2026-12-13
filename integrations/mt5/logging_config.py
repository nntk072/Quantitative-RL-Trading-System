import sys
from pathlib import Path

from loguru import logger


def configure_logging(log_path: str = "logs/mt5.log") -> None:
    """Replace all loguru sinks with INFO-level stdout output and a rotating file sink.

    The file sink rotates at 10 MB, keeps 14 days, and compresses rotated files.
    Existing sinks are removed first. If the file sink cannot be opened with
    ``PermissionError``, logging continues on stdout and a warning is emitted.

    Args:
        log_path: Destination path for the rotating application log. Its parent
            directory is created if missing.

    Raises:
        OSError: If the parent directory of ``log_path`` cannot be created.
    """
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger.remove()

    logger.add(sys.stdout, level="INFO", enqueue=True, backtrace=True, diagnose=False)

    try:
        logger.add(
            log_path,
            level="INFO",
            rotation="10 MB",
            retention="14 days",
            compression="zip",
            enqueue=True,
            backtrace=True,
            diagnose=False,
        )
    except PermissionError:
        logger.warning("Cannot write to {}, falling back to stdout-only logging", log_path)
