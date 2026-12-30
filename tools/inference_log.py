"""JSONL diagnostics for the inference process, separate from HTTP access logs."""

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

logger = logging.getLogger("muse.inference")
logger.addHandler(logging.NullHandler())


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        extra = record.msg if isinstance(record.msg, dict) else {"message": record.getMessage()}
        return json.dumps(
            {
                "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(  # noqa: UP017
                    timespec="milliseconds"
                ),
                "level": record.levelname,
                **extra,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )


def configure_logging(path: Path | None, level: str) -> None:
    handler: logging.Handler
    if path:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path, maxBytes=32 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
    else:
        handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    for previous in logger.handlers[:]:
        logger.removeHandler(previous)
        previous.close()
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False


def event(name: str, *, level: int = logging.INFO, **fields) -> None:
    data = {"event": name, **fields}
    # Explicit trace requests should still produce timing data at warning/error level.
    if name in ("layers_start", "layers", "layers_aborted"):
        level = logging.ERROR if name == "layers_aborted" else logging.INFO
        logger.handle(
            logger.makeRecord(logger.name, level, __file__, 0, data, (), None)
        )
    else:
        logger.log(level, data)
