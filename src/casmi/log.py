"""loguru helper dùng chung cho experiments và pipeline_sim.

Idempotent: gọi get_logger cùng tên trả về cùng logger, không nhân đôi sink.
Mặc định ghi ra artifacts/logs/<date>_<name>.log (dữ liệu bền — /tmp là tmpfs).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

_FORMAT = "[{time:YYYY-MM-DD HH:mm:ss}] {level} {name}: {message}"


class _LoggerBox:
    """Giữ map tên -> (logger, sink_file_id) để idempotent."""

    _cache: dict[str, tuple[object, int]] = {}  # noqa: RUF012

    @classmethod
    def get(cls, name: str, log_dir: Path | None = None):
        if name in cls._cache:
            return cls._cache[name][0]
        lg = logger.bind(name=name)
        # remove sink default stderr rồi thêm lại, để kiểm soát format
        lg.remove()
        lg.add(sys.stderr, format=_FORMAT, level="INFO")
        file_id = lg.add(
            _make_file_sink(log_dir, name),
            format=_FORMAT,
            level="DEBUG",
            rotation="50 MB",
        )
        cls._cache[name] = (lg, file_id)
        return lg


def _make_file_sink(log_dir: Path | None, name: str) -> str:
    d = Path(log_dir) if log_dir else Path("artifacts/logs")
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%d")
    return str(d / f"{stamp}_{name}.log")


def get_logger(name: str, log_dir: Path | str | None = None):
    """Trả về loguru logger ghi stderr + file, idempotent theo `name`."""
    return _LoggerBox.get(name, Path(log_dir) if log_dir else None)
