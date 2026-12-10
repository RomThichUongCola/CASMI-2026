"""loguru helper dùng chung cho experiments và pipeline_sim.

Idempotent: gọi get_logger cùng tên trả về cùng logger, không nhân đôi sink.
Mỗi tên có file sink riêng — get_logger("b") không phá sink của "a" (remove
chỉ sink của chính nó). Mặc định ghi ra artifacts/logs/<date>_<name>.log
(dữ liệu bền — /tmp là tmpfs).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

_FORMAT = "[{time:YYYY-MM-DD HH:mm:ss}] {level} {extra[name]}: {message}"


class _LoggerBox:
    """Map tên -> logger; sink ids lưu toàn cục để remove đúng sink của mình."""

    _cache: dict[str, object] = {}  # noqa: RUF012
    _sink_ids: list[int] = []  # noqa: RUF012
    _stderr_id: int | None = None

    @classmethod
    def get(cls, name: str, log_dir: Path | None = None):
        if name in cls._cache:
            return cls._cache[name]
        lg = logger.bind(name=name)
        # Sink stderr dùng chung, chỉ thêm một lần; file sink riêng mỗi tên.
        if cls._stderr_id is None:
            cls._stderr_id = lg.add(sys.stderr, format=_FORMAT, level="INFO")
        file_id = lg.add(
            _make_file_sink(log_dir, name),
            format=_FORMAT,
            level="DEBUG",
            rotation="50 MB",
            filter=lambda rec, _n=name: rec["extra"].get("name") == _n,
        )
        cls._sink_ids.append(file_id)
        cls._cache[name] = lg
        return lg


def _make_file_sink(log_dir: Path | None, name: str) -> str:
    d = Path(log_dir) if log_dir else Path("artifacts/logs")
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(tz=UTC).strftime("%Y%m%d")
    return str(d / f"{stamp}_{name}.log")


def get_logger(name: str, log_dir: Path | str | None = None):
    """Trả về loguru logger ghi stderr (dùng chung) + file riêng theo `name`."""
    return _LoggerBox.get(name, Path(log_dir) if log_dir else None)
