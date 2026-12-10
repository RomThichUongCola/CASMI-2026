"""Stage cache cho pipeline_sim: key = SHA-256(stage, config, input file states)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CACHE_ROOT = Path("pipeline_sim/cache")


def _input_state(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {"path": path, "missing": True}
    return {"path": path, "size": p.stat().st_size, "mtime": int(p.stat().st_mtime)}


def stage_key(stage: str, cfg: dict, inputs: list[str]) -> str:
    """Key cache: SHA-256 của (stage, canonical JSON của cfg, sorted input states)."""
    states = [_input_state(i) for i in inputs]
    states.sort(key=lambda s: str(s["path"]))
    payload = {"stage": stage, "cfg": cfg, "inputs": states}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def stage_dir(stage: str, key: str) -> Path:
    """Thư mục cache của một stage instance; caller tạo file output bên trong."""
    d = CACHE_ROOT / stage / key
    d.mkdir(parents=True, exist_ok=True)
    return d


def has_cached(stage: str, key: str) -> bool:
    return (CACHE_ROOT / stage / key / "_done.json").exists()


def mark_done(stage: str, key: str, meta: dict) -> None:
    d = stage_dir(stage, key)
    (d / "_done.json").write_text(json.dumps(meta, sort_keys=True))


def cached_dir(stage: str, key: str) -> Path | None:
    if has_cached(stage, key):
        return CACHE_ROOT / stage / key
    return None
