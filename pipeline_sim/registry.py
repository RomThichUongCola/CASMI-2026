"""Registry các stage của pipeline_sim."""
from __future__ import annotations

from collections.abc import Callable

_REGISTRY: dict[str, Callable[[dict], dict]] = {}


def register(name: str) -> Callable:
    def deco(fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        _REGISTRY[name] = fn
        return fn

    return deco


def get(name: str) -> Callable[[dict], dict]:
    if name not in _REGISTRY:
        raise KeyError(f"Stage chưa đăng ký: {name}. Có: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)
