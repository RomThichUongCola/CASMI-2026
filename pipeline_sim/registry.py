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
    # Alias: sNN resolve tới stage duy nhất có prefix sNN_ (nếu duy nhất)
    if name not in _REGISTRY:
        matches = [n for n in _REGISTRY if n.startswith(name + "_")]
        if len(matches) == 1:
            name = matches[0]
    if name not in _REGISTRY:
        raise KeyError(f"Stage chưa đăng ký: {name}. Có: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)
