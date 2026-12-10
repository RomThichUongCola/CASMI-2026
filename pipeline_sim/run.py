"""Hydra entry cho pipeline_sim: chạy stage hoặc chuỗi stage tới điểm dừng.

Dùng: python -m pipeline_sim.run stage=s00 upto=s02
"""
from __future__ import annotations

import importlib
import json
import pkgutil
import sys
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from pipeline_sim import registry
from pipeline_sim.cache import cached_dir, has_cached, mark_done, stage_dir, stage_key


def _import_all_stages() -> None:
    import pipeline_sim.stages as stages_pkg

    for m in pkgutil.iter_modules(stages_pkg.__path__):
        importlib.import_module(f"pipeline_sim.stages.{m.name}")


def main(argv: list[str] | None = None) -> None:
    """Parse `key=value` args thủ công (struct-free, không cần + prefix)."""
    base = OmegaConf.create({"stage": None, "upto": None, "stage_cfg": {}, "ctx": {}})
    over = OmegaConf.from_cli(argv if argv is not None else sys.argv[1:])
    OmegaConf.set_struct(over, False)
    cfg = OmegaConf.merge(base, over)
    _import_all_stages()
    stage = OmegaConf.select(cfg, "stage")
    upto = OmegaConf.select(cfg, "upto")
    if not stage and not upto:
        raise SystemExit("Cần stage=<tên> hoặc upto=<tên|all>")
    order = registry.names()

    def resolve(name: str) -> str:
        matches = [n for n in order if n.startswith(name + "_")]
        return matches[0] if len(matches) == 1 else name

    if upto:
        stop = len(order) - 1 if upto == "all" else order.index(resolve(upto))
        targets = order[: stop + 1]
    else:
        targets = [resolve(stage)]
    ctx: dict[str, Any] = dict(cfg.get("ctx", {}))
    for name in targets:
        fn = registry.get(name)
        # inputs cache-key chỉ các ctx value là path tồn tại (bool/None không tính)
        path_inputs = [v for v in ctx.values() if isinstance(v, str) and Path(v).exists()]
        key = stage_key(name, dict((cfg.get("stage_cfg", {}) or {}).get(name, {})), path_inputs)
        if has_cached(name, key):
            d = cached_dir(name, key)
            meta = json.loads((d / "_done.json").read_text())
            print(f"[psim] {name}: cache HIT {d}")
            ctx["cache_dir"] = str(d)
            ctx.update(meta.get("ctx_out", {}))
            continue
        d = stage_dir(name, key)
        # ctx.cache_dir do caller chỉ định (CLI) được honor; stage_dir chỉ fallback
        ctx.setdefault("cache_dir", str(d))
        ctx = fn(ctx)
        # Lưu các key output của stage (trừ cache_dir) để stage sau restore khi HIT
        ctx_out = {k: v for k, v in ctx.items() if k not in ("cache_dir",)}
        mark_done(name, key, {"cache_dir": str(d), "ctx_out": ctx_out})
        print(f"[psim] {name}: RUN -> {d}")


if __name__ == "__main__":
    main()
