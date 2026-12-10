"""Hydra entry cho pipeline_sim: chạy stage hoặc chuỗi stage tới điểm dừng.

Dùng: python -m pipeline_sim.run stage=s00 upto=s02
"""
from __future__ import annotations

import importlib
import pkgutil
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from pipeline_sim import registry
from pipeline_sim.cache import cached_dir, has_cached, mark_done, stage_dir, stage_key


def _import_all_stages() -> None:
    import pipeline_sim.stages as stages_pkg

    for m in pkgutil.iter_modules(stages_pkg.__path__):
        importlib.import_module(f"pipeline_sim.stages.{m.name}")


@hydra.main(config_path="conf", version_base=None)
def main(cfg: DictConfig) -> None:
    _import_all_stages()
    stage = OmegaConf.select(cfg, "stage")
    upto = OmegaConf.select(cfg, "upto")
    if not stage and not upto:
        raise SystemExit("Cần stage=<tên> hoặc upto=<tên|all>")
    order = registry.names()
    if upto:
        stop = len(order) - 1 if upto == "all" else order.index(upto)
        targets = order[: stop + 1]
    else:
        targets = [stage]
    ctx: dict[str, Any] = dict(cfg.get("ctx", {}))
    for name in targets:
        fn = registry.get(name)
        key = stage_key(name, dict(cfg.get("stage_cfg", {}).get(name, {})), list(ctx.values()))
        if has_cached(name, key):
            d = cached_dir(name, key)
            print(f"[psim] {name}: cache HIT {d}")
            ctx[f"cache::{name}"] = str(d)
            continue
        d = stage_dir(name, key)
        ctx["cache_dir"] = str(d)
        ctx = fn(ctx)
        mark_done(name, key, {"cache_dir": str(d)})
        print(f"[psim] {name}: RUN -> {d}")


if __name__ == "__main__":
    main()
