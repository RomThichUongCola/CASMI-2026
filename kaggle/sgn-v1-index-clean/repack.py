"""Repackage SpecGraphNet-v1 pool index with collision-free filenames and honest n_sources_notrain."""

from __future__ import annotations

import glob
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def find_input(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"Missing {name} under /kaggle/input"
    return Path(hits[0])


def main() -> None:
    out_dir = Path("/kaggle/working")
    shutil.copyfile(find_input("pool_z_mol_fp16.npy"), out_dir / "sgn_v1_pool_z_fp16.npy")
    shutil.copyfile(find_input("pool_fp_packbits.npy"), out_dir / "sgn_v1_pool_fp_packbits.npy")
    shutil.copyfile(find_input("pool_elem_fp16.npy"), out_dir / "sgn_v1_pool_elem_fp16.npy")

    sp = pd.read_parquet(
        find_input("np_superpool_v1.parquet"),
        columns=["scorer_key", "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite"],
    )
    sp["nsrc_notrain"] = (
        sp["in_coconut"].astype(np.int32)
        + sp["in_lotus"].astype(np.int32)
        + sp["in_chebi_lmsd"].astype(np.int32)
        + sp["in_pubchemlite"].astype(np.int32)
    )
    nsrc_map = dict(zip(sp["scorer_key"].astype(str), np.log1p(sp["nsrc_notrain"].to_numpy(dtype=np.float32))))
    del sp

    pm = pd.read_parquet(find_input("pool_meta.parquet"), columns=["scorer_key", "smiles", "exact_mass", "is_np_core"])
    pm["log1p_nsrc_notrain"] = np.array([nsrc_map.get(str(k), 0.0) for k in pm["scorer_key"]], dtype=np.float32)
    pm.to_parquet(out_dir / "sgn_v1_pool_meta.parquet", index=False)

    z = np.load(out_dir / "sgn_v1_pool_z_fp16.npy", mmap_mode="r")
    assert len(pm) == len(z), f"Row mismatch: {len(pm)} vs {len(z)}"
    total_gb = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / 1e9
    print(f"[repack] Done N={len(pm)}, total_gb={total_gb:.3f}", flush=True)


if __name__ == "__main__":
    main()
