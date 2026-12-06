"""Build Kaggle submission notebook kaggle/phase-h4-0512-safe-additive/
by taking the EXACT 0.512 baseline notebook and appending ONE clean Phase H4 Overlay cell
(100% Class-Blind: Stage-1 + ExtLib2 Lock, Rank 1..3 HARD-LOCKED, High-Precision PubChemLite ±15ppm at Ranks 4..5, Conservative Tail Refinement, Parallel Pure-C3 8-op at Ranks 21..25).
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0512_ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
BASE_META = Path("kaggle/ref_0512_ishankarnick/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h4-0512-safe-additive")

H4_CELL_CODE = """# ===== PHASE H4 OVERLAY: 100% CLASS-BLIND STRICTLY ADDITIVE UPGRADE OVER 0.512 =====
# - Locks 100% of Stage-1 (library_max >= 0.65) AND Stage-7 ExtLib2 promoted molecules.
# - HARD-LOCKS Ranks 1..3 of 0.512 on EVERY molecule (zero timsTOF Rank 1..3 regression!).
# - Inserts up to 2 high-confidence NEW PubChemLite ±15ppm structures at Ranks 4..5 (only if v4_cos >= Top-3 max - 0.02).
# - Conservative tail refinement (0.60*sub + 0.25*v4_cos + 0.15*v5_pair) + Parallel Pure-C3 8-op at Ranks 21..25.
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h4_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"None of {patterns} found under /kaggle/input")

try:
    rt_overlay = _find_file([
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h4_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h4_overlay.py",
        "/kaggle/input/**/phase_h4_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h4_casmi_pkg")
        _uz.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(rt_dir / "casmi.zip", "r") as zf:
            zf.extractall(_uz / "casmi" if not any(n.startswith("casmi/") for n in zf.namelist()) else _uz)
        if str(_uz) not in sys.path:
            sys.path.insert(0, str(_uz))

    v4_ckpt = _find_file([
        "/kaggle/input/casmi26-speccrossranker-v4-posiso-ckpt/speccrossranker_v4_posiso_ema.pt",
        "/kaggle/input/datasets/nguynhucng/casmi26-speccrossranker-v4-posiso-ckpt/speccrossranker_v4_posiso_ema.pt",
        "/kaggle/input/**/speccrossranker_v4_posiso_ema.pt",
    ])
    v5_ckpt = _find_file([
        "/kaggle/input/casmi26-speccrossranker-v5-posiso-ckpt/speccrossranker_v5_posiso_25k_ema.pt",
        "/kaggle/input/datasets/nguynhucng/casmi26-speccrossranker-v5-posiso-ckpt/speccrossranker_v5_posiso_25k_ema.pt",
        "/kaggle/input/**/speccrossranker_v5_posiso_25k_ema.pt",
    ])
    pclite_mass = _find_file([
        "/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_mass.npy",
        "/kaggle/input/**/pubchemlite_mass.npy",
    ])
    pclite_dir = pclite_mass.parent
    test_pq = _find_file([
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/**/test.parquet",
    ])
    print(f"[H4-CELL] rt={rt_dir} | pclite={pclite_dir} | v4={v4_ckpt} | v5={v5_ckpt}", flush=True)

    from phase_h4_overlay import run_phase_h4_overlay
    run_phase_h4_overlay(
        work_dir=Path("/kaggle/working"),
        test_parquet=test_pq,
        pclite_dir=pclite_dir,
        v4_ckpt=v4_ckpt,
        v5_ckpt=v5_ckpt,
        out_csv=Path("/kaggle/working/submission.csv"),
        gate_mlib=0.65,
        lock_top_k=3,
        pclite_ppm=15.0,
        pclite_max_per_mol=400,
        pclite_insert_k=2,
        pclite_cos_margin=0.02,
        enable_pure_c3_tail=True,
        c3_gens=2,
        c3_beam=12,
        c3_max_mut=20,
        c3_tail_start=20,
    )
except Exception:
    traceback.print_exc()
    if not _h4_rerun:
        raise
    print("[H4-CELL] FAILED in scoring rerun — keeping intact 0.512 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H4_CELL_CODE.splitlines()],
    })
    out_nb = OUT_DIR / "casmi26-h4-0512-safe-additive.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h4-0512-safe-additive"
    meta["title"] = "Casmi26 H4 0512 Safe Additive"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for slug in (
        "nguynhucng/casmi26-speccrossranker-v4-posiso-ckpt",
        "nguynhucng/casmi26-speccrossranker-v5-posiso-ckpt",
        "nguynhucng/casmi26-h2-posiso-runtime",
    ):
        if slug not in ds:
            ds.append(slug)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[build-h4] Built {out_nb} ({len(nb['cells'])} cells, {len(ds)} datasets)")


if __name__ == "__main__":
    main()
