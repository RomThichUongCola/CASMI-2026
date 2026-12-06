"""Build Kaggle submission notebook kaggle/phase-h2-0512-posiso-union-c3/
by taking the EXACT 0.512 baseline notebook and appending ONE clean Phase H2 Overlay cell.
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0512_ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
BASE_META = Path("kaggle/ref_0512_ishankarnick/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h2-0512-posiso-union-c3")

H2_CELL_CODE = """# ===== PHASE H2 OVERLAY: UNION >25 + SPECCROSSRANKER-(v4-PosIso + v5-PosIso-25k) + PURE-C3 8-OP TAIL =====
# - Strictly preserves 100% of Class 1 (mol_lib_max >= 0.65) bit-for-bit from 0.512 baseline.
# - Reranks Union >25 (~60 cands/mol) for mlib < 0.65 via zero-leak NO_PPM_NO_DESC 5-fold Pairwise-LR (OOF 0.38519 vs 0.30851).
# - Runs safe 8-operator exact-formula Pure-C3 de novo search & tail-injects only isomers beating retrieved tail.
import os, sys, glob, traceback
from pathlib import Path

_h2_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"None of {patterns} found under /kaggle/input")

try:
    rt_overlay = _find_file([
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h2_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h2_overlay.py",
        "/kaggle/input/**/phase_h2_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        import zipfile
        _uz = Path("/tmp/h2_casmi_pkg")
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
    weights_json = rt_dir / "h2_linear_weights.json"
    test_pq = _find_file([
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/**/test.parquet",
    ])
    print(f"[H2-CELL] rt={rt_dir} | v4={v4_ckpt} | v5={v5_ckpt} | test={test_pq}", flush=True)

    from phase_h2_overlay import run_phase_h2_overlay
    run_phase_h2_overlay(
        work_dir=Path("/kaggle/working"),
        test_parquet=test_pq,
        v4_ckpt=v4_ckpt,
        v5_ckpt=v5_ckpt,
        weights_json=weights_json,
        out_csv=Path("/kaggle/working/submission.csv"),
        enable_pure_c3_tail=True,
        c3_gens=3,
        c3_beam=16,
        c3_max_mut=24,
        c3_tail_start=18,
    )
except Exception:
    traceback.print_exc()
    if not _h2_rerun:
        raise
    print("[H2-CELL] FAILED in scoring rerun — keeping intact 0.512 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H2_CELL_CODE.splitlines()],
    })
    out_nb = OUT_DIR / "casmi26-h2-0512-posiso-union-c3.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h2-0512-posiso-union-c3"
    meta["title"] = "Casmi26 H2 0512 PosIso Union C3"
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
    print(f"[build-h2] Built {out_nb} ({len(nb['cells'])} cells, {len(ds)} datasets)")


if __name__ == "__main__":
    main()
