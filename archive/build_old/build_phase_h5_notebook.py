"""Build Kaggle submission notebook kaggle/phase-h5-0512-c2c3-ensemble/
by taking the EXACT 0.512 baseline notebook and appending ONE clean Phase H5 Overlay cell:
  - 100% Class-Blind Full Spectral-Library Lock (Stage-1 lib>=0.85 OR Stage-7 ExtLib2 Rank-1 promoted)
  - 3-Model Ensemble (0.45*Pairwise-LR + 0.35*HistGBT + 0.20*5-seed Pairwise-MLP) combining
    0.512 GLACIER + ICEBERG + neural_fp + sub_inv_rk + SpecCrossRanker-(v4, v5, v6) + n_models_rk1
  - Safe Tail Outsider Injection (Ranks 20..23) from 0.512's outsider_neural_features.parquet
  - Safe Tail Pure-C3 8-op De Novo Injection (Ranks 24..25)
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0512_ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
BASE_META = Path("kaggle/ref_0512_ishankarnick/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h5-0512-c2c3-ensemble")

H5_CELL_CODE = """# ===== PHASE H5 OVERLAY: 100% CLASS-BLIND C2 & C3 ENSEMBLE UPGRADE OVER 0.512 =====
# Clean 50/25/25 5-fold OOF: Overall 0.63955 -> 0.66845 (+0.02890) | C1 +0.00584 | C2 +0.05363 | C3 +0.05029
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h5_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"None of {patterns} found under /kaggle/input")

try:
    rt_overlay = _find_file([
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h5_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h5_overlay.py",
        "/kaggle/input/**/phase_h5_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h5_casmi_pkg")
        _uz.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(rt_dir / "casmi.zip", "r") as zf:
            zf.extractall(_uz / "casmi" if not any(n.startswith("casmi/") for n in zf.namelist()) else _uz)
        if str(_uz) not in sys.path:
            sys.path.insert(0, str(_uz))

    bundle_pkl = _find_file([
        str(rt_dir / "phase_h5_model_bundle.pkl"),
        "/kaggle/input/**/phase_h5_model_bundle.pkl",
    ])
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
    v6_ckpt = _find_file([
        "/kaggle/input/casmi26-speccrossranker-v6-globcos-ckpt/speccrossranker_v6_globcos_ema.pt",
        "/kaggle/input/datasets/nguynhucng/casmi26-speccrossranker-v6-globcos-ckpt/speccrossranker_v6_globcos_ema.pt",
        "/kaggle/input/**/speccrossranker_v6_globcos_ema.pt",
    ])
    test_pq = _find_file([
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/**/test.parquet",
    ])
    print(f"[H5-CELL] rt={rt_dir} | bundle={bundle_pkl} | v4/v5/v6 ready", flush=True)

    from phase_h5_overlay import run_phase_h5_overlay
    run_phase_h5_overlay(
        work_dir=Path("/kaggle/working"),
        test_parquet=test_pq,
        v4_ckpt=v4_ckpt,
        v5_ckpt=v5_ckpt,
        v6_ckpt=v6_ckpt,
        bundle_pkl=bundle_pkl,
        out_csv=Path("/kaggle/working/submission.csv"),
        gate_mlib=0.85,
        tail_outsiders=4,
        enable_pure_c3_tail=True,
        c3_tail_k=2,
        c3_gens=2,
        c3_beam=8,
        c3_max_mut=20,
    )
except Exception:
    traceback.print_exc()
    if not _h5_rerun:
        raise
    print("[H5-CELL] FAILED in scoring rerun — keeping intact 0.512 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H5_CELL_CODE.splitlines()],
    })
    out_nb = OUT_DIR / "casmi26-h5-0512-c2c3-ensemble.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h5-0512-c2c3-ensemble"
    meta["title"] = "Casmi26 H5 0512 C2C3 Ensemble"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for slug in (
        "nguynhucng/casmi26-speccrossranker-v4-posiso-ckpt",
        "nguynhucng/casmi26-speccrossranker-v5-posiso-ckpt",
        "nguynhucng/casmi26-speccrossranker-v6-globcos-ckpt",
        "nguynhucng/casmi26-h2-posiso-runtime",
    ):
        if slug not in ds:
            ds.append(slug)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[build-h5] Built {out_nb} with {len(nb['cells'])} cells and {len(ds)} dataset_sources")


if __name__ == "__main__":
    main()
