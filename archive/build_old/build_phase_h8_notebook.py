"""Build Kaggle submission notebook kaggle/phase-h8-0512-mol2spec-dualmode/
by taking the EXACT 0.512 baseline notebook and appending ONE clean Phase H8 Overlay cell:
  - 100% Class-Blind Full Spectral-Library Lock (Stage-1 lib>=0.85 OR Stage-7 ExtLib2 Rank-1 promoted)
  - Mol2Spec-DualMode-timsTOF-600k (0.1 Da Forward-MS2 Predictor covering BOTH Pos & Neg Mode!)
  - SpecCrossRanker-(v4, v6, v7-timsTOF-RealIso) on active Top-25 + Outsiders
  - GLACIER + ICEBERG Forward-MS2 Simulation on Top-12 v7-Ranked Outsiders (reusing /kaggle/working/ice_site)
  - 3-Model Ensemble (0.40*Pairwise-LR + 0.40*HistGBT + 0.20*5-seed Pairwise-MLP)
  - Unbiased PubChem 100M ±0.5ppm Wide Recall (Top-250 NP+PubMed Popularity + Top-150 Tanimoto)
    scored by Mol2Spec-DualMode -> Top-4 -> GLACIER Forward Verification + Strictly-Additive Tail
  - Parallel Pure-C3 Mol2Spec-guided 8-op De Novo Injection (Ranks 24..25)
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0512_ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
BASE_META = Path("kaggle/ref_0512_ishankarnick/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h8-0512-mol2spec-dualmode")

H8_CELL_CODE = """# ===== PHASE H8 OVERLAY: Mol2Spec-DualMode-timsTOF-600k + Unbiased PubChem 100M + Top-12 GL/ICE Outsiders =====
# Clean 50/25/25 5-fold OOF: Overall 0.63955 -> 0.67663 (+0.03708) | C1 +0.00834 | C2 0.45515 (H=66,+8) | C3 0.39373 (H=49,+3)
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h8_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"None of {patterns} found under /kaggle/input")

def _find_opt_parent(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0]).parent
    return None

try:
    rt_overlay = _find_file([
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h8_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h8_overlay.py",
        "/kaggle/input/**/phase_h8_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h8_casmi_pkg")
        _uz.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(rt_dir / "casmi.zip", "r") as zf:
            zf.extractall(_uz / "casmi" if not any(n.startswith("casmi/") for n in zf.namelist()) else _uz)
        if str(_uz) not in sys.path:
            sys.path.insert(0, str(_uz))

    bundle_pkl = _find_file([str(rt_dir / "phase_h8_mol2spec_bundle.pkl"), "/kaggle/input/**/phase_h8_mol2spec_bundle.pkl"])
    v4_ckpt = _find_file(["/kaggle/input/casmi26-speccrossranker-v4-posiso-ckpt/speccrossranker_v4_posiso_ema.pt", "/kaggle/input/**/speccrossranker_v4_posiso_ema.pt"])
    v6_ckpt = _find_file(["/kaggle/input/casmi26-speccrossranker-v6-globcos-ckpt/speccrossranker_v6_globcos_ema.pt", "/kaggle/input/**/speccrossranker_v6_globcos_ema.pt"])
    v7_ckpt = _find_file(["/kaggle/input/casmi26-speccrossranker-v7-timstof-ckpt/speccrossranker_v7_timstof_realiso_ema.pt", "/kaggle/input/**/speccrossranker_v7_timstof_realiso_ema.pt"])
    m2s_ckpt = _find_file(["/kaggle/input/casmi26-mol2spec-dualmode-timstof-ckpt/mol2spec_dualmode_timstof_ema.pt", "/kaggle/input/**/mol2spec_dualmode_timstof_ema.pt"])
    test_pq = _find_file(["/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/**/test.parquet"])

    glacier_dir = _find_opt_parent(["/kaggle/input/**/gl_runner.py"])
    iceberg_dir = _find_opt_parent(["/kaggle/input/**/ice_runner.py"])
    site_hits = sorted(glob.glob("/kaggle/working/**/.ice_site_ok", recursive=True)) + sorted(glob.glob("/tmp/**/.ice_site_ok", recursive=True))
    ice_site = Path(site_hits[0]).parent if site_hits else None
    pc_assets_dir = _find_opt_parent(["/kaggle/input/**/pubchem_tier__pc_mass.npy"])
    pc_prior_dir = _find_opt_parent(["/kaggle/input/**/pc_ik14.npy"])
    print(f"[H8-CELL] rt={rt_dir} | m2s={m2s_ckpt.name} | gl={glacier_dir} | ice={iceberg_dir} | site={ice_site} | pc={pc_assets_dir} | prior={pc_prior_dir}", flush=True)

    from phase_h8_overlay import run_phase_h8_overlay
    run_phase_h8_overlay(
        work_dir=Path("/kaggle/working"),
        test_parquet=test_pq,
        v4_ckpt=v4_ckpt,
        v6_ckpt=v6_ckpt,
        v7_ckpt=v7_ckpt,
        mol2spec_ckpt=m2s_ckpt,
        bundle_pkl=bundle_pkl,
        out_csv=Path("/kaggle/working/submission.csv"),
        glacier_dir=glacier_dir,
        iceberg_dir=iceberg_dir,
        ice_site=ice_site,
        pc_assets_dir=pc_assets_dir,
        pc_prior_dir=pc_prior_dir,
        gate_mlib=0.85,
        top_k_outsiders=12,
        enable_pc100m_wide=True,
        pc_tail_k=3,
        enable_pure_c3_tail=True,
        c3_tail_k=2,
        c3_gens=2,
        c3_beam=8,
        c3_max_mut=20,
    )
except Exception:
    traceback.print_exc()
    if not _h8_rerun:
        raise
    print("[H8-CELL] FAILED in scoring rerun — keeping intact 0.512 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H8_CELL_CODE.splitlines()],
    })
    out_nb = OUT_DIR / "casmi26-h8-0512-mol2spec-dualmode.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h8-0512-mol2spec-dualmode"
    meta["title"] = "Casmi26 H8 0512 Mol2spec Dualmode"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for slug in (
        "nguynhucng/casmi26-speccrossranker-v4-posiso-ckpt",
        "nguynhucng/casmi26-speccrossranker-v6-globcos-ckpt",
        "nguynhucng/casmi26-speccrossranker-v7-timstof-ckpt",
        "nguynhucng/casmi26-mol2spec-dualmode-timstof-ckpt",
        "nguynhucng/casmi26-h2-posiso-runtime",
    ):
        if slug not in ds:
            ds.append(slug)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[build-h8] Built {out_nb} with {len(nb['cells'])} cells and {len(ds)} dataset_sources")


if __name__ == "__main__":
    main()
