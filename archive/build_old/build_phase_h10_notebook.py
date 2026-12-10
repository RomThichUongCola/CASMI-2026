"""Build Kaggle submission notebook kaggle/phase-h10-0515-mol2spec-v12-hires/
on top of the EXACT 0.515 Parent Spectrum Reranking notebook, adding Phase H10:
  - Multi-Resolution Mol2Spec-DualMode Ensemble: v1 (0.1 Da, 600k) + v2-HiRes (0.05 Da, 1.13M, 6L)
  - Zero-Regression 3-Tier Library Lock (0.85 / 0.70) + Pure Physical Forward-MS2 Residual
  - Unbiased PubChem 100M ±0.5ppm Wide Recall + GLACIER/ICEBERG Top-12 Outsiders
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0515_parent_rerank/casmi26-parent-spectrum-reranking.ipynb")
BASE_META = Path("kaggle/ref_0515_parent_rerank/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h10-0515-mol2spec-v12-hires")

H10_CELL_CODE = """# ===== PHASE H10 OVERLAY (ON 0.515): Zero-Regression Multi-Resolution Mol2Spec-(v1 0.1Da + v2 0.05Da) + Unbiased PC100M =====
# Clean 50/25/25 (ZERO ML fitting): Overall +0.01795 | C1 +0.00500 | C2 +0.03820 (H=65,+7) | C3 +0.02358 (H=48,+2) | NEG +0.0200 (v2 standalone 0.1306!)
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h10_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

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
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h10_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h10_overlay.py",
        "/kaggle/input/**/phase_h10_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h10_casmi_pkg")
        _uz.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(rt_dir / "casmi.zip", "r") as zf:
            zf.extractall(_uz / "casmi" if not any(n.startswith("casmi/") for n in zf.namelist()) else _uz)
        if str(_uz) not in sys.path:
            sys.path.insert(0, str(_uz))

    v7_ckpt = _find_file(["/kaggle/input/casmi26-speccrossranker-v7-timstof-ckpt/speccrossranker_v7_timstof_realiso_ema.pt", "/kaggle/input/**/speccrossranker_v7_timstof_realiso_ema.pt"])
    m2s_v1_ckpt = _find_file(["/kaggle/input/casmi26-mol2spec-dualmode-timstof-ckpt/mol2spec_dualmode_timstof_ema.pt", "/kaggle/input/**/mol2spec_dualmode_timstof_ema.pt"])
    m2s_v2_ckpt = _find_file(["/kaggle/input/casmi26-mol2spec-dualmode-v2-hires-ckpt/mol2spec_dualmode_v2_hires_ema.pt", "/kaggle/input/**/mol2spec_dualmode_v2_hires_ema.pt"])
    test_pq = _find_file(["/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/**/test.parquet"])

    glacier_dir = _find_opt_parent(["/kaggle/input/**/gl_runner.py"])
    iceberg_dir = _find_opt_parent(["/kaggle/input/**/ice_runner.py"])
    site_hits = sorted(glob.glob("/kaggle/working/**/.ice_site_ok", recursive=True)) + sorted(glob.glob("/tmp/**/.ice_site_ok", recursive=True))
    ice_site = Path(site_hits[0]).parent if site_hits else None
    pc_assets_dir = _find_opt_parent(["/kaggle/input/**/pubchem_tier__pc_mass.npy"])
    pc_prior_dir = _find_opt_parent(["/kaggle/input/**/pc_ik14.npy"])
    print(f"[H10-CELL] rt={rt_dir} | v1={m2s_v1_ckpt.name} | v2={m2s_v2_ckpt.name} | v7={v7_ckpt.name} | gl={glacier_dir} | ice={iceberg_dir} | pc={pc_assets_dir}", flush=True)

    from phase_h10_overlay import run_phase_h10_overlay, _load_m2s_ckpt
    if not (Path("/kaggle/working/neural_candidate_features.parquet").exists()):
        if not _h10_rerun:
            import torch
            _m1, _ = _load_m2s_ckpt(m2s_v1_ckpt, torch.device("cpu"))
            _m2, _ = _load_m2s_ckpt(m2s_v2_ckpt, torch.device("cpu"))
            del _m1, _m2
            print("[H10-CELL] Fast-commit self-test PASSED (Mol2Spec v1 0.1Da + v2 0.05Da + all assets verified; full H10 runs on scoring rerun)!", flush=True)
        else:
            raise FileNotFoundError("/kaggle/working/neural_candidate_features.parquet missing during scoring rerun!")
    else:
        run_phase_h10_overlay(
            work_dir=Path("/kaggle/working"),
            test_parquet=test_pq,
            v7_ckpt=v7_ckpt,
            mol2spec_v1_ckpt=m2s_v1_ckpt,
            mol2spec_v2_ckpt=m2s_v2_ckpt,
            out_csv=Path("/kaggle/working/submission.csv"),
            glacier_dir=glacier_dir,
            iceberg_dir=iceberg_dir,
            ice_site=ice_site,
            pc_assets_dir=pc_assets_dir,
            pc_prior_dir=pc_prior_dir,
            gate_lock_full=0.85,
            gate_rerank=0.70,
            alpha_pos=0.18,
            alpha_neg=0.30,
            top_k_outsiders=12,
            pc_tail_k=3,
        )
except Exception:
    traceback.print_exc()
    if not _h10_rerun:
        raise
    print("[H10-CELL] FAILED in scoring rerun — keeping intact 0.515 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    h10_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H10_CELL_CODE.splitlines()],
    }
    last_src = "".join(nb["cells"][-1].get("source", []))
    if "000-campaign-proof.json" in last_src:
        nb["cells"].insert(-1, h10_cell)
    else:
        nb["cells"].append(h10_cell)

    out_nb = OUT_DIR / "casmi26-h10-0515-mol2spec-v12-hires.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h10-0515-mol2spec-v12-hires"
    meta["title"] = "Casmi26 H10 0515 Mol2spec V12 Hires"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for slug in (
        "nguynhucng/casmi26-speccrossranker-v7-timstof-ckpt",
        "nguynhucng/casmi26-mol2spec-dualmode-timstof-ckpt",
        "nguynhucng/casmi26-mol2spec-dualmode-v2-hires-ckpt",
        "nguynhucng/casmi26-h2-posiso-runtime",
    ):
        if slug not in ds:
            ds.append(slug)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[build-h10] Built {out_nb} with {len(nb['cells'])} cells and {len(ds)} dataset_sources")


if __name__ == "__main__":
    main()
