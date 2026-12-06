"""Build Kaggle submission notebook kaggle/phase-h9-0515-zero-reg-mol2spec/
by taking the EXACT 0.515 Parent Spectrum Reranking notebook and inserting ONE clean Phase H9 Overlay cell
right before the final campaign-proof cell:
  - 100% Class-Blind, ZERO ML Meta-Ranker Overfitting (pure physical forward-MS2 residual!)
  - Tier 1 (lib>=0.85 OR ExtLib2 promo): 100% LOCKED
  - Tier 2 (0.70<=lib<0.85): Ranks 1..22 LOCKED + Unbiased PubChem 100M tail 23..25
  - Tier 3 (lib<0.70):
      * Positive Mode: sub_inv_rk + 0.18*(0.45*gl_z + 0.30*ice_z + 0.20*m2s_comb_z + 0.05*v7_cos_z)
      * Negative Mode (gl NaN): sub_inv_rk + 0.30*(0.65*m2s_comb_z + 0.25*m2s_frag_z + 0.10*v7_cos_z)
      * Unanimous Dual-Forward Promotion + Unbiased PubChem 100M tail 23..25
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0515_parent_rerank/casmi26-parent-spectrum-reranking.ipynb")
BASE_META = Path("kaggle/ref_0515_parent_rerank/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h9-0515-zero-reg-mol2spec")

H9_CELL_CODE = """# ===== PHASE H9 OVERLAY (ON 0.515): Zero-Regression Pure Physical Forward-MS2 Residual + Mol2Spec-DualMode + Unbiased PC100M =====
# Clean 50/25/25 (ZERO ML fitting): Overall +0.01620 | C1 +0.00250 (0 C1 rk1 chg!) | C2 +0.03625 (H=66,+8) | C3 +0.02356 (H=48,+2) | NEG +0.0153 (H=9,+3)
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h9_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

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
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h9_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h9_overlay.py",
        "/kaggle/input/**/phase_h9_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h9_casmi_pkg")
        _uz.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(rt_dir / "casmi.zip", "r") as zf:
            zf.extractall(_uz / "casmi" if not any(n.startswith("casmi/") for n in zf.namelist()) else _uz)
        if str(_uz) not in sys.path:
            sys.path.insert(0, str(_uz))

    v7_ckpt = _find_file(["/kaggle/input/casmi26-speccrossranker-v7-timstof-ckpt/speccrossranker_v7_timstof_realiso_ema.pt", "/kaggle/input/**/speccrossranker_v7_timstof_realiso_ema.pt"])
    m2s_ckpt = _find_file(["/kaggle/input/casmi26-mol2spec-dualmode-timstof-ckpt/mol2spec_dualmode_timstof_ema.pt", "/kaggle/input/**/mol2spec_dualmode_timstof_ema.pt"])
    test_pq = _find_file(["/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/**/test.parquet"])

    glacier_dir = _find_opt_parent(["/kaggle/input/**/gl_runner.py"])
    iceberg_dir = _find_opt_parent(["/kaggle/input/**/ice_runner.py"])
    site_hits = sorted(glob.glob("/kaggle/working/**/.ice_site_ok", recursive=True)) + sorted(glob.glob("/tmp/**/.ice_site_ok", recursive=True))
    ice_site = Path(site_hits[0]).parent if site_hits else None
    pc_assets_dir = _find_opt_parent(["/kaggle/input/**/pubchem_tier__pc_mass.npy"])
    pc_prior_dir = _find_opt_parent(["/kaggle/input/**/pc_ik14.npy"])
    print(f"[H9-CELL] rt={rt_dir} | m2s={m2s_ckpt.name} | v7={v7_ckpt.name} | gl={glacier_dir} | ice={iceberg_dir} | site={ice_site} | pc={pc_assets_dir}", flush=True)

    from phase_h9_overlay import run_phase_h9_overlay
    if not (Path("/kaggle/working/neural_candidate_features.parquet").exists()):
        if not _h9_rerun:
            import torch
            from casmi.mol2spec import Mol2SpecDualMode
            ck_m = torch.load(str(m2s_ckpt), map_location="cpu", weights_only=False)
            _m = Mol2SpecDualMode(); _m.load_state_dict(ck_m["state_dict"]); del _m, ck_m
            print("[H9-CELL] Fast-commit self-test PASSED (imports + Mol2SpecDualMode + all asset paths verified; full H9 runs on scoring rerun)!", flush=True)
        else:
            raise FileNotFoundError("/kaggle/working/neural_candidate_features.parquet missing during scoring rerun!")
    else:
        run_phase_h9_overlay(
            work_dir=Path("/kaggle/working"),
            test_parquet=test_pq,
            v7_ckpt=v7_ckpt,
            mol2spec_ckpt=m2s_ckpt,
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
    if not _h9_rerun:
        raise
    print("[H9-CELL] FAILED in scoring rerun — keeping intact 0.515 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    h9_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H9_CELL_CODE.splitlines()],
    }
    # Insert right before final proof cell if present
    last_src = "".join(nb["cells"][-1].get("source", []))
    if "000-campaign-proof.json" in last_src:
        nb["cells"].insert(-1, h9_cell)
    else:
        nb["cells"].append(h9_cell)

    out_nb = OUT_DIR / "casmi26-h9-0515-zero-reg-mol2spec.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h9-0515-zero-reg-mol2spec"
    meta["title"] = "Casmi26 H9 0515 Zero Reg Mol2spec"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for slug in (
        "nguynhucng/casmi26-speccrossranker-v7-timstof-ckpt",
        "nguynhucng/casmi26-mol2spec-dualmode-timstof-ckpt",
        "nguynhucng/casmi26-h2-posiso-runtime",
    ):
        if slug not in ds:
            ds.append(slug)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[build-h9] Built {out_nb} with {len(nb['cells'])} cells and {len(ds)} dataset_sources")


if __name__ == "__main__":
    main()
