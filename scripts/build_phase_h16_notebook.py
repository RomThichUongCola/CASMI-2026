"""Build Kaggle submission notebook kaggle/phase-h16-0516-posglacier3m-fr-c3/
on top of Phase H13 v4 (LB 0.516) with the FIXED library lock (library_max column):
  - Stage 1: Exact Phase H13 v4 (LB 0.516) — 4-Model Neg-GLACIER Ensemble + Margin Gate on Negative Mode.
  - Stage 2: Pos-GLACIER 3-Model Ensemble (0.40*v1 + 0.30*v2 + 0.30*v3), Tier-4 +0.0266 MRR,
      Margin Gate Δs>=0.10 = 88.6% Hit@1, Stage-1/ExtLib >= 0.85 100% locked (library_max fix!).
  - Stage 3: H14 C3 CopyEdit-v3 Tail with FormulaRerankerNet formula blend
      (Base Top-1 + FR Top-1 = Top-2 31/37 = 83.8% vs 27/37 Base), LOCK Ranks 1..21, tail 22..25.
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0515_parent_rerank/casmi26-parent-spectrum-reranking.ipynb")
BASE_META = Path("kaggle/ref_0515_parent_rerank/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h16-0516-posglacier3m-fr-c3")

H16_CELL_CODE = """# ===== PHASE H16 OVERLAY (ON H13 v4 = 0.516): 3-Model Pos-GLACIER (0.40/0.30/0.30, FIXED library_max lock) + 4-Model Neg-GLACIER + FormulaRerankerNet C3 Tail =====
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h16_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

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
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h16_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h16_overlay.py",
        "/kaggle/input/**/phase_h16_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi" / "casmi").is_dir() and str(rt_dir / "casmi") not in sys.path:
        sys.path.insert(0, str(rt_dir / "casmi"))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h16_casmi_pkg")
        _uz.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(rt_dir / "casmi.zip", "r") as zf:
            zf.extractall(_uz / "casmi" if not any(n.startswith("casmi/") for n in zf.namelist()) else _uz)
        if str(_uz) not in sys.path:
            sys.path.insert(0, str(_uz))

    v7_ckpt = _find_file(["/kaggle/input/casmi26-speccrossranker-v7-timstof-ckpt/speccrossranker_v7_timstof_realiso_ema.pt", "/kaggle/input/**/speccrossranker_v7_timstof_realiso_ema.pt"])
    m2s_v1_ckpt = _find_file(["/kaggle/input/casmi26-mol2spec-dualmode-timstof-ckpt/mol2spec_dualmode_timstof_ema.pt", "/kaggle/input/**/mol2spec_dualmode_timstof_ema.pt"])
    m2s_v2_ckpt = _find_file(["/kaggle/input/casmi26-mol2spec-dualmode-v2-hires-ckpt/mol2spec_dualmode_v2_hires_ema.pt", "/kaggle/input/**/mol2spec_dualmode_v2_hires_ema.pt"])
    ng_v1 = _find_file(["/kaggle/input/casmi26-neg-glacier-v1-ckpt/neg_glacier_v1_ema.pt", "/kaggle/input/**/neg_glacier_v1_ema.pt"])
    ng_v2 = _find_file(["/kaggle/input/casmi26-neg-glacier-v2-ext-ckpt/neg_glacier_v2_ext_ema.pt", "/kaggle/input/**/neg_glacier_v2_ext_ema.pt"])
    ng_v3 = _find_file(["/kaggle/input/casmi26-neg-glacier-v3-entropy-ckpt/neg_glacier_v3_entropy_ema.pt", "/kaggle/input/**/neg_glacier_v3_entropy_ema.pt"])
    ng_v4 = _find_file(["/kaggle/input/casmi26-neg-glacier-v4-physfix-ckpt/neg_glacier_v4_physfix_ema.pt", "/kaggle/input/**/neg_glacier_v4_physfix_ema.pt"])
    pg_v1 = _find_file(["/kaggle/input/casmi26-pos-glacier-v1-entropy-ckpt/pos_glacier_v1_entropy_ema.pt", "/kaggle/input/**/pos_glacier_v1_entropy_ema.pt"])
    pg_v2 = _find_file(["/kaggle/input/casmi26-pos-glacier-v2-contrastive-ckpt/pos_glacier_v2_contrastive_ema.pt", "/kaggle/input/**/pos_glacier_v2_contrastive_ema.pt"])
    pg_v3 = _find_file(["/kaggle/input/casmi26-pos-glacier-v3-ext-ckpt/pos_glacier_v3_ext_ema.pt", "/kaggle/input/**/pos_glacier_v3_ext_ema.pt"])
    fr_ckpt = _find_file(["/kaggle/input/casmi26-c3-formula-reranker-ckpt/c3_formula_reranker_best.pt", "/kaggle/input/**/c3_formula_reranker_best.pt"])
    adp_v2_ckpt = _find_file(["/kaggle/input/casmi26-c3-dreams-adapter-v2-ckpt/c3_dreams_adapter_v2_best.pt", "/kaggle/input/**/c3_dreams_adapter_v2_best.pt"])
    ce_v3_ckpt = _find_file(["/kaggle/input/casmi26-c3-copyedit-v3-deltaformula-ckpt/copyedit_v3_deltaformula_best.pt", "/kaggle/input/**/copyedit_v3_deltaformula_best.pt"])
    dreams_emb_file = _find_file(["/kaggle/input/**/Enveda180_DreaMS_embeddings.npy"])
    dreams_dir = dreams_emb_file.parent
    test_pq = _find_file(["/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet", "/kaggle/input/**/test.parquet"])
    train_pq = _find_file(["/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet", "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet", "/kaggle/input/**/train.parquet"])

    ng_ckpts = [(ng_v1, 0.20), (ng_v2, 0.25), (ng_v3, 0.35), (ng_v4, 0.20)]
    pg_ckpts = [(pg_v1, 0.40), (pg_v2, 0.30), (pg_v3, 0.30)]

    glacier_dir = _find_opt_parent(["/kaggle/input/**/gl_runner.py"])
    iceberg_dir = _find_opt_parent(["/kaggle/input/**/ice_runner.py"])
    site_hits = sorted(glob.glob("/kaggle/working/**/.ice_site_ok", recursive=True)) + sorted(glob.glob("/tmp/**/.ice_site_ok", recursive=True))
    ice_site = Path(site_hits[0]).parent if site_hits else None
    pc_assets_dir = _find_opt_parent(["/kaggle/input/**/pubchem_tier__pc_mass.npy"])
    pc_prior_dir = _find_opt_parent(["/kaggle/input/**/pc_ik14.npy"])
    print(f"[H16-CELL] rt={rt_dir} | pg_ens=3 (0.40/0.30/0.30) | ng_ens=4 | adp={adp_v2_ckpt.name} | ce={ce_v3_ckpt.name} | fr={fr_ckpt.name}", flush=True)

    from phase_h16_overlay import run_phase_h16_overlay, _load_pg_ensemble
    from phase_h14_overlay import _load_copyedit_v3, _load_dreams_adapter_v2
    from phase_h13_overlay import _load_ng_ensemble
    from phase_h10_overlay import _load_m2s_ckpt
    if not (Path("/kaggle/working/neural_candidate_features.parquet").exists()):
        if not _h16_rerun:
            import torch
            _m1, _ = _load_m2s_ckpt(m2s_v1_ckpt, torch.device("cpu"))
            _m2, _ = _load_m2s_ckpt(m2s_v2_ckpt, torch.device("cpu"))
            from casmi.formula_reranker import load_formula_reranker
            _ngs = _load_ng_ensemble(ng_ckpts, torch.device("cpu"))
            _pgs = _load_pg_ensemble(pg_ckpts, torch.device("cpu"))
            _fr = load_formula_reranker(fr_ckpt, torch.device("cpu"))
            _adp = _load_dreams_adapter_v2(adp_v2_ckpt, torch.device("cpu"))
            _ce, _voc = _load_copyedit_v3(ce_v3_ckpt, torch.device("cpu"))
            assert len(_ngs) == 4, f"Expected 4 Neg-GLACIER models, got {len(_ngs)}"
            assert len(_pgs) == 3, f"Expected 3 Pos-GLACIER models, got {len(_pgs)}"
            assert len(_voc) >= 40, f"Expected CopyEdit-v3 vocab >= 40, got {len(_voc)}"
            del _m1, _m2, _ngs, _pgs, _adp, _ce
            print("[H15-CELL] Fast-commit self-test PASSED (3-Model Pos-GLACIER + 4x Neg-GLACIER + FormulaRerankerNet + AdapterV2 + CopyEdit-v3 ALL verified)!", flush=True)
        else:
            raise FileNotFoundError("/kaggle/working/neural_candidate_features.parquet missing during scoring rerun!")
    else:
        run_phase_h16_overlay(
            work_dir=Path("/kaggle/working"),
            test_parquet=test_pq,
            train_parquet=train_pq,
            dreams_dir=dreams_dir,
            v7_ckpt=v7_ckpt,
            mol2spec_v1_ckpt=m2s_v1_ckpt,
            mol2spec_v2_ckpt=m2s_v2_ckpt,
            neg_glacier_ckpts=ng_ckpts,
            pos_glacier_ckpts=pg_ckpts,
            adapter_v2_ckpt=adp_v2_ckpt,
            copyedit_v3_ckpt=ce_v3_ckpt,
            formula_reranker_ckpt=fr_ckpt,
            out_csv=Path("/kaggle/working/submission.csv"),
            glacier_dir=glacier_dir,
            iceberg_dir=iceberg_dir,
            ice_site=ice_site,
            pc_assets_dir=pc_assets_dir,
            pc_prior_dir=pc_prior_dir,
            alpha_pos=0.20,
            pos_rk1_margin=0.10,
        )
except Exception:
    traceback.print_exc()
    if not _h16_rerun:
        raise
    print("[H15-CELL] FAILED in scoring rerun — keeping intact 0.515/0.516 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    h15_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H16_CELL_CODE.splitlines()],
    }
    last_src = "".join(nb["cells"][-1].get("source", []))
    if "000-campaign-proof.json" in last_src:
        nb["cells"].insert(-1, h15_cell)
    else:
        nb["cells"].append(h15_cell)

    out_nb = OUT_DIR / "casmi26-h16-0516-posglacier3m-fr-c3.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h16-0516-posglacier3m-fr-c3"
    meta["title"] = "Casmi26 H16 0516 Posglacier Negglacier C3"
    meta["code_file"] = out_nb.name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for slug in (
        "nguynhucng/casmi26-speccrossranker-v7-timstof-ckpt",
        "nguynhucng/casmi26-mol2spec-dualmode-timstof-ckpt",
        "nguynhucng/casmi26-mol2spec-dualmode-v2-hires-ckpt",
        "nguynhucng/casmi26-neg-glacier-v1-ckpt",
        "nguynhucng/casmi26-neg-glacier-v2-ext-ckpt",
        "nguynhucng/casmi26-neg-glacier-v3-entropy-ckpt",
        "nguynhucng/casmi26-neg-glacier-v4-physfix-ckpt",
        "nguynhucng/casmi26-pos-glacier-v1-entropy-ckpt",
        "nguynhucng/casmi26-pos-glacier-v2-contrastive-ckpt",
        "nguynhucng/casmi26-pos-glacier-v3-ext-ckpt",
        "nguynhucng/casmi26-c3-formula-reranker-ckpt",
        "nguynhucng/casmi26-c3-dreams-adapter-v2-ckpt",
        "nguynhucng/casmi26-c3-copyedit-v3-deltaformula-ckpt",
        "nguynhucng/casmi26-h2-posiso-runtime",
    ):
        if slug not in ds:
            ds.append(slug)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[build-h16] Built {out_nb} with {len(nb['cells'])} cells and {len(ds)} dataset_sources")


if __name__ == "__main__":
    main()
