"""Build Kaggle submission notebook kaggle/phase-h3-0512-pclite-posiso-c3/
by taking the EXACT 0.512 baseline notebook and appending ONE clean Phase H3 Overlay cell
(Union >25 + PubChemLite Wide Mass-Window Recall + SpecCrossRanker-v4+v5 + 5-fold OOF 0.39726 + Parallel Pure-C3 8-op Tail).
"""

from __future__ import annotations

import json
from pathlib import Path

BASE_NB = Path("kaggle/ref_0512_ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence.ipynb")
BASE_META = Path("kaggle/ref_0512_ishankarnick/kernel-metadata.json")
OUT_DIR = Path("kaggle/phase-h3-0512-pclite-posiso-c3")

H3_CELL_CODE = """# ===== PHASE H3 OVERLAY: UNION >25 + PUBCHEMLITE WIDE RECALL + SPECCROSSRANKER-(v4+v5) + PARALLEL PURE-C3 8-OP =====
# - Strictly preserves 100% of Class 1 (mol_lib_max >= 0.65) bit-for-bit from 0.512 baseline.
# - Expands Class 2 recall via PubChemLite (±15 ppm, 385k structures) + Union >25 -> strict 5-fold OOF 0.39726 (C2=0.33050, C3=0.33731).
# - Runs 4-worker parallel 8-operator Pure-C3 de novo search & tail-injects only isomers beating retrieved tail.
import os, sys, glob, zipfile, traceback
from pathlib import Path

_h3_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _find_file(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"None of {patterns} found under /kaggle/input")

try:
    rt_overlay = _find_file([
        "/kaggle/input/casmi26-h2-posiso-runtime/phase_h3_overlay.py",
        "/kaggle/input/datasets/nguynhucng/casmi26-h2-posiso-runtime/phase_h3_overlay.py",
        "/kaggle/input/**/phase_h3_overlay.py",
    ])
    rt_dir = rt_overlay.parent
    if str(rt_dir) not in sys.path:
        sys.path.insert(0, str(rt_dir))
    if (rt_dir / "casmi.zip").exists():
        _uz = Path("/tmp/h3_casmi_pkg")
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
    weights_json = rt_dir / "h3_linear_weights.json"
    test_pq = _find_file([
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/test.parquet",
        "/kaggle/input/**/test.parquet",
    ])
    print(f"[H3-CELL] rt={rt_dir} | pclite={pclite_dir} | v4={v4_ckpt} | v5={v5_ckpt}", flush=True)

    from phase_h3_overlay import run_phase_h3_overlay
    run_phase_h3_overlay(
        work_dir=Path("/kaggle/working"),
        test_parquet=test_pq,
        pclite_dir=pclite_dir,
        v4_ckpt=v4_ckpt,
        v5_ckpt=v5_ckpt,
        weights_json=weights_json,
        out_csv=Path("/kaggle/working/submission.csv"),
        pclite_ppm=15.0,
        pclite_max_per_mol=400,
        pclite_keep_top=25,
        enable_pure_c3_tail=True,
        c3_gens=2,
        c3_beam=12,
        c3_max_mut=20,
        c3_tail_start=18,
    )
except Exception:
    traceback.print_exc()
    if not _h3_rerun:
        raise
    print("[H3-CELL] FAILED in scoring rerun — keeping intact 0.512 submission.csv!", flush=True)
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(BASE_NB.read_text())
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in H3_CELL_CODE.splitlines()],
    })
    out_nb = OUT_DIR / "casmi26-h3-0512-pclite-posiso-c3.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-h3-0512-pclite-posiso-c3"
    meta["title"] = "Casmi26 H3 0512 PcLite PosIso C3"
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
    print(f"[build-h3] Built {out_nb} ({len(nb['cells'])} cells, {len(ds)} datasets)")


if __name__ == "__main__":
    main()
