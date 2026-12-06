"""Build Phase F Kaggle submission notebook: 0.509 Exact NIST-Clean + Stage-5 Post-VT Top-25 Dual-Mode RRF Reranker.

Design (verified leak-free in artifacts/phase_a/phase_f_post_rerank_bench.json):
  - Keeps ALL 12 upstream stages + Exact VT 100% intact (0 disruption to APEX/NPX/E180X/VT calibration).
  - Appends an isolated GPU subprocess Stage-5 cell AFTER Exact VT that scores ONLY the final <=25
    candidate SMILES per molecule in submission.csv using SpecCrossRanker-v1-full (refit_full=True, 0% Class-1 blind spot).
  - Applies calibrated Reciprocal Rank Fusion (k=3.0, w_x=1.5):
      * library_max >= lib_gate (Class 1): lock_top1=True (Rank 1 untouchable; reranks ranks 2..25 -> +0.038 MRR@25 on misses).
      * library_max <  lib_gate (Class 2/3): lock_top1=False (reranks all 25 ranks -> +0.0873 MRR@25 vs base, +0.0968 on Class 3).
  - During commit fast-path (IS_RERUN=False), executes a real 12-molecule GPU dry-run on test.parquet
    (leaving control submission.csv unchanged) and raises loudly on any missing checkpoint or runtime error.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

BASE_DIR = Path("kaggle/submit-0509-nistclean")
BASE_NB = BASE_DIR / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"

STAGE5_RUNNER_PY = r'''"""Isolated Stage-5 Post-VT Top-25 SpecCrossRanker-v1-full RRF Reranker subprocess."""

from __future__ import annotations

import gc
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import sgn_v3_infer as _s3
import specmolgnn_infer as _sg
import speccrossranker_infer as _sx


_ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": 0.000548580,
}


def _parse_ce(v):
    if v is None:
        return None
    if isinstance(v, (int, float, np.floating, np.integer)):
        fv = float(v)
        return fv if np.isfinite(fv) and fv > 0.0 else None
    arr = np.asarray(v, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(arr.mean()) if len(arr) > 0 else None


def _feat_worker(smi: str):
    return (_s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi))


def _load_specs(comp_dir: str, target_mids: set[str]) -> dict[str, list]:
    tp = os.path.join(comp_dir, "test.parquet")
    if not os.path.isfile(tp):
        hits = sorted(glob.glob(os.path.join(comp_dir, "**", "test.parquet"), recursive=True), key=len)
        assert hits, f"test.parquet not found under {comp_dir}"
        tp = hits[0]
    pf = pq.ParquetFile(tp)
    cols = [
        "molecule_id", "ms2_mzs", "ms2_normalized_intensities",
        "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev",
    ]
    avail = [c for c in cols if c in pf.schema_arrow.names]
    spec_by_mol: dict[str, list] = {}
    for rg in range(pf.num_row_groups):
        tdf = pf.read_row_group(rg, columns=avail).to_pandas()
        tdf["molecule_id"] = tdf["molecule_id"].astype(str)
        tdf = tdf.loc[tdf["molecule_id"].isin(target_mids)]
        if len(tdf) == 0:
            continue
        for r in tdf.itertuples(index=False):
            m = str(r.molecule_id)
            prec = float(r.precursor_mz)
            add = str(getattr(r, "adduct", "[M+H]+"))
            pol = str(getattr(r, "ionization_mode", "positive"))
            ce = _parse_ce(getattr(r, "collision_energy_ev", None))
            nm = prec - _ADDUCT_DELTAS.get(
                _s3.ADDUCT_ALIASES.get(add, add),
                1.007276 if pol.lower().startswith("p") else -1.007276,
            )
            spec_by_mol.setdefault(m, []).append((r.ms2_mzs, r.ms2_normalized_intensities, prec, nm, add, ce, pol))
    return spec_by_mol


def _build_spec3_tensors(recs: list, dev: torch.device):
    s = len(recs)
    mz = np.zeros((1, s, _s3.MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, s, _s3.MAX_PEAKS), dtype=np.int32)
    mt = np.zeros((1, s, _s3.META_DIM), dtype=np.float32)
    ad = np.zeros((1, s), dtype=np.int64)
    pl = np.zeros((1, s), dtype=np.int64)
    sv = np.ones((1, s), dtype=bool)
    for i, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs):
        f = _s3.featurize_spectrum_v3(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
        mz[0, i], it[0, i], mt[0, i], ad[0, i], pl[0, i] = (
            f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"],
        )
    t_mt = torch.from_numpy(mt).to(dev)
    t_ad = torch.from_numpy(ad).to(dev)
    t_pl = torch.from_numpy(pl).to(dev)
    t_sv = torch.from_numpy(sv).to(dev)
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


def _rerank_rrf(cands: list[str], scores: np.ndarray, w_x: float, k: float, lock_top1: bool) -> list[str]:
    m = len(cands)
    if m <= (2 if lock_top1 else 1):
        return cands
    start = 1 if lock_top1 else 0
    sub_c = cands[start:]
    sub_s = scores[start:]
    finite = np.isfinite(sub_s)
    if finite.sum() < 2:
        return cands
    fill_val = float(np.nanmin(sub_s[finite])) - 1.0
    sub_s_clean = np.where(finite, sub_s, fill_val)
    base_ranks = np.arange(1, len(sub_c) + 1, dtype=np.float64)
    x_order = np.argsort(-sub_s_clean, kind="stable")
    x_ranks = np.empty_like(base_ranks)
    x_ranks[x_order] = np.arange(1, len(sub_c) + 1, dtype=np.float64)
    fused = (1.0 / (k + base_ranks)) + w_x * (1.0 / (k + x_ranks))
    new_ord = np.argsort(-fused, kind="stable")
    return cands[:start] + [sub_c[i] for i in new_ord]


def main() -> None:
    t0 = time.time()
    sub_in = sys.argv[1]
    sub_out = sys.argv[2]
    pub_pq = sys.argv[3]
    comp_dir = sys.argv[4]
    ckpt_name = sys.argv[5]
    lib_gate = float(sys.argv[6])
    w_x_c23 = float(sys.argv[7])
    w_x_c1 = float(sys.argv[8])
    rrf_k = float(sys.argv[9])
    max_mols = int(sys.argv[10])  # 0 = all, >0 = dry-run subset
    search_root = sys.argv[11] if len(sys.argv) > 11 else "/kaggle/input"

    hits = sorted(glob.glob(f"{search_root}/**/{ckpt_name}", recursive=True), key=len)
    assert hits, f"Checkpoint {ckpt_name} not found under {search_root}"
    ckpt_path = hits[0]

    sub_df = pd.read_csv(sub_in)
    assert list(sub_df.columns) == ["molecule_id", "smiles"], f"Bad submission columns: {sub_df.columns}"
    sub_df["molecule_id"] = sub_df["molecule_id"].astype(str)

    mol_lib: dict[str, float] = {}
    if pub_pq and os.path.isfile(pub_pq):
        pdf = pd.read_parquet(pub_pq, columns=["molecule_id", "library_max"])
        pdf["molecule_id"] = pdf["molecule_id"].astype(str)
        mol_lib = pdf.groupby("molecule_id")["library_max"].max().fillna(0.0).to_dict()

    work_indices = list(range(min(len(sub_df), max_mols))) if max_mols > 0 else list(range(len(sub_df)))
    target_mids = {str(sub_df.iloc[i]["molecule_id"]) for i in work_indices}
    spec_by_mol = _load_specs(comp_dir, target_mids)

    row_cands: dict[int, list[str]] = {}
    uniq_smis_set: set[str] = set()
    for i in work_indices:
        cands = [s for s in str(sub_df.iloc[i]["smiles"]).split(";") if s]
        row_cands[i] = cands
        uniq_smis_set.update(cands)
    uniq_smis = sorted(uniq_smis_set)

    tf0 = time.time()
    nw = min(4, os.cpu_count() or 1)
    try:
        if nw > 1 and len(uniq_smis) >= 64:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                feats = list(ex.map(_feat_worker, uniq_smis, chunksize=32))
        else:
            feats = [_feat_worker(s) for s in uniq_smis]
    except Exception:
        feats = [_feat_worker(s) for s in uniq_smis]
    print(f"[stage5-xrank] Featurized {len(uniq_smis)} unique SMILES for {len(work_indices)} mols in {time.time()-tf0:.1f}s", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _sx.load_speccrossranker_v1(ckpt_path, dev)

    mol_z, mol_s = {}, {}
    bm, ba, bn, bp, bs = [], [], [], [], []
    with torch.inference_mode():
        for smi, (mf, gf) in zip(uniq_smis, feats):
            if mf is not None and gf is not None:
                bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
            if len(bs) >= 256:
                zm, cs = net.encode_molecules(
                    torch.from_numpy(np.stack(bm)).to(dev),
                    torch.from_numpy(np.stack(ba)).to(dev),
                    torch.tensor(bn, dtype=torch.int32, device=dev),
                    torch.from_numpy(np.stack(bp)).to(dev),
                )
                for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                    mol_z[si] = zi
                    mol_s[si] = ci
                bm, ba, bn, bp, bs = [], [], [], [], []
        if bs:
            zm, cs = net.encode_molecules(
                torch.from_numpy(np.stack(bm)).to(dev),
                torch.from_numpy(np.stack(ba)).to(dev),
                torch.tensor(bn, dtype=torch.int32, device=dev),
                torch.from_numpy(np.stack(bp)).to(dev),
            )
            for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                mol_z[si] = zi
                mol_s[si] = ci

        new_smiles = sub_df["smiles"].astype(str).tolist()
        n_scored = n_changed = n_top1_changed = n_c1_locked = n_c23_unlocked = 0
        for i in work_indices:
            mid = str(sub_df.iloc[i]["molecule_id"])
            cands = row_cands[i]
            recs = spec_by_mol.get(mid)
            if not recs or len(cands) < 2:
                continue
            valid_pos = [j for j, smi in enumerate(cands) if smi in mol_z]
            if len(valid_pos) < 2:
                continue
            tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
            zs, qs = net.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)
            cz_b = torch.stack([mol_z[cands[j]] for j in valid_pos]).to(dev)
            cs_b = torch.stack([mol_s[cands[j]] for j in valid_pos]).to(dev)
            sc_v = net.pair_head.score_query_candidates(qs[0], cs_b, zs[0], cz_b, chunk_size=256).cpu().numpy().astype(np.float64)
            scores = np.full(len(cands), np.nan, dtype=np.float64)
            for j, val in zip(valid_pos, sc_v):
                scores[j] = val

            lib_m = float(mol_lib.get(mid, 0.0))
            is_c1 = lib_m >= lib_gate
            if is_c1:
                n_c1_locked += 1
                reranked = _rerank_rrf(cands, scores, w_x=w_x_c1, k=rrf_k, lock_top1=True)
            else:
                n_c23_unlocked += 1
                reranked = _rerank_rrf(cands, scores, w_x=w_x_c23, k=rrf_k, lock_top1=False)

            assert len(reranked) == len(cands) and sorted(reranked) == sorted(cands), f"Integrity mismatch on {mid}"
            if is_c1:
                assert reranked[0] == cands[0], f"Class-1 rank-1 lock violated on {mid}"
            n_scored += 1
            if reranked != cands:
                n_changed += 1
                if reranked[0] != cands[0]:
                    n_top1_changed += 1
            new_smiles[i] = ";".join(reranked)

    del net, mol_z, mol_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if max_mols == 0:
        out_df = pd.DataFrame({"molecule_id": sub_df["molecule_id"], "smiles": new_smiles})
        assert len(out_df) == len(sub_df) and (out_df["molecule_id"].values == sub_df["molecule_id"].values).all()
        tmp_out = sub_out + ".tmp"
        out_df.to_csv(tmp_out, index=False)
        os.replace(tmp_out, sub_out)

    print(
        f"[stage5-xrank] DONE ckpt={os.path.basename(ckpt_path)} dry={max_mols>0} dev={dev} | "
        f"scored={n_scored}/{len(work_indices)} changed={n_changed} top1_changed={n_top1_changed} "
        f"c1_lock1={n_c1_locked} c23_full25={n_c23_unlocked} | {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def _make_stage5_cell_source(
    ckpt_name: str,
    lib_gate: float,
    w_x_c23: float,
    w_x_c1: float,
    rrf_k: float,
    files_to_embed: dict[str, str],
) -> list[str]:
    lines = [
        "# Stage-5 Post-VT Dual-Mode Top-25 SpecCrossRanker-v1-full RRF Reranker (Phase F)",
        "import base64 as _b64_pf, os as _os_pf, shutil as _sh_pf, subprocess as _sp_pf, sys as _sys_pf, traceback as _tb_pf, zlib as _zl_pf",
        "from pathlib import Path as _P_pf",
        "_PF_ROOT = _P_pf('/kaggle/working')",
    ]
    for fname, content in files_to_embed.items():
        z = base64.b64encode(zlib.compress(content.encode("utf-8"), 9)).decode("ascii")
        lines.append(f"(_PF_ROOT / {fname!r}).write_text(_zl_pf.decompress(_b64_pf.b64decode({z!r})).decode())")
    lines.extend([
        "_pf_rerun = bool(_os_pf.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_pf_sub = str(_PF_ROOT / 'submission.csv')",
        "_pf_pub = str(_PF_ROOT / 'neural_public.parquet')",
        "_pf_comp = str(globals().get('COMP', '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'))",
        "if not _os_pf.path.isdir(_pf_comp):",
        "    _pf_comp = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'",
        "_pf_env = dict(_os_pf.environ)",
        "_pf_env['PYTHONPATH'] = str(_PF_ROOT) + (':' + _pf_env['PYTHONPATH'] if _pf_env.get('PYTHONPATH') else '')",
        "try:",
        "    if _pf_rerun:",
        "        _sh_pf.copy2(_pf_sub, str(_PF_ROOT / 'submission_before_stage5_xrank.csv'))",
        "    _pf_max = '0' if _pf_rerun else '12'",
        "    _pf_cmd = [",
        "        _sys_pf.executable, str(_PF_ROOT / 'stage5_post_vt_rerank.py'),",
        f"        _pf_sub, _pf_sub, _pf_pub, _pf_comp, {ckpt_name!r},",
        f"        {str(lib_gate)!r}, {str(w_x_c23)!r}, {str(w_x_c1)!r}, {str(rrf_k)!r}, _pf_max, '/kaggle/input'",
        "    ]",
        "    _pf_res = _sp_pf.run(_pf_cmd, env=_pf_env, check=False)",
        "    if _pf_res.returncode != 0:",
        "        raise RuntimeError(f'stage5_post_vt_rerank.py failed rc={_pf_res.returncode}')",
        "except Exception:",
        "    _tb_pf.print_exc()",
        "    if not _pf_rerun:",
        "        raise",
        "    print('STAGE5 XRANK FAILED in live rerun: keeping intact post-VT 0.509 submission', flush=True)",
    ])
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def build_phase_f(
    out_dir: Path,
    slug: str,
    title: str,
    nb_name: str,
    ckpt_dataset: str,
    ckpt_name: str,
    lib_gate: float,
    w_x_c23: float,
    w_x_c1: float,
    rrf_k: float,
) -> Path:
    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    meta = json.loads((BASE_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]

    files_to_embed = {
        "sgn_v3_infer.py": Path("src/casmi/sgn_v3_infer.py").read_text(encoding="utf-8"),
        "specmolgnn_infer.py": Path("src/casmi/specmolgnn_infer.py").read_text(encoding="utf-8"),
        "speccrossranker_infer.py": Path("src/casmi/speccrossranker_infer.py").read_text(encoding="utf-8"),
        "stage5_post_vt_rerank.py": STAGE5_RUNNER_PY,
    }
    stage5_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _make_stage5_cell_source(ckpt_name, lib_gate, w_x_c23, w_x_c1, rrf_k, files_to_embed),
    }
    # Insert right after the last code cell (Cell 25: Exact VT Overlay)
    last_code_idx = max(i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code")
    nb["cells"].insert(last_code_idx + 1, stage5_cell)

    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            compile("".join(c["source"]), f"{slug}_cell_{i}", "exec")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"{out_nb} too large: {len(nb_bytes):,} B"
    out_nb.write_bytes(nb_bytes)

    meta.pop("id_no", None)
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = nb_name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    if ckpt_dataset not in ds:
        ds.append(ckpt_dataset)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[build-phase-f] Built {out_nb} ({len(nb_bytes):,} B) | ds={ckpt_dataset} | ckpt={ckpt_name}", flush=True)
    return out_nb


def run_local_e2e(ckpt_path: Path, lib_gate: float, w_x_c23: float, w_x_c1: float, rrf_k: float) -> None:
    """Real subprocess E2E test against real data/raw/test.parquet + real checkpoint + mixed Class-1/Class-23 rows."""
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="phase_f_e2e_"))
    try:
        for fname, src in (
            ("sgn_v3_infer.py", Path("src/casmi/sgn_v3_infer.py")),
            ("specmolgnn_infer.py", Path("src/casmi/specmolgnn_infer.py")),
            ("speccrossranker_infer.py", Path("src/casmi/speccrossranker_infer.py")),
        ):
            shutil.copy2(src, tmp / fname)
        (tmp / "stage5_post_vt_rerank.py").write_text(STAGE5_RUNNER_PY, encoding="utf-8")
        ckpt_dir = tmp / "fake_input" / "xrank"
        ckpt_dir.mkdir(parents=True)
        shutil.copy2(ckpt_path, ckpt_dir / ckpt_path.name)

        test_df = pd.read_parquet("data/raw/test.parquet", columns=["molecule_id"]).drop_duplicates().head(4)
        mids = test_df["molecule_id"].astype(str).tolist()
        smis_pool = [
            "COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1", "COc1ccccc1C(=O)O",
            "CC(=O)Oc1ccccc1", "O=C(O)Cc1ccccc1O", "INVALID_SMILES_XXX",
        ]
        sub_in = tmp / "submission.csv"
        pd.DataFrame({"molecule_id": mids, "smiles": [";".join(smis_pool) for _ in mids]}).to_csv(sub_in, index=False)
        pub_pq = tmp / "neural_public.parquet"
        pd.DataFrame({
            "molecule_id": mids,
            "library_max": [0.92, 0.85, 0.35, 0.12][: len(mids)],
        }).to_parquet(pub_pq, index=False)

        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(tmp)
        res = subprocess.run(
            [
                sys.executable, str(tmp / "stage5_post_vt_rerank.py"),
                str(sub_in), str(sub_in), str(pub_pq), "data/raw",
                ckpt_path.name, str(lib_gate), str(w_x_c23), str(w_x_c1), str(rrf_k), "0", str(tmp / "fake_input"),
            ],
            env=env, capture_output=True, text=True, check=False,
        )
        print(res.stdout, flush=True)
        if res.returncode != 0:
            print(res.stderr, flush=True)
            raise RuntimeError(f"Phase F E2E failed rc={res.returncode}")
        out_df = pd.read_csv(sub_in)
        assert len(out_df) == len(mids)
        # Verify Class-1 rows (mids[0], mids[1]) strictly preserved rank 1!
        for i in (0, 1):
            assert out_df.iloc[i]["smiles"].split(";")[0] == smis_pool[0], f"Class-1 rank 1 changed on row {i}!"
        print("PHASE_F_SUBPROCESS_E2E_PASSED", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="kaggle/submit-f1-post-vt-xrank-full")
    ap.add_argument("--slug", default="nguynhucng/casmi26-f1-post-vt-xrank-full")
    ap.add_argument("--title", default="CASMI26 F1 Post VT XRank Full")
    ap.add_argument("--nb-name", default="casmi26-f1-post-vt-xrank-full.ipynb")
    ap.add_argument("--ckpt-dataset", default="nguynhucng/casmi26-speccrossranker-v1-full-ckpt")
    ap.add_argument("--ckpt-name", default="speccrossranker_v1_full.pt")
    ap.add_argument("--lib-gate", type=float, default=0.78)
    ap.add_argument("--w-x-c23", type=float, default=1.5)
    ap.add_argument("--w-x-c1", type=float, default=1.5)
    ap.add_argument("--rrf-k", type=float, default=3.0)
    ap.add_argument("--e2e-ckpt", default="")
    args = ap.parse_args()

    build_phase_f(
        Path(args.out_dir), args.slug, args.title, args.nb_name,
        args.ckpt_dataset, args.ckpt_name, args.lib_gate, args.w_x_c23, args.w_x_c1, args.rrf_k,
    )
    if args.e2e_ckpt:
        run_local_e2e(Path(args.e2e_ckpt), args.lib_gate, args.w_x_c23, args.w_x_c1, args.rrf_k)


if __name__ == "__main__":
    main()
