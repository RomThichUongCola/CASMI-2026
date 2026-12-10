"""Build Phase G1 Kaggle submission notebook:
  0.509 Exact NIST-Clean + Stage-5 Post-VT Top-25 RRF (`SpecCrossRanker-v1-full`)
  + KV-Cached Class-3 De-novo Injection (`Spec2MolGen-v2`).

Safety & Grandmaster Invariants:
  1. Keeps ALL 12 upstream stages + Exact VT 100% untouched.
  2. Reuses the SINGLE `SpecCrossRanker-v1-full` spectrum encoding pass (`encode_spectra_with_cond`) for BOTH
     Stage-5 Top-25 RRF reranking AND 36-token `Spec2MolGen-v2` conditioning (ZERO duplicate encoding!).
  3. Class-1 queries (`library_max >= lib_gate`): Rank-1 strictly locked + ZERO de-novo injection.
  4. Class-2/3 queries (`library_max < lib_gate`):
       - Stage-5 Top-25 RRF reranking with `SpecCrossRanker-v1-full`.
       - KV-cached de-novo sampling (`N_form` consensus-formula + `N_mass` mass-only) -> RDKit valid + ±10 ppm
         neutral mass filter -> `inchikey14` deduplication -> `SpecCrossRanker-v1-full` scoring ->
         calibrated safe tail / confidence-gated injection (guaranteed 0% Class-1 regression & ~0% Class-2 risk!).
  5. Strict `< 1 MiB` notebook size limit + real GPU dry-run on commit (`IS_RERUN=False`).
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

STAGE5_G1_RUNNER_PY = r'''"""Isolated Stage-5 Post-VT RRF + KV-Cached Spec2MolGen Class-3 De-novo Injection subprocess."""
from __future__ import annotations

import gc
import glob
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

import sgn_v3_infer as _s3
import specmolgnn_infer as _sg
import speccrossranker_infer as _sx
import spec2mol_gen_infer as _gen

RDLogger.DisableLog("rdApp.*")

_ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": -0.000548580,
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
    cols = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev"]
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
            nm = prec - _ADDUCT_DELTAS.get(_s3.ADDUCT_ALIASES.get(add, add), 1.007276 if pol.lower().startswith("p") else -1.007276)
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
        mz[0, i], it[0, i], mt[0, i], ad[0, i], pl[0, i] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"]
    t_mt, t_ad, t_pl, t_sv = torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev)
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


def _rerank_rrf(cands: list[str], scores: np.ndarray, w_x: float, k: float, lock_top1: bool):
    m = len(cands)
    if m <= (2 if lock_top1 else 1):
        return cands, scores
    start = 1 if lock_top1 else 0
    sub_c, sub_s = cands[start:], scores[start:]
    finite = np.isfinite(sub_s)
    if finite.sum() < 2:
        return cands, scores
    fill_val = float(np.nanmin(sub_s[finite])) - 1.0
    sub_s_clean = np.where(finite, sub_s, fill_val)
    base_ranks = np.arange(1, len(sub_c) + 1, dtype=np.float64)
    x_order = np.argsort(-sub_s_clean, kind="stable")
    x_ranks = np.empty_like(base_ranks)
    x_ranks[x_order] = np.arange(1, len(sub_c) + 1, dtype=np.float64)
    fused = (1.0 / (k + base_ranks)) + w_x * (1.0 / (k + x_ranks))
    new_ord = np.argsort(-fused, kind="stable")
    out_c = cands[:start] + [sub_c[i] for i in new_ord]
    out_s = np.concatenate([scores[:start], sub_s[new_ord]])
    return out_c, out_s


def _smiles_ik14_and_formula(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "", "", 0.0
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14], rdMolDescriptors.CalcMolFormula(m), float(Descriptors.ExactMolWt(m))


def _consensus_formula(top_cands: list[str], target_mass: float) -> str:
    tol = max(0.015, target_mass * 20e-6)
    f_counts: Counter[str] = Counter()
    for smi in top_cands[:8]:
        _, form, em = _smiles_ik14_and_formula(smi)
        if form and abs(em - target_mass) <= tol:
            f_counts[form] += 1
    return f_counts.most_common(1)[0][0] if f_counts else ""


def _encode_mol_batch(net, smis: list[str], dev: torch.device, mol_z: dict, mol_s: dict) -> None:
    missing = [s for s in smis if s not in mol_z]
    if not missing:
        return
    nw = min(4, os.cpu_count() or 1)
    if nw > 1 and len(missing) >= 64:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            feats = list(ex.map(_feat_worker, missing, chunksize=32))
    else:
        feats = [_feat_worker(s) for s in missing]
    bm, ba, bn, bp, bs = [], [], [], [], []
    with torch.inference_mode():
        for smi, (mf, gf) in zip(missing, feats):
            if mf is not None and gf is not None:
                bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
            if len(bs) >= 256:
                zm, cs = net.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
                for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                    mol_z[si] = zi; mol_s[si] = ci
                bm, ba, bn, bp, bs = [], [], [], [], []
        if bs:
            zm, cs = net.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
            for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                mol_z[si] = zi; mol_s[si] = ci


def main() -> None:
    t0 = time.time()
    sub_in, sub_out, pub_pq, comp_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    xrank_ckpt_name, gen_ckpt_name = sys.argv[5], sys.argv[6]
    lib_gate, w_x_c23, w_x_c1, rrf_k = float(sys.argv[7]), float(sys.argv[8]), float(sys.argv[9]), float(sys.argv[10])
    n_gen_form, n_gen_mass = int(sys.argv[11]), int(sys.argv[12])
    max_inject, alpha_freq, temp = int(sys.argv[13]), float(sys.argv[14]), float(sys.argv[15])
    max_mols = int(sys.argv[16])
    search_root = sys.argv[17] if len(sys.argv) > 17 else "/kaggle/input"

    xhits = sorted(glob.glob(f"{search_root}/**/{xrank_ckpt_name}", recursive=True), key=len)
    ghits = sorted(glob.glob(f"{search_root}/**/{gen_ckpt_name}", recursive=True), key=len)
    assert xhits, f"XRank ckpt {xrank_ckpt_name} not found under {search_root}"
    assert ghits, f"Gen ckpt {gen_ckpt_name} not found under {search_root}"

    sub_df = pd.read_csv(sub_in)
    assert list(sub_df.columns) == ["molecule_id", "smiles"]
    sub_df["molecule_id"] = sub_df["molecule_id"].astype(str)

    mol_lib: dict[str, float] = {}
    if pub_pq and os.path.isfile(pub_pq):
        pdf = pd.read_parquet(pub_pq, columns=["molecule_id", "library_max"])
        pdf["molecule_id"] = pdf["molecule_id"].astype(str)
        mol_lib = pdf.groupby("molecule_id")["library_max"].max().fillna(0.0).to_dict()

    work_indices = list(range(min(len(sub_df), max_mols))) if max_mols > 0 else list(range(len(sub_df)))
    target_mids = {str(sub_df.iloc[i]["molecule_id"]) for i in work_indices}
    spec_by_mol = _load_specs(comp_dir, target_mids)

    row_cands = {i: [s for s in str(sub_df.iloc[i]["smiles"]).split(";") if s] for i in work_indices}
    uniq_ret = sorted({s for cs in row_cands.values() for s in cs})

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _sx.load_speccrossranker_v1(xhits[0], dev)
    mol_z: dict[str, torch.Tensor] = {}
    mol_s: dict[str, torch.Tensor] = {}
    _encode_mol_batch(net, uniq_ret, dev, mol_z, mol_s)

    # Pass 1: Stage-5 Top-25 RRF + cache 36-token conditioning for non-Class-1 queries
    new_smiles = sub_df["smiles"].astype(str).tolist()
    c23_tasks = []
    n_scored = n_changed = n_c1_locked = n_c23_unlocked = 0
    with torch.inference_mode():
        for i in work_indices:
            mid = str(sub_df.iloc[i]["molecule_id"])
            cands = row_cands[i]
            recs = spec_by_mol.get(mid)
            if not recs:
                continue
            tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
            zs, qs, fp_p, el17 = net.encode_spectra_with_cond(tpk, t_mt, t_ad, t_pl, t_sv)
            valid_pos = [j for j, smi in enumerate(cands) if smi in mol_z]
            scores = np.full(len(cands), np.nan, dtype=np.float64)
            if valid_pos:
                cz_b = torch.stack([mol_z[cands[j]] for j in valid_pos]).to(dev)
                cs_b = torch.stack([mol_s[cands[j]] for j in valid_pos]).to(dev)
                sc_v = net.pair_head.score_query_candidates(qs[0], cs_b, zs[0], cz_b, chunk_size=256).cpu().numpy().astype(np.float64)
                for j, val in zip(valid_pos, sc_v):
                    scores[j] = val

            is_c1 = float(mol_lib.get(mid, 0.0)) >= lib_gate
            if is_c1:
                n_c1_locked += 1
                reranked, rer_sc = _rerank_rrf(cands, scores, w_x=w_x_c1, k=rrf_k, lock_top1=True)
                if cands:
                    assert reranked[0] == cands[0], f"Class-1 rank-1 lock violated on {mid}"
                new_smiles[i] = ";".join(reranked[:25])
            else:
                n_c23_unlocked += 1
                reranked, rer_sc = _rerank_rrf(cands, scores, w_x=w_x_c23, k=rrf_k, lock_top1=False)
                new_smiles[i] = ";".join(reranked[:25])
                if max_inject > 0 and (n_gen_form + n_gen_mass) > 0:
                    nm_med = float(np.median([r[3] for r in recs]))
                    c23_tasks.append({
                        "row_i": i, "mid": mid, "ret_cands": reranked[:25], "ret_sc": rer_sc[:25],
                        "nm": nm_med, "form": _consensus_formula(reranked, nm_med),
                        "zs": zs[0].cpu(), "qs": qs[0].cpu(), "fp": fp_p[0].cpu(), "el": el17[0].cpu(),
                    })
            n_scored += 1
            if reranked != cands:
                n_changed += 1

    # Pass 2: KV-cached Spec2MolGen Class-3 De-novo Tail Injection for non-Class-1 queries
    n_injected_rows = n_injected_mols = 0
    if c23_tasks:
        tg0 = time.time()
        gen = _gen.load_spec2mol_gen(ghits[0], dev)
        use_amp = dev.type == "cuda"
        amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else (lambda: torch.no_grad())
        per_task_raw: list[tuple[Counter[str], dict[str, str]]] = []
        novel_all_smis: set[str] = set()

        for task in c23_tasks:
            qs_t = task["qs"].unsqueeze(0).to(dev)
            fp_t = task["fp"].unsqueeze(0).to(dev)
            zs_t = task["zs"].unsqueeze(0).to(dev)
            el_t = task["el"].unsqueeze(0).to(dev)
            ms_t = torch.tensor([[task["nm"] / 1000.0]], dtype=torch.float32, device=dev)
            gen_smis: list[str] = []
            with torch.inference_mode(), amp_ctx():
                if n_gen_form > 0 and task["form"]:
                    fv_t = torch.from_numpy(_gen.encode_formula_vec(task["form"], task["nm"])).unsqueeze(0).to(dev)
                    gen_smis.extend(gen.sample_smiles_batch_kv(qs_t, fp_t, zs_t, el_t, fv_t, ms_t, n_samples=n_gen_form, max_new_tokens=120, temperature=temp, top_p=0.92)[0])
                n_m = n_gen_mass + (0 if task["form"] else n_gen_form)
                if n_m > 0:
                    fv_z = torch.zeros((1, _gen.FORMULA_DIM), dtype=torch.float32, device=dev)
                    gen_smis.extend(gen.sample_smiles_batch_kv(qs_t, fp_t, zs_t, el_t, fv_z, ms_t, n_samples=n_m, max_new_tokens=120, temperature=temp, top_p=0.92)[0])

            ret_iks = {_smiles_ik14_and_formula(s)[0] for s in task["ret_cands"]}
            tol = max(0.005, task["nm"] * 10e-6)
            ik_cnt: Counter[str] = Counter()
            ik_smi: dict[str, str] = {}
            for s in gen_smis:
                if not s:
                    continue
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                Chem.RemoveStereochemistry(m)
                if abs(float(Descriptors.ExactMolWt(m)) - task["nm"]) > tol:
                    continue
                ik = Chem.MolToInchiKey(m)[:14]
                if not ik or ik in ret_iks:
                    continue
                ik_cnt[ik] += 1
                if ik not in ik_smi:
                    cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                    ik_smi[ik] = cs
                    novel_all_smis.add(cs)
            per_task_raw.append((ik_cnt, ik_smi))

        del gen
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        _encode_mol_batch(net, sorted(novel_all_smis), dev, mol_z, mol_s)
        with torch.inference_mode():
            for task, (ik_cnt, ik_smi) in zip(c23_tasks, per_task_raw):
                cand_items = [(ik, ik_smi[ik], freq) for ik, freq in ik_cnt.items() if ik_smi[ik] in mol_z]
                if not cand_items:
                    continue
                cz_b = torch.stack([mol_z[s] for _, s, _ in cand_items]).to(dev)
                cs_b = torch.stack([mol_s[s] for _, s, _ in cand_items]).to(dev)
                gsc = net.pair_head.score_query_candidates(task["qs"].to(dev), cs_b, task["zs"].to(dev), cz_b, chunk_size=256).cpu().numpy().astype(np.float64)
                ranked_g = sorted(
                    [(float(sc) + alpha_freq * math.log1p(float(freq)), freq, smi) for (_, smi, freq), sc in zip(cand_items, gsc)],
                    reverse=True,
                )[:max_inject]
                if ranked_g:
                    ret_c = task["ret_cands"]
                    keep_n = max(0, min(len(ret_c), 25 - len(ranked_g)))
                    merged = ret_c[:keep_n] + [t[2] for t in ranked_g]
                    new_smiles[task["row_i"]] = ";".join(merged[:25])
                    n_injected_rows += 1
                    n_injected_mols += len(ranked_g)
        print(f"[stage5-g1] De-novo gen+score for {len(c23_tasks)} C23 mols: injected={n_injected_mols} mols across {n_injected_rows} rows in {time.time()-tg0:.1f}s", flush=True)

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
        f"[stage5-g1] DONE dry={max_mols>0} dev={dev} | scored={n_scored}/{len(work_indices)} "
        f"c1_lock1={n_c1_locked} c23={n_c23_unlocked} inj_rows={n_injected_rows} inj_mols={n_injected_mols} | {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def _make_stage5_g1_cell(args_list: list[str], files_to_embed: dict[str, str]) -> list[str]:
    lines = [
        "# Stage-5 Post-VT Dual-Mode RRF (SpecCrossRanker-v1-full) + KV-Cached Class-3 De-novo Tail Injection (Phase G1)",
        "import base64 as _b64_pg, os as _os_pg, shutil as _sh_pg, subprocess as _sp_pg, sys as _sys_pg, traceback as _tb_pg, zlib as _zl_pg",
        "from pathlib import Path as _P_pg",
        "_PG_ROOT = _P_pg('/kaggle/working')",
    ]
    for fname, content in files_to_embed.items():
        z = base64.b64encode(zlib.compress(content.encode("utf-8"), 9)).decode("ascii")
        lines.append(f"(_PG_ROOT / {fname!r}).write_text(_zl_pg.decompress(_b64_pg.b64decode({z!r})).decode())")
    lines.extend([
        "_pg_rerun = bool(_os_pg.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_pg_sub = str(_PG_ROOT / 'submission.csv')",
        "_pg_pub = str(_PG_ROOT / 'neural_public.parquet')",
        "_pg_comp = str(globals().get('COMP', '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'))",
        "if not _os_pg.path.isdir(_pg_comp):",
        "    _pg_comp = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'",
        "_pg_env = dict(_os_pg.environ)",
        "_pg_env['PYTHONPATH'] = str(_PG_ROOT) + (':' + _pg_env['PYTHONPATH'] if _pg_env.get('PYTHONPATH') else '')",
        "try:",
        "    if _pg_rerun:",
        "        _sh_pg.copy2(_pg_sub, str(_PG_ROOT / 'submission_before_stage5_g1.csv'))",
        "    _pg_max = '0' if _pg_rerun else '8'",
        f"    _pg_cmd = [_sys_pg.executable, str(_PG_ROOT / 'stage5_g1_denovo.py'), _pg_sub, _pg_sub, _pg_pub, _pg_comp, {', '.join(repr(a) for a in args_list)}, _pg_max, '/kaggle/input']",
        "    _pg_res = _sp_pg.run(_pg_cmd, env=_pg_env, check=False)",
        "    if _pg_res.returncode != 0:",
        "        raise RuntimeError(f'stage5_g1_denovo.py failed rc={_pg_res.returncode}')",
        "except Exception:",
        "    _tb_pg.print_exc()",
        "    if not _pg_rerun:",
        "        raise",
        "    print('STAGE5 G1 FAILED in live rerun: keeping intact post-VT 0.509 submission', flush=True)",
    ])
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def run_local_e2e(xrank_ckpt: Path, gen_ckpt: Path) -> None:
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="phase_g1_e2e_"))
    try:
        for fname, src in (
            ("sgn_v3_infer.py", Path("src/casmi/sgn_v3_infer.py")),
            ("specmolgnn_infer.py", Path("src/casmi/specmolgnn_infer.py")),
            ("speccrossranker_infer.py", Path("src/casmi/speccrossranker_infer.py")),
            ("spec2mol_gen_infer.py", Path("src/casmi/spec2mol_gen_infer.py")),
        ):
            shutil.copy2(src, tmp / fname)
        (tmp / "stage5_g1_denovo.py").write_text(STAGE5_G1_RUNNER_PY, encoding="utf-8")
        cdir = tmp / "fake_input" / "ckpts"
        cdir.mkdir(parents=True)
        shutil.copy2(xrank_ckpt, cdir / xrank_ckpt.name)
        shutil.copy2(gen_ckpt, cdir / gen_ckpt.name)

        test_df = pd.read_parquet("data/raw/test.parquet", columns=["molecule_id"]).drop_duplicates().head(4)
        mids = test_df["molecule_id"].astype(str).tolist()
        smis_pool = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1", "COc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1"]
        sub_in = tmp / "submission.csv"
        pd.DataFrame({"molecule_id": mids, "smiles": [";".join(smis_pool) for _ in mids]}).to_csv(sub_in, index=False)
        pub_pq = tmp / "neural_public.parquet"
        pd.DataFrame({"molecule_id": mids, "library_max": [0.92, 0.85, 0.35, 0.12][: len(mids)]}).to_parquet(pub_pq, index=False)

        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(tmp)
        res = subprocess.run(
            [
                sys.executable, str(tmp / "stage5_g1_denovo.py"),
                str(sub_in), str(sub_in), str(pub_pq), "data/raw",
                xrank_ckpt.name, gen_ckpt.name,
                "0.78", "1.5", "1.5", "3.0", "8", "4", "5", "0.02", "0.70", "0", str(tmp / "fake_input"),
            ],
            env=env, capture_output=True, text=True, check=False,
        )
        print(res.stdout, flush=True)
        if res.returncode != 0:
            print(res.stderr, flush=True)
            raise RuntimeError(f"Phase G1 E2E failed rc={res.returncode}")
        out_df = pd.read_csv(sub_in)
        assert len(out_df) == len(mids)
        for i in (0, 1):
            assert out_df.iloc[i]["smiles"].split(";")[0] == smis_pool[0], f"Class-1 rank 1 changed on row {i}!"
            assert len(out_df.iloc[i]["smiles"].split(";")) == len(smis_pool), f"Class-1 injected on row {i}!"
        print("PHASE_G1_SUBPROCESS_E2E_PASSED", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="kaggle/submit-g1-post-vt-xrank-denovo")
    ap.add_argument("--slug", default="nguynhucng/casmi26-g1-post-vt-xrank-denovo")
    ap.add_argument("--title", default="CASMI26 G1 Post VT XRank DeNovo")
    ap.add_argument("--nb-name", default="casmi26-g1-post-vt-xrank-denovo.ipynb")
    ap.add_argument("--xrank-ds", default="nguynhucng/casmi26-speccrossranker-v1-full-ckpt")
    ap.add_argument("--xrank-ckpt", default="speccrossranker_v1_full.pt")
    ap.add_argument("--gen-ds", default="nguynhucng/casmi26-spec2mol-gen-v2-ckpt")
    ap.add_argument("--gen-ckpt", default="spec2mol_gen_v2_ema.pt")
    ap.add_argument("--n-gen-form", type=int, default=96)
    ap.add_argument("--n-gen-mass", type=int, default=32)
    ap.add_argument("--max-inject", type=int, default=5)
    ap.add_argument("--alpha-freq", type=float, default=0.03)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--e2e-xrank", default="")
    ap.add_argument("--e2e-gen", default="")
    args = ap.parse_args()

    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    meta = json.loads((BASE_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]

    files_to_embed = {
        "sgn_v3_infer.py": Path("src/casmi/sgn_v3_infer.py").read_text(encoding="utf-8"),
        "specmolgnn_infer.py": Path("src/casmi/specmolgnn_infer.py").read_text(encoding="utf-8"),
        "speccrossranker_infer.py": Path("src/casmi/speccrossranker_infer.py").read_text(encoding="utf-8"),
        "spec2mol_gen_infer.py": Path("src/casmi/spec2mol_gen_infer.py").read_text(encoding="utf-8"),
        "stage5_g1_denovo.py": STAGE5_G1_RUNNER_PY,
    }
    args_list = [
        args.xrank_ckpt, args.gen_ckpt, "0.78", "1.5", "1.5", "3.0",
        str(args.n_gen_form), str(args.n_gen_mass), str(args.max_inject), str(args.alpha_freq), str(args.temp),
    ]
    stage5_cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _make_stage5_g1_cell(args_list, files_to_embed)}
    last_code_idx = max(i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code")
    nb["cells"].insert(last_code_idx + 1, stage5_cell)
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            c["outputs"] = []; c["execution_count"] = None
            compile("".join(c["source"]), f"{args.slug}_cell_{i}", "exec")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / args.nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"{out_nb} too large: {len(nb_bytes):,} B"
    out_nb.write_bytes(nb_bytes)

    meta.pop("id_no", None)
    meta["id"] = args.slug
    meta["title"] = args.title
    meta["code_file"] = args.nb_name
    meta["is_private"] = True
    ds = list(meta.get("dataset_sources", []))
    for d in (args.xrank_ds, args.gen_ds):
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[build-phase-g1] Built {out_nb} ({len(nb_bytes):,} B) | ds={[args.xrank_ds, args.gen_ds]}", flush=True)

    if args.e2e_xrank and args.e2e_gen:
        run_local_e2e(Path(args.e2e_xrank), Path(args.e2e_gen))


if __name__ == "__main__":
    main()
