"""Build Phase G2 Kaggle Submission:
  100% Intact `0.509` (Ranks 1, 2, 3 STRICTLY LOCKED — ZERO Stage-5 rerank risk!)
  + `VT`-Stratum (`notrestpos`: library_max < 0.825 & APEX did NOT change Rank 1)
    KV-Cached `Spec2MolGen-v2-EMA` Class-3 De-novo Insertion at Ranks 4..7!

Why Phase G2 fixes EVERY flaw of Phase G1 (0.347):
  1. ZERO Stage-5 reranking of `0.509`! Every single Rank 1, Rank 2, and Rank 3 of `0.509` (including
     all Class-1 library matches, APEX external matches, NPX, E180X, UNIQ, and VT's #1 virtual derivative!)
     is 100.000% UNTOUCHED!
  2. Reads denoised `effective_query_spectra.parquet` (fallback `test.parquet`).
  3. Runs ONLY on true non-C1, non-APEX Class-2/3 queries (`library_max < 0.825` from `frozen_candidate_evidence.parquet`
     AND `submission_pre_apex_extlib.csv` Rank 1 == `submission_pre_uniq.csv` Rank 1).
  4. Inserts Top-4 novel `±10 ppm` `Spec2MolGen-v2-EMA` de-novo structures (`128` consensus-formula + `64` mass-only = `192`
     KV-cached samples, scored by `SpecCrossRanker-v1-full + 0.03*log1p(freq)`) at **Ranks 4..7** (`fill_rank = 4`, shifting
     existing ranks 4..21 down to 8..25 — `5x` higher MRR per Class-3 hit than Rank 21 while preserving Ranks 1..3!).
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

STAGE5_G2_RUNNER_PY = r'''"""Isolated Stage-5 `0.509`-Safe Ranks 4..7 KV-Cached Spec2MolGen-v2-EMA Class-3 De-novo Inserter."""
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


def _load_specs(eff_pq: str, comp_dir: str, target_mids: set[str]) -> dict[str, list]:
    tp = eff_pq if (eff_pq and os.path.isfile(eff_pq)) else os.path.join(comp_dir, "test.parquet")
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
    print(f"[stage5-g2] Loaded spectra from {os.path.basename(tp)} for {len(spec_by_mol)}/{len(target_mids)} mols", flush=True)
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


def _smi_ik_form_mass(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "", "", 0.0
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14], rdMolDescriptors.CalcMolFormula(m), float(Descriptors.ExactMolWt(m))


def _consensus_formula(top_cands: list[str], target_mass: float) -> str:
    tol = max(0.015, target_mass * 20e-6)
    f_counts: Counter[str] = Counter()
    for smi in top_cands[:8]:
        _, form, em = _smi_ik_form_mass(smi)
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
    sub_in, sub_out, work_dir, comp_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    xrank_ckpt_name, gen_ckpt_name = sys.argv[5], sys.argv[6]
    lib_gate = float(sys.argv[7])
    insert_rank = int(sys.argv[8])  # 1-indexed, e.g. 4 -> Ranks 1, 2, 3 STRICTLY UNTOUCHED!
    max_inject = int(sys.argv[9])   # e.g. 4 -> fills Ranks 4..7
    n_gen_form, n_gen_mass = int(sys.argv[10]), int(sys.argv[11])
    alpha_freq, temp = float(sys.argv[12]), float(sys.argv[13])
    max_mols = int(sys.argv[14])
    search_root = sys.argv[15] if len(sys.argv) > 15 else "/kaggle/input"

    xhits = sorted(glob.glob(f"{search_root}/**/{xrank_ckpt_name}", recursive=True), key=len)
    ghits = sorted(glob.glob(f"{search_root}/**/{gen_ckpt_name}", recursive=True), key=len)
    assert xhits, f"Missing {xrank_ckpt_name}"
    assert ghits, f"Missing {gen_ckpt_name}"

    sub_df = pd.read_csv(sub_in)
    assert list(sub_df.columns) == ["molecule_id", "smiles"]
    sub_df["molecule_id"] = sub_df["molecule_id"].astype(str)

    # Exact Class-1 & APEX protection (identical to Cell 25 VT!)
    ev_pq = os.path.join(work_dir, "frozen_candidate_evidence.parquet")
    if not os.path.isfile(ev_pq):
        ev_pq = os.path.join(work_dir, "neural_public.parquet")
    mol_lib: dict[str, float] = {}
    if os.path.isfile(ev_pq):
        pdf = pd.read_parquet(ev_pq, columns=["molecule_id", "library_max"])
        pdf["molecule_id"] = pdf["molecule_id"].astype(str)
        mol_lib = pdf.groupby("molecule_id")["library_max"].max().fillna(0.0).to_dict()

    apex_changed: set[str] = set()
    pre_apex = os.path.join(work_dir, "submission_pre_apex_extlib.csv")
    pre_uniq = os.path.join(work_dir, "submission_pre_uniq.csv")
    if os.path.isfile(pre_apex):
        pa = dict(pd.read_csv(pre_apex, dtype=str, keep_default_na=False).values)
        cmp_df = pd.read_csv(pre_uniq, dtype=str, keep_default_na=False) if os.path.isfile(pre_uniq) else sub_df
        for m, x in zip(cmp_df["molecule_id"].astype(str), cmp_df["smiles"].astype(str)):
            if m in pa and pa[m].split(";")[0] != x.split(";")[0]:
                apex_changed.add(m)

    work_indices = list(range(min(len(sub_df), max_mols))) if max_mols > 0 else list(range(len(sub_df)))
    eligible_rows = []
    n_skip_lib = n_skip_apex = 0
    for i in work_indices:
        mid = str(sub_df.iloc[i]["molecule_id"])
        if float(mol_lib.get(mid, 0.0)) >= lib_gate:
            n_skip_lib += 1
            continue
        if mid in apex_changed:
            n_skip_apex += 1
            continue
        eligible_rows.append(i)

    print(f"[stage5-g2] Eligible C23 non-APEX mols: {len(eligible_rows)}/{len(work_indices)} (skip_lib={n_skip_lib}, skip_apex={n_skip_apex})", flush=True)
    if not eligible_rows:
        print(f"[stage5-g2] DONE dry={max_mols>0} | 0 eligible rows | {time.time()-t0:.1f}s", flush=True)
        return

    target_mids = {str(sub_df.iloc[i]["molecule_id"]) for i in eligible_rows}
    eff_pq = os.path.join(work_dir, "effective_query_spectra.parquet")
    spec_by_mol = _load_specs(eff_pq, comp_dir, target_mids)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _sx.load_speccrossranker_v1(xhits[0], dev)

    # 1. Encode eligible spectra once for conditioning + scoring
    tasks = []
    with torch.inference_mode():
        for i in eligible_rows:
            mid = str(sub_df.iloc[i]["molecule_id"])
            recs = spec_by_mol.get(mid)
            if not recs:
                continue
            cands = [s for s in str(sub_df.iloc[i]["smiles"]).split(";") if s][:25]
            tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
            zs, qs, fp_p, el17 = net.encode_spectra_with_cond(tpk, t_mt, t_ad, t_pl, t_sv)
            nm_med = float(np.median([r[3] for r in recs]))
            tasks.append({
                "row_i": i, "mid": mid, "ret_cands": cands, "nm": nm_med,
                "form": _consensus_formula(cands, nm_med),
                "zs": zs[0].cpu(), "qs": qs[0].cpu(), "fp": fp_p[0].cpu(), "el": el17[0].cpu(),
            })

    # 2. KV-cached Spec2MolGen-v2-EMA de-novo generation (batched 1 query x N_samples)
    gen = _gen.load_spec2mol_gen(ghits[0], dev)
    amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if dev.type == "cuda" else (lambda: torch.no_grad())
    per_task_raw: list[tuple[Counter[str], dict[str, str]]] = []
    novel_all_smis: set[str] = set()
    tg0 = time.time()

    for task in tasks:
        qs_t, fp_t, zs_t, el_t = task["qs"].unsqueeze(0).to(dev), task["fp"].unsqueeze(0).to(dev), task["zs"].unsqueeze(0).to(dev), task["el"].unsqueeze(0).to(dev)
        ms_t = torch.tensor([[task["nm"] / 1000.0]], dtype=torch.float32, device=dev)
        gen_smis: list[str] = []
        with torch.inference_mode(), amp_ctx():
            if n_gen_form > 0 and task["form"]:
                fv_t = torch.from_numpy(_gen.encode_formula_vec(task["form"], task["nm"])).unsqueeze(0).to(dev)
                gen_smis.extend(gen.sample_smiles_batch_kv(qs_t, fp_t, zs_t, el_t, fv_t, ms_t, n_samples=n_gen_form, max_new_tokens=115, temperature=temp, top_p=0.92)[0])
            n_m = n_gen_mass + (0 if task["form"] else n_gen_form)
            if n_m > 0:
                fv_z = torch.zeros((1, _gen.FORMULA_DIM), dtype=torch.float32, device=dev)
                gen_smis.extend(gen.sample_smiles_batch_kv(qs_t, fp_t, zs_t, el_t, fv_z, ms_t, n_samples=n_m, max_new_tokens=115, temperature=temp, top_p=0.92)[0])

        ret_iks = {_smi_ik_form_mass(s)[0] for s in task["ret_cands"]}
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

    # 3. Score ONLY novel de-novo candidates with SpecCrossRanker-v1-full + 0.03*log1p(freq)
    mol_z: dict[str, torch.Tensor] = {}
    mol_s: dict[str, torch.Tensor] = {}
    _encode_mol_batch(net, sorted(novel_all_smis), dev, mol_z, mol_s)

    new_smiles = sub_df["smiles"].astype(str).tolist()
    n_inj_rows = n_inj_mols = 0
    lock_prefix = max(1, insert_rank - 1)  # insert_rank=4 -> lock_prefix=3 (Ranks 1, 2, 3 STRICTLY UNTOUCHED!)

    with torch.inference_mode():
        for task, (ik_cnt, ik_smi) in zip(tasks, per_task_raw):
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
                head = ret_c[:lock_prefix]
                tail = ret_c[lock_prefix:]
                merged = (head + [t[2] for t in ranked_g] + tail)[:25]
                assert merged[: len(head)] == head, f"Prefix lock violated on {task['mid']}"
                new_smiles[task["row_i"]] = ";".join(merged)
                n_inj_rows += 1
                n_inj_mols += len(ranked_g)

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
        f"[stage5-g2] DONE dry={max_mols>0} dev={dev} | lock_ranks=1..{lock_prefix} insert_at={insert_rank}..{insert_rank+max_inject-1} "
        f"| tasks={len(tasks)} inj_rows={n_inj_rows} inj_mols={n_inj_mols} gen_s={time.time()-tg0:.1f}s total={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def _make_stage5_g2_cell(args_list: list[str], files_to_embed: dict[str, str]) -> list[str]:
    lines = [
        "# Stage-5 0.509-Safe (Ranks 1..3 LOCKED!) + VT-Stratum KV-Cached Spec2MolGen-v2-EMA Ranks 4..7 Insertion (Phase G2)",
        "import base64 as _b64_g2, os as _os_g2, shutil as _sh_g2, subprocess as _sp_g2, sys as _sys_g2, traceback as _tb_g2, zlib as _zl_g2",
        "from pathlib import Path as _P_g2",
        "_G2_ROOT = _P_g2('/kaggle/working')",
    ]
    for fname, content in files_to_embed.items():
        z = base64.b64encode(zlib.compress(content.encode("utf-8"), 9)).decode("ascii")
        lines.append(f"(_G2_ROOT / {fname!r}).write_text(_zl_g2.decompress(_b64_g2.b64decode({z!r})).decode())")
    lines.extend([
        "_g2_rerun = bool(_os_g2.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_g2_sub = str(_G2_ROOT / 'submission.csv')",
        "_g2_comp = str(globals().get('COMP', '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'))",
        "if not _os_g2.path.isdir(_g2_comp):",
        "    _g2_comp = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'",
        "_g2_env = dict(_os_g2.environ)",
        "_g2_env['PYTHONPATH'] = str(_G2_ROOT) + (':' + _g2_env['PYTHONPATH'] if _g2_env.get('PYTHONPATH') else '')",
        "try:",
        "    if _g2_rerun:",
        "        _sh_g2.copy2(_g2_sub, str(_G2_ROOT / 'submission_before_stage5_g2.csv'))",
        "    _g2_max = '0' if _g2_rerun else '8'",
        f"    _g2_cmd = [_sys_g2.executable, str(_G2_ROOT / 'stage5_g2_vt_denovo.py'), _g2_sub, _g2_sub, str(_G2_ROOT), _g2_comp, {', '.join(repr(a) for a in args_list)}, _g2_max, '/kaggle/input']",
        "    _g2_res = _sp_g2.run(_g2_cmd, env=_g2_env, check=False)",
        "    if _g2_res.returncode != 0:",
        "        raise RuntimeError(f'stage5_g2_vt_denovo.py failed rc={_g2_res.returncode}')",
        "except Exception:",
        "    _tb_g2.print_exc()",
        "    if not _g2_rerun:",
        "        raise",
        "    print('STAGE5 G2 FAILED in live rerun: keeping intact 0.509 submission', flush=True)",
    ])
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def run_local_e2e(xrank_ckpt: Path, gen_ckpt: Path) -> None:
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="phase_g2_e2e_"))
    try:
        for fn, src in (
            ("sgn_v3_infer.py", Path("src/casmi/sgn_v3_infer.py")),
            ("specmolgnn_infer.py", Path("src/casmi/specmolgnn_infer.py")),
            ("speccrossranker_infer.py", Path("src/casmi/speccrossranker_infer.py")),
            ("spec2mol_gen_infer.py", Path("src/casmi/spec2mol_gen_infer.py")),
        ):
            shutil.copy2(src, tmp / fn)
        (tmp / "stage5_g2_vt_denovo.py").write_text(STAGE5_G2_RUNNER_PY, encoding="utf-8")
        cdir = tmp / "fake_input" / "ckpts"
        cdir.mkdir(parents=True)
        shutil.copy2(xrank_ckpt, cdir / xrank_ckpt.name)
        shutil.copy2(gen_ckpt, cdir / gen_ckpt.name)

        tdf = pd.read_parquet("data/raw/test.parquet", columns=["molecule_id"]).drop_duplicates().head(4)
        mids = tdf["molecule_id"].astype(str).tolist()
        smis_pool = ["COc1ccc(C(=O)O)cc1", "COc1cccc(C(=O)O)c1", "COc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1", "Cc1ccc(O)cc1"]
        sub_in = tmp / "submission.csv"
        pd.DataFrame({"molecule_id": mids, "smiles": [";".join(smis_pool) for _ in mids]}).to_csv(sub_in, index=False)
        # Row 0: C1 (lib=0.92), Row 1: APEX changed rank 1, Rows 2-3: eligible C23!
        pd.DataFrame({"molecule_id": mids, "library_max": [0.92, 0.30, 0.25, 0.10]}).to_parquet(tmp / "frozen_candidate_evidence.parquet", index=False)
        pa_smis = [";".join(smis_pool), ";".join(smis_pool[::-1]), ";".join(smis_pool), ";".join(smis_pool)]
        pd.DataFrame({"molecule_id": mids, "smiles": pa_smis}).to_csv(tmp / "submission_pre_apex_extlib.csv", index=False)

        env = dict(**__import__("os").environ)
        env["PYTHONPATH"] = str(tmp)
        res = subprocess.run(
            [
                sys.executable, str(tmp / "stage5_g2_vt_denovo.py"),
                str(sub_in), str(sub_in), str(tmp), "data/raw",
                xrank_ckpt.name, gen_ckpt.name,
                "0.825", "4", "4", "8", "4", "0.03", "0.70", "0", str(tmp / "fake_input"),
            ],
            env=env, capture_output=True, text=True, check=False,
        )
        print(res.stdout, flush=True)
        if res.returncode != 0:
            print(res.stderr, flush=True)
            raise RuntimeError(f"Phase G2 E2E failed rc={res.returncode}")
        out_df = pd.read_csv(sub_in)
        assert out_df.iloc[0]["smiles"] == ";".join(smis_pool), "C1 row touched!"
        assert out_df.iloc[1]["smiles"] == ";".join(smis_pool), "APEX row touched!"
        for i in (2, 3):
            assert out_df.iloc[i]["smiles"].split(";")[:3] == smis_pool[:3], f"Ranks 1..3 changed on row {i}!"
        print("PHASE_G2_SUBPROCESS_E2E_PASSED", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="kaggle/submit-g2-0509-safe-vt-denovo")
    ap.add_argument("--slug", default="nguynhucng/casmi26-g2-0509-safe-vt-denovo")
    ap.add_argument("--title", default="CASMI26 G2 0509 Safe VT DeNovo")
    ap.add_argument("--nb-name", default="casmi26-g2-0509-safe-vt-denovo.ipynb")
    ap.add_argument("--xrank-ds", default="nguynhucng/casmi26-speccrossranker-v1-full-ckpt")
    ap.add_argument("--xrank-ckpt", default="speccrossranker_v1_full.pt")
    ap.add_argument("--gen-ds", default="nguynhucng/casmi26-spec2mol-gen-v2-ckpt")
    ap.add_argument("--gen-ckpt", default="spec2mol_gen_v2_ema.pt")
    ap.add_argument("--lib-gate", type=float, default=0.825)
    ap.add_argument("--insert-rank", type=int, default=4)
    ap.add_argument("--max-inject", type=int, default=4)
    ap.add_argument("--n-gen-form", type=int, default=128)
    ap.add_argument("--n-gen-mass", type=int, default=64)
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
        "stage5_g2_vt_denovo.py": STAGE5_G2_RUNNER_PY,
    }
    args_list = [
        args.xrank_ckpt, args.gen_ckpt, str(args.lib_gate), str(args.insert_rank), str(args.max_inject),
        str(args.n_gen_form), str(args.n_gen_mass), str(args.alpha_freq), str(args.temp),
    ]
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _make_stage5_g2_cell(args_list, files_to_embed)}
    last_code_idx = max(i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code")
    nb["cells"].insert(last_code_idx + 1, cell)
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
    print(f"[build-phase-g2] Built {out_nb} ({len(nb_bytes):,} B) | lock=1..{args.insert_rank-1} insert={args.insert_rank}..{args.insert_rank+args.max_inject-1}", flush=True)

    if args.e2e_xrank and args.e2e_gen:
        run_local_e2e(Path(args.e2e_xrank), Path(args.e2e_gen))


if __name__ == "__main__":
    main()
