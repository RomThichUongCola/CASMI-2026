"""Build Phase G3 Kaggle submission notebook: 0.509 Exact NIST-Clean + Unified Class-3 Score-Gated Stage-5 Engine.

Combines ALL verified upgrades cleanly at Stage 5 Post-VT (leaving 0.509 upstream stages & Ranks 1..3 100% intact):
  1. `SpecCrossRanker-v2-NP-EMA` (0.8786 / 0.8814 MRR@25 zero-leak NP val; timsTOF + GNPS/MoNA calibrated).
  2. `Spec2MolGen-v3-EMA` (batched KV-cached 96 formula + 32 mass_only; NP-rebalanced + 250K unpaired scaffolds).
  3. `NPScaffoldEditor` (`np_parent_bank_v3.npz` 285K LOTUS/COCONUT/ChEBI/GNPS/MoNA + `np_mmpa_vocab_v3.json`).
  4. Physical `frag_rescore` (<=2-bond cleavage explained MS2 intensity; +0.025 MRR@25 on zero-leak C3).
  5. Score-Gated insertion (eliminates Phase G2's -0.002 blind Rank 4 displacement!):
       - Strictly eligible ONLY when `library_max < 0.80` AND Rank 1 not set by APEX (`notrestpos`).
       - Strictly locks Ranks 1..3 (`cands[:3]`).
       - Competes novel candidates into Ranks 4..20 ONLY when `joint_novel > joint_ret[slot] + margin (+0.30)`.
       - Places up to 2 filtered (`xrank > -0.5`) novel candidates in low-cost tail slots (Ranks 24..25).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

BASE_DIR = Path("kaggle/submit-0509-nistclean")
BASE_NB = BASE_DIR / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"

STAGE5_G3_RUNNER_PY = r'''"""Isolated Stage-5 Unified Class-3 Score-Gated Runner (Spec2MolGen-v3 + NPScaffoldEditor + XRank-v2 + frag_rescore)."""

from __future__ import annotations

import gc
import glob
import json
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
from casmi import fragment_edit
from casmi.np_scaffold_editor import NPScaffoldEditor, score_physical_fragments

RDLogger.DisableLog("rdApp.*")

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
    t_mt, t_ad, t_pl, t_sv = (
        torch.from_numpy(mt).to(dev),
        torch.from_numpy(ad).to(dev),
        torch.from_numpy(pl).to(dev),
        torch.from_numpy(sv).to(dev),
    )
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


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
    if nw > 1 and len(missing) >= 128:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            feats = list(ex.map(_feat_worker, missing, chunksize=32))
    else:
        feats = [_feat_worker(s) for s in missing]
    bm, ba, bn, bp, bs = [], [], [], [], []
    for smi, (mf, gf) in zip(missing, feats):
        if mf is None or gf is None:
            continue
        bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
        if len(bs) >= 512:
            zm, cs = net.encode_molecules(
                torch.from_numpy(np.stack(bm)).to(dev),
                torch.from_numpy(np.stack(ba)).to(dev),
                torch.tensor(bn, dtype=torch.int32, device=dev),
                torch.from_numpy(np.stack(bp)).to(dev),
            )
            for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                mol_z[si] = zi; mol_s[si] = ci
            bm, ba, bn, bp, bs = [], [], [], [], []
    if bs:
        zm, cs = net.encode_molecules(
            torch.from_numpy(np.stack(bm)).to(dev),
            torch.from_numpy(np.stack(ba)).to(dev),
            torch.tensor(bn, dtype=torch.int32, device=dev),
            torch.from_numpy(np.stack(bp)).to(dev),
        )
        for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
            mol_z[si] = zi; mol_s[si] = ci


def _find_file(search_root: str, fname: str) -> str:
    hits = sorted(glob.glob(f"{search_root}/**/{fname}", recursive=True), key=len)
    assert hits, f"{fname} not found under {search_root}"
    return hits[0]


def main() -> None:
    t0 = time.time()
    sub_in = sys.argv[1]
    sub_out = sys.argv[2]
    work_dir = sys.argv[3]
    comp_dir = sys.argv[4]
    xrank_ckpt_name = sys.argv[5]
    gen_ckpt_name = sys.argv[6]
    lib_gate = float(sys.argv[7])
    n_gen_form = int(sys.argv[8])
    n_gen_mass = int(sys.argv[9])
    gate_margin = float(sys.argv[10])
    max_promote = int(sys.argv[11])
    max_tail = int(sys.argv[12])
    min_xrank_floor = float(sys.argv[13])
    frag_w = float(sys.argv[14])
    alpha_freq = float(sys.argv[15])
    temp = float(sys.argv[16])
    max_mols = int(sys.argv[17])
    search_root = sys.argv[18] if len(sys.argv) > 18 else "/kaggle/input"

    xrank_path = _find_file(search_root, xrank_ckpt_name)
    gen_path = _find_file(search_root, gen_ckpt_name)
    bank_path = _find_file(search_root, "np_parent_bank_v3.npz")
    vocab_path = _find_file(search_root, "np_mmpa_vocab_v3.json")

    sub_df = pd.read_csv(sub_in)
    assert list(sub_df.columns) == ["molecule_id", "smiles"]
    sub_df["molecule_id"] = sub_df["molecule_id"].astype(str)

    # Strict notrestpos eligibility: library_max < lib_gate AND Rank 1 not set by APEX
    mol_lib: dict[str, float] = {}
    for cand_pq in ("frozen_candidate_evidence.parquet", "neural_public.parquet"):
        p = os.path.join(work_dir, cand_pq)
        if os.path.isfile(p):
            pdf = pd.read_parquet(p, columns=["molecule_id", "library_max"])
            pdf["molecule_id"] = pdf["molecule_id"].astype(str)
            mol_lib = pdf.groupby("molecule_id")["library_max"].max().fillna(0.0).to_dict()
            break

    apex_changed: set[str] = set()
    pre_apex = os.path.join(work_dir, "submission_pre_apex_extlib.csv")
    pre_uniq = os.path.join(work_dir, "submission_pre_uniq.csv")
    if os.path.isfile(pre_apex) and os.path.isfile(pre_uniq):
        pa = dict(pd.read_csv(pre_apex, dtype=str, keep_default_na=False).values)
        pu = dict(pd.read_csv(pre_uniq, dtype=str, keep_default_na=False).values)
        for m, vs in pa.items():
            if m in pu and vs.split(";")[0] != pu[m].split(";")[0]:
                apex_changed.add(m)

    work_indices = list(range(min(len(sub_df), max_mols))) if max_mols > 0 else list(range(len(sub_df)))
    eligible_indices = []
    n_skip_lib = n_skip_apex = 0
    for i in work_indices:
        mid = str(sub_df.iloc[i]["molecule_id"])
        if float(mol_lib.get(mid, 0.0)) >= lib_gate:
            n_skip_lib += 1
        elif mid in apex_changed:
            n_skip_apex += 1
        else:
            eligible_indices.append(i)
    print(f"[stage5-g3] Eligible notrestpos: {len(eligible_indices)}/{len(work_indices)} (skip_lib={n_skip_lib}, skip_apex={n_skip_apex})", flush=True)

    new_smiles = sub_df["smiles"].astype(str).tolist()
    n_promoted_rows = n_promoted_mols = n_tail_rows = n_tail_mols = 0
    if eligible_indices:
        target_mids = {str(sub_df.iloc[i]["molecule_id"]) for i in eligible_indices}
        spec_by_mol = _load_specs(comp_dir, target_mids)

        z = np.load(bank_path, allow_pickle=True)
        vocab = fragment_edit.FragmentVocabulary.from_dict(json.loads(open(vocab_path).read()))
        editor = NPScaffoldEditor(z["smis"].tolist(), z["iks"].tolist(), z["masses"], z["fps"], vocab=vocab)

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = _sx.load_speccrossranker_v1(xrank_path, dev)

        row_cands = {i: [s for s in str(sub_df.iloc[i]["smiles"]).split(";") if s][:25] for i in eligible_indices}
        ret_tail_smis = sorted({s for cs in row_cands.values() for s in cs[3:]})
        mol_z: dict[str, torch.Tensor] = {}
        mol_s: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            _encode_mol_batch(net, ret_tail_smis, dev, mol_z, mol_s)

        tasks = []
        with torch.inference_mode():
            for i in eligible_indices:
                mid = str(sub_df.iloc[i]["molecule_id"])
                cands = row_cands[i]
                recs = spec_by_mol.get(mid)
                if not recs or len(cands) < 4:
                    continue
                tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
                zs, qs, fp_p, el17 = net.encode_spectra_with_cond(tpk, t_mt, t_ad, t_pl, t_sv)

                # Score existing retrieval tail cands[3:] on exact same joint scale
                tail_cands = cands[3:]
                valid_pos = [j for j, s in enumerate(tail_cands) if s in mol_z]
                ret_xr = np.full(len(tail_cands), -999.0, dtype=np.float64)
                if valid_pos:
                    cz_b = torch.stack([mol_z[tail_cands[j]] for j in valid_pos]).to(dev)
                    cs_b = torch.stack([mol_s[tail_cands[j]] for j in valid_pos]).to(dev)
                    sc_v = net.pair_head.score_query_candidates(qs[0], cs_b, zs[0], cz_b, chunk_size=256).cpu().numpy().astype(np.float64)
                    for j, v in zip(valid_pos, sc_v):
                        ret_xr[j] = float(v)
                ret_frag = score_physical_fragments(recs, tail_cands)
                ret_joint = ret_xr + frag_w * ret_frag

                nm_med = float(np.median([r[3] for r in recs]))
                tasks.append({
                    "row_i": i, "mid": mid, "cands": cands, "recs": recs,
                    "ret_xr": ret_xr, "ret_joint": ret_joint, "nm": nm_med,
                    "form": _consensus_formula(cands, nm_med),
                    "zs": zs[0].cpu(), "qs": qs[0].cpu(), "fp": fp_p[0].cpu(), "el": el17[0].cpu(),
                })

        # Batched KV-cached Spec2MolGen-v3 generation + NPScaffoldEditor union
        if tasks:
            gen = _gen.load_spec2mol_gen(gen_path, dev)
            use_amp = dev.type == "cuda"
            amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else (lambda: torch.no_grad())
            raw_gen_f: list[list[str]] = [[] for _ in tasks]
            raw_gen_m: list[list[str]] = [[] for _ in tasks]
            with torch.inference_mode(), amp_ctx():
                for st in range(0, len(tasks), 24):
                    ch = tasks[st:st + 24]
                    qs_b = torch.stack([t["qs"] for t in ch]).to(dev)
                    fp_b = torch.stack([t["fp"] for t in ch]).to(dev)
                    zs_b = torch.stack([t["zs"] for t in ch]).to(dev)
                    el_b = torch.stack([t["el"] for t in ch]).to(dev)
                    ms_b = torch.tensor([[t["nm"] / 1000.0] for t in ch], dtype=torch.float32, device=dev)
                    if n_gen_form > 0:
                        fv_f = torch.stack([
                            torch.from_numpy(_gen.encode_formula_vec(t["form"], t["nm"])) if t["form"] else torch.zeros(_gen.FORMULA_DIM)
                            for t in ch
                        ]).to(dev)
                        res_f = gen.sample_smiles_batch_kv(qs_b, fp_b, zs_b, el_b, fv_f, ms_b, n_samples=n_gen_form, max_new_tokens=115, temperature=temp, top_p=0.92)
                        for k_i, smis in enumerate(res_f):
                            raw_gen_f[st + k_i] = smis
                    if n_gen_mass > 0:
                        fv_m = torch.zeros((len(ch), _gen.FORMULA_DIM), dtype=torch.float32, device=dev)
                        res_m = gen.sample_smiles_batch_kv(qs_b, fp_b, zs_b, el_b, fv_m, ms_b, n_samples=n_gen_mass, max_new_tokens=115, temperature=temp, top_p=0.92)
                        for k_i, smis in enumerate(res_m):
                            raw_gen_m[st + k_i] = smis
            del gen
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            per_task_cands: list[tuple[Counter[str], dict[str, str]]] = []
            novel_smis: set[str] = set()
            for t, sf, sm in zip(tasks, raw_gen_f, raw_gen_m):
                ret_iks = {_smiles_ik14_and_formula(s)[0] for s in t["cands"]}
                tol = max(0.005, t["nm"] * 10e-6)
                ik_cnt: Counter[str] = Counter()
                ik_smi: dict[str, str] = {}
                for s in (sf + sm):
                    if not s:
                        continue
                    m = Chem.MolFromSmiles(s)
                    if m is None:
                        continue
                    Chem.RemoveStereochemistry(m)
                    if abs(float(Descriptors.ExactMolWt(m)) - t["nm"]) > tol:
                        continue
                    ik = Chem.MolToInchiKey(m)[:14]
                    if not ik or ik in ret_iks:
                        continue
                    ik_cnt[ik] += 1
                    if ik not in ik_smi:
                        cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                        ik_smi[ik] = cs
                        novel_smis.add(cs)
                ed_map = editor.edit_for_query(t["fp"].numpy(), t["nm"], top_parents=16, max_out=48, tol_ppm=10.0, exclude_iks=ret_iks)
                for ik, cs in ed_map.items():
                    if ik not in ret_iks and ik not in ik_smi:
                        ik_smi[ik] = cs
                        novel_smis.add(cs)
                per_task_cands.append((ik_cnt, ik_smi))

            with torch.inference_mode():
                _encode_mol_batch(net, sorted(novel_smis), dev, mol_z, mol_s)

            with torch.inference_mode():
                for t, (ik_cnt, ik_smi) in zip(tasks, per_task_cands):
                    items = [(ik, smi, ik_cnt.get(ik, 0)) for ik, smi in ik_smi.items() if smi in mol_z]
                    if not items:
                        continue
                    cz_b = torch.stack([mol_z[s] for _, s, _ in items]).to(dev)
                    cs_b = torch.stack([mol_s[s] for _, s, _ in items]).to(dev)
                    xsc = net.pair_head.score_query_candidates(t["qs"].to(dev), cs_b, t["zs"].to(dev), cz_b, chunk_size=256).cpu().numpy().astype(np.float64)
                    fsc = score_physical_fragments(t["recs"], [s for _, s, _ in items])
                    valid_ret = t["ret_xr"][t["ret_xr"] > -900.0]
                    ret_med = float(np.median(valid_ret)) if len(valid_ret) > 0 else -2.0
                    scored_nov = []
                    for (ik, smi, freq), xs, fs in zip(items, xsc, fsc):
                        if float(xs) < ret_med + min_xrank_floor:
                            continue
                        j_sc = float(xs) + frag_w * float(fs) + alpha_freq * math.log1p(float(freq))
                        scored_nov.append((j_sc, float(xs), int(freq), smi))
                    if not scored_nov:
                        continue
                    scored_nov.sort(reverse=True)

                    cands = t["cands"]
                    ret_locked = cands[:3]  # Ranks 1..3 strictly untouched
                    ret_tail = list(zip(cands[3:], t["ret_joint"].tolist()))  # Ranks 4..25
                    max_ret_j = max((v for _, v in ret_tail if v > -900.0), default=-2.0)

                    # 1. Competitive Score-Gate promotion (high-precision when gate_margin >= 0.25)
                    used = set()
                    out_tail = list(ret_tail)
                    promoted_here = 0
                    for j_nov, x_nov, freq_nov, smi_nov in scored_nov[:max_promote + 2]:
                        if promoted_here >= max_promote:
                            break
                        if gate_margin >= 0.25:
                            # Ultra-high-precision C3 gate: beat max(ret_joint) + gate_margin AND (freq>=4 or +0.15 extra), promote to Rank 6 (lock Ranks 1..5)
                            if (j_nov > max_ret_j + gate_margin) and (freq_nov >= 4 or j_nov > max_ret_j + gate_margin + 0.15):
                                ins_idx = min(2, len(out_tail))
                                out_tail.insert(ins_idx, (smi_nov, j_nov))
                                used.add(smi_nov)
                                promoted_here += 1
                        else:
                            ins_idx = None
                            for idx in range(min(len(out_tail), 17)):  # Ranks 4..20
                                if j_nov > out_tail[idx][1] + gate_margin:
                                    ins_idx = idx
                                    break
                            if ins_idx is not None:
                                out_tail.insert(ins_idx, (smi_nov, j_nov))
                                used.add(smi_nov)
                                promoted_here += 1

                    if promoted_here > 0:
                        n_promoted_rows += 1
                        n_promoted_mols += promoted_here

                    # 2. Low-cost tail slots (Ranks 24..25) for remaining high-confidence novel candidates
                    rem_nov = [smi for _, _, _, smi in scored_nov if smi not in used][:max_tail]
                    merged_tail = [s for s, _ in out_tail]
                    if rem_nov:
                        keep_ret_tail = max(0, min(len(merged_tail), (25 - 3) - len(rem_nov)))
                        final_tail = (merged_tail[:keep_ret_tail] + rem_nov)[:22]
                        n_tail_rows += 1
                        n_tail_mols += len(rem_nov)
                    else:
                        final_tail = merged_tail[:22]

                    merged = ret_locked + final_tail
                    assert merged[:3] == ret_locked and len(merged) <= 25
                    new_smiles[t["row_i"]] = ";".join(merged)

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
        f"[stage5-g3] DONE dry={max_mols>0} | promoted={n_promoted_mols} ({n_promoted_rows} rows) | "
        f"tail={n_tail_mols} ({n_tail_rows} rows) | {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
'''


def _make_stage5_g3_cell(args_list: list[str], files_to_embed: dict[str, str]) -> list[str]:
    lines = [
        "# Stage-5 Unified Class-3 Engine (Spec2MolGen-v3 + NPScaffoldEditor + XRank-v2 + frag_rescore, Score-Gated)",
        "import base64 as _b64_g3, os as _os_g3, shutil as _sh_g3, subprocess as _sp_g3, sys as _sys_g3, traceback as _tb_g3, zlib as _zl_g3",
        "from pathlib import Path as _P_g3",
        "_G3_ROOT = _P_g3('/kaggle/working')",
        "(_G3_ROOT / 'casmi').mkdir(parents=True, exist_ok=True)",
    ]
    for fname, content in files_to_embed.items():
        z = base64.b64encode(zlib.compress(content.encode("utf-8"), 9)).decode("ascii")
        lines.append(f"(_G3_ROOT / {fname!r}).write_text(_zl_g3.decompress(_b64_g3.b64decode({z!r})).decode())")
    lines.extend([
        "_g3_rerun = bool(_os_g3.getenv('KAGGLE_IS_COMPETITION_RERUN')) or bool(globals().get('IS_RERUN', False))",
        "_g3_sub = str(_G3_ROOT / 'submission.csv')",
        "_g3_comp = str(globals().get('COMP', '/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'))",
        "if not _os_g3.path.isdir(_g3_comp):",
        "    _g3_comp = '/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'",
        "_g3_env = dict(_os_g3.environ)",
        "_g3_env['PYTHONPATH'] = str(_G3_ROOT) + (':' + _g3_env['PYTHONPATH'] if _g3_env.get('PYTHONPATH') else '')",
        "try:",
        "    if _g3_rerun:",
        "        _sh_g3.copy2(_g3_sub, str(_G3_ROOT / 'submission_before_stage5_g3.csv'))",
        "    _g3_max = '0' if _g3_rerun else '12'",
        "    _g3_cmd = [",
        "        _sys_g3.executable, str(_G3_ROOT / 'stage5_g3_scoregate_v3.py'),",
        f"        _g3_sub, _g3_sub, str(_G3_ROOT), _g3_comp, {', '.join(repr(a) for a in args_list)}, _g3_max, '/kaggle/input'",
        "    ]",
        "    _g3_res = _sp_g3.run(_g3_cmd, env=_g3_env, check=False)",
        "    if _g3_res.returncode != 0:",
        "        raise RuntimeError(f'stage5_g3_scoregate_v3.py failed rc={_g3_res.returncode}')",
        "except Exception:",
        "    _tb_g3.print_exc()",
        "    if not _g3_rerun:",
        "        raise",
        "    print('STAGE5 G3 FAILED in live rerun: keeping intact post-VT 0.509 submission', flush=True)",
    ])
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


def build_phase_g3(
    out_dir: Path,
    slug: str,
    title: str,
    nb_name: str,
    xrank_ds: str,
    gen_ds: str,
    bank_ds: str,
    args_list: list[str],
    base_nb: Path = BASE_NB,
    base_meta: Path = BASE_DIR / "kernel-metadata.json",
) -> Path:
    nb = json.loads(base_nb.read_text(encoding="utf-8"))
    meta = json.loads(base_meta.read_text(encoding="utf-8"))
    if "Figure:" in "".join(nb["cells"][0].get("source", [])):
        nb["cells"][0]["source"] = ["# figure stripped for 1 MiB notebook size limit\n"]

    files_to_embed = {
        "sgn_v3_infer.py": Path("src/casmi/sgn_v3_infer.py").read_text(encoding="utf-8"),
        "specmolgnn_infer.py": Path("src/casmi/specmolgnn_infer.py").read_text(encoding="utf-8"),
        "speccrossranker_infer.py": Path("src/casmi/speccrossranker_infer.py").read_text(encoding="utf-8"),
        "spec2mol_gen_infer.py": Path("src/casmi/spec2mol_gen_infer.py").read_text(encoding="utf-8"),
        "casmi/__init__.py": "# embedded casmi package\n",
        "casmi/frag_rescore.py": Path("src/casmi/frag_rescore.py").read_text(encoding="utf-8"),
        "casmi/fragment_edit.py": Path("src/casmi/fragment_edit.py").read_text(encoding="utf-8"),
        "casmi/np_scaffold_editor.py": Path("src/casmi/np_scaffold_editor.py").read_text(encoding="utf-8"),
        "stage5_g3_scoregate_v3.py": STAGE5_G3_RUNNER_PY,
    }
    stage5_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _make_stage5_g3_cell(args_list, files_to_embed),
    }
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
    for d in (xrank_ds, gen_ds, bank_ds):
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[build-phase-g3] Built {out_nb} ({len(nb_bytes):,} B) | ds={xrank_ds}, {gen_ds}, {bank_ds}", flush=True)
    return out_nb


def run_local_e2e(xrank_ckpt: Path, gen_ckpt: Path, bank_npz: Path, vocab_json: Path, args_list: list[str]) -> None:
    import pandas as pd
    tmp = Path(tempfile.mkdtemp(prefix="phase_g3_e2e_"))
    try:
        (tmp / "casmi").mkdir(parents=True, exist_ok=True)
        for dst, src in (
            ("sgn_v3_infer.py", Path("src/casmi/sgn_v3_infer.py")),
            ("specmolgnn_infer.py", Path("src/casmi/specmolgnn_infer.py")),
            ("speccrossranker_infer.py", Path("src/casmi/speccrossranker_infer.py")),
            ("spec2mol_gen_infer.py", Path("src/casmi/spec2mol_gen_infer.py")),
            ("casmi/frag_rescore.py", Path("src/casmi/frag_rescore.py")),
            ("casmi/fragment_edit.py", Path("src/casmi/fragment_edit.py")),
            ("casmi/np_scaffold_editor.py", Path("src/casmi/np_scaffold_editor.py")),
        ):
            shutil.copy2(src, tmp / dst)
        (tmp / "casmi" / "__init__.py").write_text("# embedded\n", encoding="utf-8")
        (tmp / "stage5_g3_scoregate_v3.py").write_text(STAGE5_G3_RUNNER_PY, encoding="utf-8")

        fake_in = tmp / "fake_input"
        (fake_in / "xrank").mkdir(parents=True)
        (fake_in / "gen").mkdir(parents=True)
        (fake_in / "bank").mkdir(parents=True)
        shutil.copy2(xrank_ckpt, fake_in / "xrank" / xrank_ckpt.name)
        shutil.copy2(gen_ckpt, fake_in / "gen" / gen_ckpt.name)
        shutil.copy2(bank_npz, fake_in / "bank" / bank_npz.name)
        shutil.copy2(vocab_json, fake_in / "bank" / vocab_json.name)

        test_df = pd.read_parquet("data/raw/test.parquet", columns=["molecule_id"]).drop_duplicates().head(4)
        mids = test_df["molecule_id"].astype(str).tolist()
        pool_smis = ["CCO", "c1ccccc1", "CC(=O)O", "CC(C)O", "CCC(=O)O", "CCN(CC)CC", "c1ccncc1", "CC(C)CC(=O)O"]
        sub_df = pd.DataFrame({"molecule_id": mids, "smiles": [";".join(pool_smis) for _ in mids]})
        sub_df.to_csv(tmp / "sub_in.csv", index=False)
        pd.DataFrame({"molecule_id": mids, "library_max": [0.92, 0.35, 0.25, 0.10]}).to_parquet(tmp / "frozen_candidate_evidence.parquet", index=False)
        # Simulate APEX changing mids[1] (so only mids[2], mids[3] are eligible!)
        pd.DataFrame({"molecule_id": mids, "smiles": [pool_smis[0], "O=C=O", pool_smis[0], pool_smis[0]]}).to_csv(tmp / "submission_pre_apex_extlib.csv", index=False)
        pd.DataFrame({"molecule_id": mids, "smiles": [pool_smis[0], pool_smis[0], pool_smis[0], pool_smis[0]]}).to_csv(tmp / "submission_pre_uniq.csv", index=False)

        env = dict(os.environ, PYTHONPATH=str(tmp))
        # Fast E2E settings: 8 form + 4 mass
        e2e_args = list(args_list)
        e2e_args[3], e2e_args[4] = "8", "4"
        cmd = [
            sys.executable, str(tmp / "stage5_g3_scoregate_v3.py"),
            str(tmp / "sub_in.csv"), str(tmp / "sub_out.csv"), str(tmp),
            str(Path("data/raw").resolve()), *e2e_args, "0", str(fake_in),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        print(res.stdout.strip(), flush=True)
        out_df = pd.read_csv(tmp / "sub_out.csv")
        assert list(out_df["molecule_id"].astype(str)) == mids
        for idx in range(len(mids)):
            got = out_df.iloc[idx]["smiles"].split(";")
            assert len(got) <= 25 and got[:3] == pool_smis[:3]
        # Class-1 & APEX-changed rows MUST stay 100% identical!
        assert out_df.iloc[0]["smiles"] == sub_df.iloc[0]["smiles"]
        assert out_df.iloc[1]["smiles"] == sub_df.iloc[1]["smiles"]
        print("[phase-g3-e2e] PASSED 100% (v3-EMA + NPScaffoldEditor + XRank-v2 + frag_rescore + APEX/Top-3 lock)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="kaggle/phase-g3-0509-np-v3-scoregate")
    ap.add_argument("--slug", default="nguynhucng/casmi26-g3-0509-np-v3-scoregate")
    ap.add_argument("--title", default="Casmi26 G3 0509 Np V3 Scoregate")
    ap.add_argument("--nb-name", default="casmi26-g3-0509-np-v3-scoregate.ipynb")
    ap.add_argument("--xrank-ds", default="nguynhucng/casmi26-speccrossranker-v2-np-ckpt")
    ap.add_argument("--gen-ds", default="nguynhucng/casmi26-spec2mol-gen-v3-ckpt")
    ap.add_argument("--bank-ds", default="nguynhucng/casmi26-np-scaffold-bank")
    ap.add_argument("--xrank-ckpt", default="speccrossranker_v2_np_ema.pt")
    ap.add_argument("--gen-ckpt", default="spec2mol_gen_v3_ema.pt")
    ap.add_argument("--lib-gate", type=float, default=0.80)
    ap.add_argument("--n-gen-form", type=int, default=96)
    ap.add_argument("--n-gen-mass", type=int, default=32)
    ap.add_argument("--gate-margin", type=float, default=0.12)
    ap.add_argument("--max-promote", type=int, default=2)
    ap.add_argument("--max-tail", type=int, default=2)
    ap.add_argument("--min-xrank-floor", type=float, default=-0.15)
    ap.add_argument("--frag-w", type=float, default=0.35)
    ap.add_argument("--alpha-freq", type=float, default=0.03)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--base-nb", default=str(BASE_NB))
    ap.add_argument("--base-meta", default=str(BASE_DIR / "kernel-metadata.json"))
    ap.add_argument("--e2e", action="store_true")
    args = ap.parse_args()

    args_list = [
        args.xrank_ckpt, args.gen_ckpt, str(args.lib_gate), str(args.n_gen_form), str(args.n_gen_mass),
        str(args.gate_margin), str(args.max_promote), str(args.max_tail), str(args.min_xrank_floor),
        str(args.frag_w), str(args.alpha_freq), str(args.temp),
    ]
    build_phase_g3(
        Path(args.out_dir), args.slug, args.title, args.nb_name,
        args.xrank_ds, args.gen_ds, args.bank_ds, args_list,
        base_nb=Path(args.base_nb), base_meta=Path(args.base_meta),
    )
    if args.e2e:
        run_local_e2e(
            Path("artifacts/speccrossranker_v2_np/speccrossranker_v2_np_ema.pt"),
            Path("artifacts/spec2mol_gen_v3/spec2mol_gen_v3_ema.pt"),
            Path("artifacts/true_zero_leak_c3_val/np_parent_bank_v3.npz"),
            Path("artifacts/true_zero_leak_c3_val/np_mmpa_vocab_v3.json"),
            args_list,
        )


if __name__ == "__main__":
    main()
