"""Stage-5 Class-3 De-novo Tail Injection & Calibration Benchmark (Master 3-Class Val, 100% Leak-Free).

Evaluates whether injecting `Spec2MolGen` de-novo candidates into Stage-5 Post-VT Top-25 is strictly
net-positive across ALL 3 CASMI-2026 classes simultaneously:
  - C1 (Class 1, library_max >= 0.78): ZERO injection + Rank-1 lock -> strictly 0.0000 regression.
  - C2 (Class 2, strict fold0, true molecule IN retrieval pool): measures any collateral damage when
    de-novo candidates compete against or replace tail slots in the Top-25.
  - C3_true_denovo (Class 3, strict unseen Murcko scaffolds, true key REMOVED from candidate pool ->
    retrieval baseline MRR@25 = 0.0000!): measures REAL end-to-end de-novo MRR@25 gain!

Tests calibrated ranking & injection strategies:
  1. `tail_k{3,5}_freq`       : append top-K unique de-novo candidates (by sampling freq) at ranks 25-K+1..25
  2. `tail_k{3,5}_blend`      : append top-K de-novo candidates (by calibrated `xrank + alpha*log_freq`) at tail
  3. `score_gate_r{1,3,5,10}` : allow de-novo candidates to compete competitively at rank >= min_rank
     ONLY when `s_denovo_cal > s_ret[r] + margin` (keeps Class 2 top-ranks intact while promoting genuine
     Class-3 hits to Rank 1-5 when retrieval isomers score poorly!)
  4. `conf_gate_tail`         : only inject when max retrieval `xrank` score < confidence threshold `tau`.

Runs cleanly on Colab L4 / TPU V5E1 (fast N=192 sampling) or local CPU (`--n-queries 16 --n-samples 32` smoke).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    import torch_tpu  # noqa: F401
except Exception:
    pass

from casmi.spec2mol_gen import FORMULA_DIM, Spec2MolGenV1, encode_formula_vec
from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import expand_graph_v1_torch, featurize_graph_v1


def _parse_ce(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float, np.floating, np.integer)):
        fv = float(v)
        return fv if np.isfinite(fv) and fv > 0.0 else None
    arr = np.asarray(v, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(arr.mean()) if len(arr) > 0 else None


def _build_isomer_cands(
    rng: np.random.Generator,
    qm: float,
    qf: str,
    truth_smi: str,
    truth_ik14: str,
    st_masses: np.ndarray,
    st_keys: np.ndarray,
    st_smis: np.ndarray,
    st_forms: np.ndarray,
    max_cands: int = 50,
) -> tuple[list[str], int] | None:
    tol = qm * 15e-6
    lo = int(np.searchsorted(st_masses, qm - tol, side="left"))
    hi = int(np.searchsorted(st_masses, qm + tol, side="right"))
    pool = [i for i in range(lo, hi) if st_keys[i] != truth_ik14 and st_forms[i] == qf]
    if len(pool) < 9:
        pool = [i for i in range(lo, hi) if st_keys[i] != truth_ik14]
    if len(pool) < 9:
        return None
    if len(pool) > max_cands - 1:
        pool = rng.choice(pool, size=max_cands - 1, replace=False).tolist()
    cands = [truth_smi] + [st_smis[i] for i in pool]
    idx = np.arange(len(cands))
    rng.shuffle(idx)
    cands = [cands[i] for i in idx]
    t_pos = int(np.flatnonzero(idx == 0)[0])
    return cands, t_pos


def inject_denovo_candidates(
    ret_smis: list[str],
    ret_iks: list[str],
    ret_xscores: np.ndarray,
    gen_cands: list[dict[str, Any]],
    *,
    is_c1: bool,
    mode: str = "score_gate",
    max_inject: int = 5,
    min_rank: int = 1,
    alpha_freq: float = 0.08,
    score_margin: float = 0.0,
    ret_conf_gate: float = 999.0,
    k_total: int = 25,
) -> tuple[list[str], list[str]]:
    """Pure, deterministic Stage-5 de-novo injection into a post-VT Top-25 ranked list.

    Parameters
    ----------
    ret_smis, ret_iks : ranked retrieval SMILES & inchikey14 (already Stage-5 RRF reranked, len <= 25).
    ret_xscores       : SpecCrossRanker scores aligned with `ret_smis`.
    gen_cands         : list of dicts `{smi, ik14, freq, xscore}` (already RDKit-valid & ±10 ppm filtered).
    is_c1             : if True, NEVER inject (Class-1 safety invariant).
    mode              :
        - `tail`       : always place top `max_inject` novel de-novo candidates at the tail slots
                         (displacing lowest-ranked retrieval candidates if `len == k_total`).
        - `score_gate` : score de-novo candidates with `s_cal = xscore + alpha_freq * log1p(freq) - score_margin`
                         and competitively merge into ranks `>= min_rank` (1-indexed), capped at `max_inject`
                         injected items total and preserving relative order of kept retrieval candidates.
    """
    if is_c1 or not gen_cands or max_inject <= 0:
        return ret_smis[:k_total], ret_iks[:k_total]

    finite_ret = ret_xscores[np.isfinite(ret_xscores)] if len(ret_xscores) > 0 else np.array([], dtype=np.float64)
    max_ret = float(finite_ret.max()) if len(finite_ret) > 0 else -1e9
    if max_ret >= ret_conf_gate:
        return ret_smis[:k_total], ret_iks[:k_total]

    ret_ik_set = set(ret_iks[:k_total])
    novel = []
    seen_g: set[str] = set()
    for g in gen_cands:
        ik = g["ik14"]
        if not ik or ik in ret_ik_set or ik in seen_g:
            continue
        seen_g.add(ik)
        s_cal = float(g["xscore"]) + alpha_freq * math.log1p(float(g["freq"])) - score_margin
        novel.append((s_cal, float(g["freq"]), g["smi"], ik))

    if not novel:
        return ret_smis[:k_total], ret_iks[:k_total]

    if mode == "tail":
        novel.sort(key=lambda t: (t[0], t[1]), reverse=True)
        chosen = novel[:max_inject]
        keep_ret = max(0, min(len(ret_smis), k_total - len(chosen)))
        out_smis = list(ret_smis[:keep_ret]) + [t[2] for t in chosen]
        out_iks = list(ret_iks[:keep_ret]) + [t[3] for t in chosen]
        return out_smis[:k_total], out_iks[:k_total]

    if mode == "score_gate":
        novel.sort(key=lambda t: (t[0], t[1]), reverse=True)
        chosen = novel[:max_inject]
        lock_n = max(0, min(len(ret_smis), min_rank - 1))
        out_smis = list(ret_smis[:lock_n])
        out_iks = list(ret_iks[:lock_n])

        # Competitively merge retrieval[lock_n:] and chosen de-novo candidates by score
        # while strictly preserving original order among retrieval candidates via monotonic ceiling.
        ret_tail_items = []
        for idx in range(lock_n, min(len(ret_smis), k_total)):
            sc = float(ret_xscores[idx]) if idx < len(ret_xscores) and np.isfinite(ret_xscores[idx]) else -1e9
            ret_tail_items.append((sc, 1, idx, ret_smis[idx], ret_iks[idx]))
        # Enforce non-increasing effective score on retrieval tail so RRF ordering among retrieval items is never disturbed
        eff_ret = []
        running_min = float("inf")
        for sc, kind, idx, smi, ik in ret_tail_items:
            eff_sc = min(running_min, sc)
            running_min = eff_sc
            eff_ret.append((eff_sc, kind, idx, smi, ik))

        ri = gi = 0
        while len(out_smis) < k_total and (ri < len(eff_ret) or gi < len(chosen)):
            if ri >= len(eff_ret):
                out_smis.append(chosen[gi][2]); out_iks.append(chosen[gi][3]); gi += 1
            elif gi >= len(chosen):
                out_smis.append(eff_ret[ri][3]); out_iks.append(eff_ret[ri][4]); ri += 1
            elif chosen[gi][0] > eff_ret[ri][0]:
                out_smis.append(chosen[gi][2]); out_iks.append(chosen[gi][3]); gi += 1
            else:
                out_smis.append(eff_ret[ri][3]); out_iks.append(eff_ret[ri][4]); ri += 1
        return out_smis[:k_total], out_iks[:k_total]

    raise ValueError(f"Unknown injection mode: {mode}")


def _eval_ik_lists(true_iks: list[str], ranked_iks: list[list[str]]) -> dict[str, float]:
    n = max(1, len(true_iks))
    mrr = top1 = top5 = rec25 = 0.0
    for tik, rlist in zip(true_iks, ranked_iks):
        if tik in rlist[:25]:
            rank = rlist[:25].index(tik) + 1
            mrr += 1.0 / rank
            rec25 += 1.0
            if rank == 1:
                top1 += 1.0
            if rank <= 5:
                top5 += 1.0
    return {
        "n": len(true_iks),
        "mrr25": round(mrr / n, 5),
        "top1": round(top1 / n, 4),
        "top5": round(top5 / n, 4),
        "rec25": round(rec25 / n, 4),
    }


def run_unit_selftest() -> None:
    """Fast deterministic unit test verifying Class-1 lock, tail injection, and score-gated competitive insertion."""
    ret_smis = [f"RET_{i}" for i in range(25)]
    ret_iks = [f"IK_RET_{i:02d}" for i in range(25)]
    ret_sc = np.linspace(5.0, 1.0, 25)
    gen = [
        {"smi": "GEN_A", "ik14": "IK_GEN_A", "freq": 10, "xscore": 5.5},
        {"smi": "GEN_B", "ik14": "IK_GEN_B", "freq": 5, "xscore": 2.5},
        {"smi": "GEN_DUP", "ik14": "IK_RET_00", "freq": 20, "xscore": 9.0},  # duplicate must be ignored
    ]
    # 1. Class-1 lock: ZERO change
    s_c1, k_c1 = inject_denovo_candidates(ret_smis, ret_iks, ret_sc, gen, is_c1=True, mode="score_gate")
    assert k_c1 == ret_iks, "Class-1 safety violated!"

    # 2. Tail mode: places GEN_A, GEN_B at positions 23, 24 without touching 0..22
    s_t, k_t = inject_denovo_candidates(ret_smis, ret_iks, ret_sc, gen, is_c1=False, mode="tail", max_inject=3)
    assert len(k_t) == 25 and k_t[:23] == ret_iks[:23] and k_t[23:] == ["IK_GEN_A", "IK_GEN_B"]

    # 3. Score-gate min_rank=1: GEN_A beats rank 1 (5.5 > 5.0), GEN_B lands mid-pack, dup skipped
    s_g1, k_g1 = inject_denovo_candidates(ret_smis, ret_iks, ret_sc, gen, is_c1=False, mode="score_gate", min_rank=1, alpha_freq=0.0)
    assert len(k_g1) == 25 and k_g1[0] == "IK_GEN_A" and "IK_GEN_B" in k_g1 and k_g1.count("IK_RET_00") == 1

    # 4. Score-gate min_rank=4: ranks 1..3 locked, GEN_A lands at rank 4 (index 3)
    s_g4, k_g4 = inject_denovo_candidates(ret_smis, ret_iks, ret_sc, gen, is_c1=False, mode="score_gate", min_rank=4, alpha_freq=0.0)
    assert k_g4[:3] == ret_iks[:3] and k_g4[3] == "IK_GEN_A"
    print("STAGE5_C3_INJECTION_UNIT_TESTS_PASSED", flush=True)


def _load_split_queries(
    mols_p: str,
    spec_p: str,
    limit: int,
    fold0: bool,
    remove_true_from_pool: bool,
    rng: np.random.Generator,
    st_masses: np.ndarray,
    st_keys: np.ndarray,
    st_smis: np.ndarray,
    st_forms: np.ndarray,
) -> list[dict[str, Any]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mdf = pd.read_parquet(mols_p)
    if fold0:
        mdf = mdf.loc[mdf["fold_identity"] == 0]
    mdf = mdf.head(limit).reset_index(drop=True)
    sdf = pd.read_parquet(spec_p)
    sgrp = {k: g for k, g in sdf.groupby("inchikey14")}
    out = []
    for r in mdf.itertuples(index=False):
        ik = str(r.inchikey14)
        if ik not in sgrp:
            continue
        mol = Chem.MolFromSmiles(str(r.smiles))
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        canon_ik = Chem.MolToInchiKey(mol)[:14]
        exact_m = float(Descriptors.ExactMolWt(mol))
        canon_f = rdMolDescriptors.CalcMolFormula(mol)

        built = _build_isomer_cands(rng, float(r.mono_mass), str(r.formula), str(r.smiles), ik, st_masses, st_keys, st_smis, st_forms)
        if built is None:
            continue
        cands, t_pos = built
        cand_iks = []
        cand_smis = []
        for idx, smi in enumerate(cands):
            if remove_true_from_pool and idx == t_pos:
                continue
            cm = Chem.MolFromSmiles(smi)
            if cm is None:
                continue
            Chem.RemoveStereochemistry(cm)
            cik = Chem.MolToInchiKey(cm)[:14]
            if remove_true_from_pool and cik == canon_ik:
                continue
            cand_smis.append(smi)
            cand_iks.append(cik)
        if len(cand_smis) < 2:
            continue
        grp = sgrp[ik].head(6)
        specs = [
            {
                "mz": sr.ms2_mzs, "it": sr.ms2_normalized_intensities,
                "prec": float(sr.precursor_mz), "nm": float(r.mono_mass),
                "adduct": str(sr.adduct), "mode": str(sr.ionization_mode),
                "ce": _parse_ce(sr.collision_energy_ev),
            }
            for sr in grp.itertuples(index=False)
        ]
        if specs:
            out.append({
                "true_ik": canon_ik,
                "exact_mass": exact_m,
                "formula": canon_f,
                "cands": cand_smis,
                "cand_iks": cand_iks,
                "spectra": specs,
            })
    return out


@torch.no_grad()
def _score_and_generate_split(
    queries: list[dict[str, Any]],
    xrank: SpecCrossRankerV1,
    gen: Spec2MolGenV1,
    device: torch.device,
    autocast_ctx,
    n_samples: int,
    temp: float,
    use_formula: bool,
) -> list[dict[str, Any]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    # 1. Encode all query spectra once with SpecCrossRanker
    q_enc = []
    for q in queries:
        recs = q["spectra"][:6]
        s_n = len(recs)
        mz = np.zeros((1, s_n, MAX_PEAKS), np.float32)
        it = np.zeros((1, s_n, MAX_PEAKS), np.int32)
        mt = np.zeros((1, s_n, META_DIM), np.float32)
        ad = np.zeros((1, s_n), np.int64)
        pl = np.ones((1, s_n), np.int64)
        sv = np.ones((1, s_n), bool)
        for si, s in enumerate(recs):
            f = featurize_spectrum_v3(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
            mz[0, si], it[0, si], mt[0, si], ad[0, si], pl[0, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], max(1, f["peak_len"])
        t_mt, t_ad, t_pl, t_sv = torch.from_numpy(mt).to(device), torch.from_numpy(ad).to(device), torch.clamp(torch.from_numpy(pl).to(device), max=127), torch.from_numpy(sv).to(device)
        with autocast_ctx():
            pk = expand_peaks_v3_torch(torch.from_numpy(mz[..., :127]).to(device), torch.from_numpy(it[..., :127]).to(device), t_mt, t_pl)
            xo = xrank.encode_spectra(pk, t_mt, t_ad, t_pl, t_sv)
        q_enc.append({
            "q_slots": xo["q_slots"][0].float().cpu(),
            "fp_r2": torch.sigmoid(xo["fp_r2_logits"][0].float()).cpu(),
            "z_spec": xo["z_spec"][0].float().cpu(),
            "elem": torch.cat([xo["elem_pred"][0].float(), torch.sigmoid(xo["elem_bin_logits"][0].float())], dim=-1).cpu(),
        })

    # 2. Generate de-novo SMILES in memory-safe batches (<=384 parallel sequences on 24GB L4)
    nq = len(queries)
    qs_all = torch.stack([e["q_slots"] for e in q_enc]).to(device)
    fp_all = torch.stack([e["fp_r2"] for e in q_enc]).to(device)
    zs_all = torch.stack([e["z_spec"] for e in q_enc]).to(device)
    el_all = torch.stack([e["elem"] for e in q_enc]).to(device)
    fv_all = torch.from_numpy(np.stack([encode_formula_vec(q["formula"], q["exact_mass"]) for q in queries])).to(device) if use_formula else torch.zeros((nq, FORMULA_DIM), device=device)
    ms_all = torch.tensor([[q["exact_mass"] / 1000.0] for q in queries], dtype=torch.float32, device=device)

    q_bs = max(1, 384 // max(1, n_samples))
    raw_samples: list[list[str]] = []
    for st in range(0, nq, q_bs):
        ed = min(st + q_bs, nq)
        with autocast_ctx():
            raw_samples.extend(gen.sample_smiles_batch(
                qs_all[st:ed], fp_all[st:ed], zs_all[st:ed], el_all[st:ed], fv_all[st:ed], ms_all[st:ed],
                n_samples=n_samples, max_new_tokens=120, temperature=temp, top_p=0.92,
            ))

    # 3. Filter ±10 ppm de-novo molecules & collect all unique SMILES (retrieval + de-novo) for batch xrank scoring
    per_q_gen_raw = []
    all_smis_set: set[str] = set()
    for q, smis in zip(queries, raw_samples):
        all_smis_set.update(q["cands"])
        tol = q["exact_mass"] * 10e-6
        ik_counts: Counter[str] = Counter()
        ik_to_smi: dict[str, str] = {}
        for s in smis:
            if not s:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            if abs(float(Descriptors.ExactMolWt(m)) - q["exact_mass"]) > tol:
                continue
            ik = Chem.MolToInchiKey(m)[:14]
            if not ik:
                continue
            ik_counts[ik] += 1
            if ik not in ik_to_smi:
                canon_s = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                ik_to_smi[ik] = canon_s
                all_smis_set.add(canon_s)
        per_q_gen_raw.append((ik_counts, ik_to_smi))

    # 4. Featurize & encode all unique SMILES with SpecCrossRanker
    uniq_smis = sorted(all_smis_set)
    mol_z: dict[str, torch.Tensor] = {}
    mol_s: dict[str, torch.Tensor] = {}
    r2_l, r3_l, ap_l, md_l, at_l, na_l, pt_l, sm_l = [], [], [], [], [], [], [], []

    def _flush():
        if not sm_l:
            return
        mf, _, _ = expand_mol_feat_v3_torch(
            torch.from_numpy(np.stack(r2_l)).to(device), torch.from_numpy(np.stack(r3_l)).to(device),
            torch.from_numpy(np.stack(ap_l)).to(device), torch.from_numpy(np.stack(md_l)).to(device),
        )
        t_a = torch.from_numpy(np.stack(at_l)).to(device)
        t_n = torch.tensor(na_l, dtype=torch.int32, device=device)
        t_p = torch.from_numpy(np.stack(pt_l)).to(device)
        af, _, _ = expand_graph_v1_torch(t_a, t_n, t_p, pair_lut=xrank.mol_encoder.pair_lut)
        with autocast_ctx():
            mo = xrank.encode_molecules(mf, af, t_n, t_p)
        for s, z, c in zip(sm_l, mo["z_mol"].float().cpu(), mo["c_slots"].float().cpu()):
            mol_z[s] = z; mol_s[s] = c
        r2_l.clear(); r3_l.clear(); ap_l.clear(); md_l.clear(); at_l.clear(); na_l.clear(); pt_l.clear(); sm_l.clear()

    for smi in uniq_smis:
        r3 = featurize_molecule_v3(smi)
        g = featurize_graph_v1(smi)
        if r3 is None or g is None:
            continue
        r2_l.append(r3["fp_r2_u8"]); r3_l.append(r3["fp_r3_pack"]); ap_l.append(r3["fp_ap_pack"]); md_l.append(r3["maccs_desc_fp16"])
        at_l.append(g["atom_u8"]); na_l.append(max(1, int(g["n_atoms"]))); pt_l.append(g["pair_triu_u8"]); sm_l.append(smi)
        if len(sm_l) >= 256:
            _flush()
    _flush()

    # 5. Score retrieval & de-novo candidates per query
    records = []
    for q, enc, (ik_counts, ik_to_smi) in zip(queries, q_enc, per_q_gen_raw):
        qs_q = enc["q_slots"].to(device)
        zs_q = enc["z_spec"].to(device)

        # Retrieval top-25 ranked by xrank (proxy for Stage-5 Post-VT RRF list)
        r_valid = [(smi, ik) for smi, ik in zip(q["cands"], q["cand_iks"]) if smi in mol_z]
        if r_valid:
            cz = torch.stack([mol_z[s] for s, _ in r_valid]).to(device)
            cs = torch.stack([mol_s[s] for s, _ in r_valid]).to(device)
            rsc = xrank.pair_head.score_query_candidates(qs_q, cs, zs_q, cz, chunk_size=512).float().cpu().numpy()
            ord_r = np.argsort(-rsc, kind="stable")[:25]
            ret_smis = [r_valid[i][0] for i in ord_r]
            ret_iks = [r_valid[i][1] for i in ord_r]
            ret_sc = rsc[ord_r]
        else:
            ret_smis, ret_iks, ret_sc = [], [], np.array([], dtype=np.float64)

        # De-novo candidates
        g_valid = [(ik, ik_to_smi[ik], freq) for ik, freq in ik_counts.items() if ik_to_smi[ik] in mol_z]
        gen_cands = []
        if g_valid:
            cz = torch.stack([mol_z[s] for _, s, _ in g_valid]).to(device)
            cs = torch.stack([mol_s[s] for _, s, _ in g_valid]).to(device)
            gsc = xrank.pair_head.score_query_candidates(qs_q, cs, zs_q, cz, chunk_size=512).float().cpu().numpy()
            for (ik, smi, freq), sc in zip(g_valid, gsc):
                gen_cands.append({"smi": smi, "ik14": ik, "freq": int(freq), "xscore": float(sc)})

        records.append({
            "true_ik": q["true_ik"],
            "ret_smis": ret_smis,
            "ret_iks": ret_iks,
            "ret_sc": ret_sc,
            "gen_cands": gen_cands,
        })
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--xrank-ckpt", default="artifacts/speccrossranker_v1/speccrossranker_v1_fold0.pt")
    ap.add_argument("--gen-ckpt", default="artifacts/spec2mol_gen_v1/spec2mol_gen_v1.pt")
    ap.add_argument("--structures", default="data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet")
    ap.add_argument("--np-bench-dir", default="artifacts/np_benchmark")
    ap.add_argument("--n-queries", type=int, default=64)
    ap.add_argument("--n-samples", type=int, default=192)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--mass-only", action="store_true")
    ap.add_argument("--out", default="artifacts/spec2mol_gen_v1/stage5_c3_injection_bench.json")
    args = ap.parse_args()

    run_unit_selftest()
    if args.selftest:
        return

    t0 = time.time()
    if hasattr(torch, "tpu") and torch.accelerator.is_available():
        device = torch.device("tpu")
        autocast_ctx = lambda: torch.autocast("tpu", dtype=torch.bfloat16)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    else:
        device, autocast_ctx = torch.device("cpu"), nullcontext

    structures = pd.read_parquet(args.structures).drop_duplicates("inchikey14").reset_index(drop=True)
    order = np.argsort(structures["mono_mass"].to_numpy(dtype=np.float64))
    st_masses = structures["mono_mass"].to_numpy(dtype=np.float64)[order]
    st_keys = structures["inchikey14"].astype(str).to_numpy()[order]
    st_smis = structures["smiles"].astype(str).to_numpy()[order]
    st_forms = structures["formula"].astype(str).to_numpy()[order]
    rng = np.random.default_rng(20261128)
    npd = Path(args.np_bench_dir)

    c2_q = _load_split_queries(str(npd / "np_class2_strict_mols.parquet"), str(npd / "np_class2_strict_spectra.parquet"), args.n_queries, True, False, rng, st_masses, st_keys, st_smis, st_forms)
    c3_q = _load_split_queries(str(npd / "np_class3_strict_mols.parquet"), str(npd / "np_class3_strict_spectra.parquet"), args.n_queries, False, True, rng, st_masses, st_keys, st_smis, st_forms)
    print(f"[stage5-inj] Loaded C2={len(c2_q)} (true IN pool), C3_denovo={len(c3_q)} (true REMOVED from pool) on {device}", flush=True)

    xr = SpecCrossRankerV1().to(device).eval()
    xr.load_state_dict({k: v.float() for k, v in torch.load(args.xrank_ckpt, map_location=device, weights_only=True)["state_dict"].items()})
    gm = Spec2MolGenV1().to(device).eval()
    gm.load_state_dict({k: v.float() for k, v in torch.load(args.gen_ckpt, map_location=device, weights_only=True)["state_dict"].items()})

    use_f = not args.mass_only
    c2_rec = _score_and_generate_split(c2_q, xr, gm, device, autocast_ctx, args.n_samples, args.temp, use_f)
    c3_rec = _score_and_generate_split(c3_q, xr, gm, device, autocast_ctx, args.n_samples, args.temp, use_f)

    configs = [
        ("baseline_no_inject", {"mode": "tail", "max_inject": 0}),
        ("tail_k3_a0.08", {"mode": "tail", "max_inject": 3, "alpha_freq": 0.08}),
        ("tail_k5_a0.08", {"mode": "tail", "max_inject": 5, "alpha_freq": 0.08}),
        ("sgate_r1_k5_m0.0_a0.15", {"mode": "score_gate", "max_inject": 5, "min_rank": 1, "score_margin": 0.0, "alpha_freq": 0.15}),
        ("sgate_r1_k5_m0.5_a0.15", {"mode": "score_gate", "max_inject": 5, "min_rank": 1, "score_margin": 0.5, "alpha_freq": 0.15}),
        ("sgate_r1_k5_m1.0_a0.15", {"mode": "score_gate", "max_inject": 5, "min_rank": 1, "score_margin": 1.0, "alpha_freq": 0.15}),
        ("sgate_r3_k5_m0.0_a0.15", {"mode": "score_gate", "max_inject": 5, "min_rank": 3, "score_margin": 0.0, "alpha_freq": 0.15}),
        ("sgate_r5_k5_m0.0_a0.15", {"mode": "score_gate", "max_inject": 5, "min_rank": 5, "score_margin": 0.0, "alpha_freq": 0.15}),
        ("sgate_r2_k8_m0.2_a0.25", {"mode": "score_gate", "max_inject": 8, "min_rank": 2, "score_margin": 0.2, "alpha_freq": 0.25}),
    ]

    summary: dict[str, Any] = {"mode": "formula" if use_f else "mass_only", "n_samples": args.n_samples, "results": {}}
    base_c2_mrr = None
    print(f"\n=== STAGE-5 C3 INJECTION BENCH ({summary['mode']}, N={args.n_samples}, {time.time()-t0:.1f}s) ===", flush=True)
    for name, kw in configs:
        c2_iks = [inject_denovo_candidates(r["ret_smis"], r["ret_iks"], r["ret_sc"], r["gen_cands"], is_c1=False, **kw)[1] for r in c2_rec]
        c3_iks = [inject_denovo_candidates(r["ret_smis"], r["ret_iks"], r["ret_sc"], r["gen_cands"], is_c1=False, **kw)[1] for r in c3_rec]
        m2 = _eval_ik_lists([r["true_ik"] for r in c2_rec], c2_iks)
        m3 = _eval_ik_lists([r["true_ik"] for r in c3_rec], c3_iks)
        if base_c2_mrr is None:
            base_c2_mrr = m2["mrr25"]
        dc2 = m2["mrr25"] - base_c2_mrr
        # Net Mixed-LB impact (C1=0.0000 guaranteed by is_c1=True, C2 weight 0.35, True C3 weight 0.32)
        net_lb = 0.35 * dc2 + 0.32 * m3["mrr25"]
        summary["results"][name] = {"C2": m2, "C3_denovo": m3, "delta_C2": round(dc2, 5), "net_mixed_lb_delta": round(net_lb, 5)}
        print(
            f"  {name:24s} | C2={m2['mrr25']:.5f} (dC2={dc2:+.5f}) | "
            f"C3_denovo={m3['mrr25']:.5f} (rec25={m3['rec25']:.4f}, t1={m3['top1']:.4f}, t5={m3['top5']:.4f}) | "
            f"NetLB={net_lb:+.5f}",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"[stage5-inj] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
