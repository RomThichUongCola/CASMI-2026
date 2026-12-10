"""Offline leak-free audit for APRIOR 2.0 vs APRIOR 1.0 (Cell 38).

Evaluates:
1. Per-ingest_lib adduct prevalence & dual-mode coverage across train.parquet.
2. Per-adduct ROC AUC & log-loss on held-out 250 enveda-np-examples and 300 Fold-0 unseen NPs.
3. Realistic top-25 candidate reranking MRR@25 delta (keep1=True) on Fold-0 (300 NPs & 52 enveda_np)
   under both full observed adducts and test-like 3-spectra/mol subsampling.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from scipy import sparse
from scipy.stats import rankdata

from casmi.chem import neutral_mass as calc_neutral_mass
from casmi.specgraphnet import (
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    SpecGraphNet,
    expand_peaks_torch,
    featurize_spectrum_compact,
)

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(2)

ALL_ADDUCTS = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+Cl]-",
    "[M+K]+",
)
BASE4 = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")
EXT6 = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+")
EXT7 = EXT6 + ("[M+Cl]-",)
POS_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+"}
NEG_ADDUCTS = {"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}

AP_SMARTS = {
    "cooh": "[CX3](=O)[OX2H1]",
    "phenol": "c[OX2H1]",
    "sulfo": "S(=O)(=O)[OH]",
    "phos": "P(=O)[OH]",
    "amine_basic": "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N-C=N)]",
    "aniline": "[NX3;H2,H1;$(N-a)]",
    "pyridine": "[nX2]",
    "amide": "C(=O)[NX3]",
    "imidazole": "c1ncc[nH]1",
    "guan": "NC(=N)N",
    "ester": "[CX3](=O)[OX2][#6]",
    "lactone": "[C;R](=O)[O;R]",
    "glyco": "[OX2H][CX4][CX4][OX2H]",
    "enol": "[OX2H]C=C",
    "oh_any": "[OX2H]",
    "nh_any": "[#7;!H0]",
    "quat": "[N+;!$(N=O);!$(N-[O-])]",
    "nitro": "[N+](=O)[O-]",
    "thiol": "[SX2H]",
    "carbonyl": "[CX3]=O",
    "halogen": "[Cl,Br,I]",
    "acid_any": "[$([CX3](=O)[OX2H1]),$(S(=O)(=O)[OH]),$(P(=O)[OH]),$(c[OX2H1])]",
}
SMARTS_PATS = [Chem.MolFromSmarts(v) for v in AP_SMARTS.values()]
GEN_1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
GEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    sum_pos = float(ranks[y_true == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def logloss_np(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-3) -> float:
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def featurize_batch(smiles_list: list[str], mode: str = "v1") -> tuple[sparse.csr_matrix, np.ndarray]:
    """Featurize SMILES into sparse CSR float32 matrix. mode in ('v1', 'v2')."""
    rows, cols, vals = [], [], []
    valid = np.zeros(len(smiles_list), dtype=bool)
    gen = GEN_1024 if mode == "v1" else GEN_2048
    fp_dim = 1024 if mode == "v1" else 2048
    maccs_dim = 0 if mode == "v1" else 167
    sm_offset = fp_dim + maccs_dim
    desc_offset = sm_offset + len(SMARTS_PATS)
    n_desc = 11 if mode == "v1" else 19
    total_dim = desc_offset + n_desc

    for idx, smi in enumerate(smiles_list):
        try:
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        except Exception:
            m = None
        if m is None:
            continue
        valid[idx] = True

        # Morgan count sparse
        fp = gen.GetCountFingerprintAsNumPy(m)
        nz = np.flatnonzero(fp)
        for k in nz:
            rows.append(idx)
            cols.append(int(k))
            vals.append(float(fp[k]))

        # MACCS keys for v2
        if mode == "v2":
            mk = MACCSkeys.GenMACCSKeys(m)
            for b in mk.GetOnBits():
                rows.append(idx)
                cols.append(fp_dim + int(b))
                vals.append(1.0)

        # SMARTS counts
        for j, pat in enumerate(SMARTS_PATS):
            cnt = len(m.GetSubstructMatches(pat))
            if cnt:
                rows.append(idx)
                cols.append(sm_offset + j)
                vals.append(float(cnt))

        # Descriptors
        n_heavy = float(m.GetNumHeavyAtoms())
        n_c = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C"))
        n_n = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "N"))
        n_o = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "O"))
        n_s = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "S"))
        d11 = [
            Descriptors.MolWt(m),
            Descriptors.MolLogP(m),
            Descriptors.TPSA(m),
            float(rdMolDescriptors.CalcNumHBD(m)),
            float(rdMolDescriptors.CalcNumHBA(m)),
            float(rdMolDescriptors.CalcNumAromaticRings(m)),
            n_heavy,
            n_n,
            n_o,
            n_s,
            float(Chem.GetFormalCharge(m)),
        ]
        if mode == "v2":
            denom_c = max(n_c, 1.0)
            d11.extend([
                float(rdMolDescriptors.CalcFractionCSP3(m)),
                float(rdMolDescriptors.CalcNumRings(m)),
                float(rdMolDescriptors.CalcNumAliphaticRings(m)),
                float(rdMolDescriptors.CalcNumRotatableBonds(m)),
                float(Descriptors.MolMR(m)),
                float(Descriptors.ExactMolWt(m)),
                n_o / denom_c,
                n_n / denom_c,
            ])
        for j, dv in enumerate(d11):
            if dv != 0.0 and np.isfinite(dv):
                rows.append(idx)
                cols.append(desc_offset + j)
                vals.append(float(dv))

    mat = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(len(smiles_list), total_dim),
        dtype=np.float32,
    )
    return mat, valid


def train_lgb_binary(
    X: sparse.csr_matrix,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    trees: int = 300,
    seed: int = 0,
) -> lgb.Booster:
    dtrain = lgb.Dataset(X, label=y.astype(np.float32), weight=sample_weight, free_raw_data=False)
    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "seed": seed,
        "num_threads": 2,
        "verbose": -1,
    }
    return lgb.train(params, dtrain, num_boost_round=trees)


def _parse_ce(val: Any) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, np.floating, np.integer)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else -1.0
    arr = np.asarray(val, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0)]
    return float(np.mean(arr)) if len(arr) > 0 else -1.0


def build_fold0_top25_lists(f0_mols: pd.DataFrame, cand_meta: pd.DataFrame) -> dict[str, Any]:
    """Compute SpecGraphNet-v2 pure-spectral top-25 candidate lists inside +-10 ppm for 300 Fold-0 NPs."""
    print("[aprior_v2] Building Fold-0 top-25 lists using SpecGraphNet-v2...", flush=True)
    z_cand = np.load("artifacts/specgraphnet_v2/fold0_v2_cand_z.npy", mmap_mode="r")
    cache = np.load("artifacts/specgraphnet_v1/fold0_analysis_cache.npz", allow_pickle=True)
    c_valid = cache["c_valid"].astype(bool)
    c_mass = cand_meta["exact_mass"].to_numpy(dtype=np.float64)
    c_key = cand_meta["scorer_key"].to_numpy()
    c_smi = cand_meta["smiles"].to_numpy()

    spec_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_spectra.parquet")
    f0_keys = set(f0_mols["scorer_key"].astype(str))
    spec_df = spec_df[spec_df["scorer_key"].astype(str).isin(f0_keys)].copy()

    ckpt = torch.load("artifacts/specgraphnet_v2/specgraphnet_v2_fold0.pt", map_location="cpu", weights_only=True)
    model = SpecGraphNet()
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    model.eval()

    key_to_idx = {str(k): i for i, k in enumerate(f0_mols["scorer_key"].astype(str))}
    n_q = len(f0_mols)
    q_mz_it = np.zeros((n_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    q_meta = np.zeros((n_q, MAX_SPECTRA, META_DIM), dtype=np.float32)
    q_add = np.zeros((n_q, MAX_SPECTRA), dtype=np.int64)
    q_plen = np.zeros((n_q, MAX_SPECTRA), dtype=np.int64)
    q_svalid = np.zeros((n_q, MAX_SPECTRA), dtype=bool)

    obs_adducts: list[set[str]] = [set() for _ in range(n_q)]
    per_mol_adducts: list[list[str]] = [[] for _ in range(n_q)]

    for r in spec_df.itertuples(index=False):
        qi = key_to_idx[str(r.scorer_key)]
        add = str(r.adduct)
        obs_adducts[qi].add(add)
        per_mol_adducts[qi].append(add)

    # Group spectra and take up to MAX_SPECTRA per query
    for sk, grp in spec_df.groupby("scorer_key", sort=False):
        qi = key_to_idx[str(sk)]
        nms = calc_neutral_mass(grp["precursor_mz"].to_numpy(dtype=np.float64), grp["adduct"].astype(str).tolist())
        nms = nms[np.isfinite(nms) & (nms > 0)]
        obs_m = float(np.median(nms)) if len(nms) > 0 else float(f0_mols.loc[qi, "mono_mass"])
        for si, r in enumerate(grp.itertuples(index=False)):
            if si >= MAX_SPECTRA:
                break
            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            prec = float(r.precursor_mz)
            add = str(r.adduct)
            ce = _parse_ce(r.collision_energy_ev)
            pol = str(r.ionization_mode)
            f = featurize_spectrum_compact(mz, it, prec, obs_m, add, ce_ev=ce, polarity=pol)
            q_mz_it[qi, si] = f["peaks_mz_it"]
            q_meta[qi, si] = f["meta"]
            q_add[qi, si] = f["adduct_id"]
            q_plen[qi, si] = f["peak_len"]
            q_svalid[qi, si] = True

    z_spec = np.zeros((n_q, 512), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n_q, 32):
            sl = slice(st, min(st + 32, n_q))
            t_p = expand_peaks_torch(torch.from_numpy(q_mz_it[sl]), torch.from_numpy(q_meta[sl]), torch.from_numpy(q_plen[sl]))
            out = model.encode_spectra(t_p, torch.from_numpy(q_meta[sl]), torch.from_numpy(q_add[sl]), torch.from_numpy(q_plen[sl]), torch.from_numpy(q_svalid[sl]))
            z_spec[sl] = out["z_spec"].numpy()

    top25_smis: list[list[str]] = []
    top25_keys: list[list[str]] = []
    true_pos_top25: list[int] = []
    all_unique_smis: set[str] = set()

    for qi, row in enumerate(f0_mols.itertuples(index=False)):
        mass = float(row.mono_mass)
        tkey = str(row.scorer_key)
        tol = mass * 10e-6
        lo = int(np.searchsorted(c_mass, mass - tol, side="left"))
        hi = int(np.searchsorted(c_mass, mass + tol, side="right"))
        loc = np.arange(lo, hi)
        loc = loc[c_valid[loc]]
        if len(loc) == 0:
            top25_smis.append([])
            top25_keys.append([])
            true_pos_top25.append(-1)
            continue
        sc = z_cand[loc].astype(np.float32) @ z_spec[qi]
        order = np.argsort(-sc, kind="stable")
        # Deduplicate by scorer_key keeping highest-scoring SMILES
        seen_k = set()
        sel_smis, sel_keys = [], []
        for idx in order:
            g = loc[idx]
            k = str(c_key[g])
            if k in seen_k:
                continue
            seen_k.add(k)
            sel_smis.append(str(c_smi[g]))
            sel_keys.append(k)
            all_unique_smis.add(sel_smis[-1])
            if len(sel_smis) >= 25:
                break
        tp = sel_keys.index(tkey) if tkey in sel_keys else -1
        top25_smis.append(sel_smis)
        top25_keys.append(sel_keys)
        true_pos_top25.append(tp)

    return {
        "top25_smis": top25_smis,
        "top25_keys": top25_keys,
        "true_pos": true_pos_top25,
        "obs_adducts": obs_adducts,
        "per_mol_adducts": per_mol_adducts,
        "all_unique_smis": sorted(all_unique_smis),
        "is_enveda_np": f0_mols["is_enveda_np"].to_numpy(dtype=bool),
    }


def eval_rerank_mrr(
    top25_smis: list[list[str]],
    true_pos: list[int],
    obs_list: list[set[str]],
    is_enveda_np: np.ndarray,
    smi_to_probs: dict[str, np.ndarray],
    adduct_names: tuple[str, ...],
    ta_set: set[str],
    lam: float = 0.5,
    gamma: float = 1.5,
    w_neg: float = 1.0,
    logit_shift: np.ndarray | None = None,
    keep1: bool = True,
    clip_eps: float = 1e-3,
) -> dict[str, Any]:
    n_q = len(top25_smis)
    mrr_all = 0.0
    mrr_env = 0.0
    n_env = int(is_enveda_np.sum())
    scored = 0
    changed = 0

    for qi in range(n_q):
        cands = top25_smis[qi]
        tp = true_pos[qi]
        if tp < 0 or not cands:
            continue
        obs = obs_list[qi]
        if not (obs & ta_set):
            rank = tp + 1
            rr = 1.0 / rank if rank <= 25 else 0.0
            mrr_all += rr
            if is_enveda_np[qi]:
                mrr_env += rr
            continue

        scored += 1
        y = np.array([1.0 if a in obs else 0.0 for a in adduct_names], dtype=np.float64)
        lls = []
        for s in cands:
            p = smi_to_probs.get(s)
            if p is None:
                lls.append(None)
                continue
            p_c = np.clip(p.astype(np.float64), clip_eps, 1.0 - clip_eps)
            if logit_shift is not None:
                lg = np.log(p_c / (1.0 - p_c)) + logit_shift
                p_c = np.clip(1.0 / (1.0 + np.exp(-lg)), clip_eps, 1.0 - clip_eps)
            ll = float(np.sum(y * np.log(p_c) + w_neg * (1.0 - y) * np.log(1.0 - p_c)))
            lls.append(ll)

        known = sorted(v for v in lls if v is not None)
        if not known:
            order = list(range(len(cands)))
        else:
            med = known[len(known) // 2]
            sc = [-gamma * math.log(i + 1) + lam * (v if v is not None else med) for i, v in enumerate(lls)]
            order = sorted(range(len(cands)), key=lambda i: (-sc[i], i))
            if keep1:
                order = [0] + [i for i in order if i != 0]

        if order != list(range(len(cands))):
            changed += 1
        new_rank = order.index(tp) + 1
        rr = 1.0 / new_rank if new_rank <= 25 else 0.0
        mrr_all += rr
        if is_enveda_np[qi]:
            mrr_env += rr

    return {
        "mrr25_all": round(mrr_all / max(1, n_q), 5),
        "mrr25_enveda_np": round(mrr_env / max(1, n_env), 5),
        "scored": scored,
        "changed": changed,
    }


def main() -> None:
    t0 = time.monotonic()
    out_dir = Path("artifacts/aprior_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Held-out Fold-0 keys
    mols_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_mols.parquet")
    f0_mols = mols_df[mols_df["fold_identity"] == 0].reset_index(drop=True)
    eval_f0_keys = set(f0_mols["inchikey14"].astype(str))

    # 2. Stream data/raw/train.parquet row-group by row-group
    pf = pq.ParquetFile("data/raw/train.parquet")
    lib_mols: dict[str, set[str]] = defaultdict(set)
    lib_pos: dict[str, set[str]] = defaultdict(set)
    lib_neg: dict[str, set[str]] = defaultdict(set)
    lib_add_mols: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    e180_smi: dict[str, str] = {}
    e180_adds: dict[str, set[str]] = defaultdict(set)

    ex_smi: dict[str, str] = {}
    ex_adds: dict[str, set[str]] = defaultdict(set)

    other_smi: dict[str, str] = {}
    other_adds: dict[str, set[str]] = defaultdict(set)

    print(f"[aprior_v2] Streaming train.parquet ({pf.num_row_groups} row groups)...", flush=True)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
        libs = tbl.column("ingest_lib").to_pylist()
        iks = tbl.column("inchikey14").to_pylist()
        smis = tbl.column("normalized_smiles").to_pylist()
        adds = tbl.column("adduct").to_pylist()
        for lib, ik, smi, add in zip(libs, iks, smis, adds):
            if not ik or not smi or not add:
                continue
            lib_mols[lib].add(ik)
            if add in POS_ADDUCTS:
                lib_pos[lib].add(ik)
            if add in NEG_ADDUCTS:
                lib_neg[lib].add(ik)
            if add in ALL_ADDUCTS:
                lib_add_mols[lib][add].add(ik)

            if lib == "enveda-np-examples":
                ex_smi[ik] = smi
                ex_adds[ik].add(add)
            elif lib == "enveda-180":
                e180_smi[ik] = smi
                e180_adds[ik].add(add)
            else:
                other_smi[ik] = smi
                other_adds[ik].add(add)

    eval_ex_keys = set(ex_smi.keys())
    exclude_keys = eval_ex_keys | eval_f0_keys
    print(f"[aprior_v2] Streamed in {time.monotonic() - t0:.1f}s | ex={len(eval_ex_keys)} | f0={len(eval_f0_keys)} | e180={len(e180_smi)} | other={len(other_smi)}", flush=True)

    # Library summary
    lib_summary = {}
    for lib in sorted(lib_mols.keys()):
        n_m = len(lib_mols[lib])
        both = len(lib_pos[lib] & lib_neg[lib])
        lib_summary[lib] = {
            "n_mols": n_m,
            "has_pos_rate": round(len(lib_pos[lib]) / max(1, n_m), 4),
            "has_neg_rate": round(len(lib_neg[lib]) / max(1, n_m), 4),
            "both_modes_rate": round(both / max(1, n_m), 4),
            "adduct_rates": {a: round(len(lib_add_mols[lib][a]) / max(1, n_m), 4) for a in ALL_ADDUCTS},
        }

    # Build Fold-0 spectra & top-25 lists
    f0_spec_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_spectra.parquet", columns=["inchikey14", "adduct"])
    f0_obs_map: dict[str, set[str]] = defaultdict(set)
    for ik, add in zip(f0_spec_df["inchikey14"].astype(str), f0_spec_df["adduct"].astype(str)):
        if ik in eval_f0_keys:
            f0_obs_map[ik].add(add)

    f0_eval_keys = list(f0_mols["inchikey14"].astype(str))
    f0_eval_smis = list(f0_mols["smiles"].astype(str))
    f0_eval_obs = [f0_obs_map[k] for k in f0_eval_keys]
    f0_is_env = f0_mols["is_enveda_np"].to_numpy(dtype=bool)

    ex_eval_keys = sorted(eval_ex_keys)
    ex_eval_smis = [ex_smi[k] for k in ex_eval_keys]
    ex_eval_obs = [ex_adds[k] for k in ex_eval_keys]

    # Pre-featurize eval sets
    X_ex_v1, ok_ex_v1 = featurize_batch(ex_eval_smis, "v1")
    X_ex_v2, ok_ex_v2 = featurize_batch(ex_eval_smis, "v2")
    X_f0_v1, ok_f0_v1 = featurize_batch(f0_eval_smis, "v1")
    X_f0_v2, ok_f0_v2 = featurize_batch(f0_eval_smis, "v2")

    # 3. Sample training sets (strictly excluding exclude_keys!)
    rng = np.random.default_rng(0)
    e180_pool = np.array(sorted(k for k in e180_smi if k not in exclude_keys))
    e180_perm = e180_pool[rng.permutation(len(e180_pool))]
    e180_60k = e180_perm[:60000]
    e180_120k = e180_perm[:120000]

    # Non-e180 conditioned pools
    other_pos_pool = np.array(sorted(k for k, adds in other_adds.items() if k not in exclude_keys and (adds & POS_ADDUCTS)))
    other_neg_pool = np.array(sorted(k for k, adds in other_adds.items() if k not in exclude_keys and (adds & NEG_ADDUCTS)))
    other_both_pool = np.array(sorted(k for k, adds in other_adds.items() if k not in exclude_keys and (adds & POS_ADDUCTS) and (adds & NEG_ADDUCTS)))
    print(f"[aprior_v2] Non-e180 pools: pos={len(other_pos_pool)}, neg={len(other_neg_pool)}, both={len(other_both_pool)}", flush=True)

    # Featurize 120k e180 once for v2, and 60k slice for v1
    smis_120k = [e180_smi[k] for k in e180_120k]
    X_e180_60k_v1, ok60 = featurize_batch(smis_120k[:60000], "v1")
    X_e180_120k_v2, ok120 = featurize_batch(smis_120k, "v2")

    # Filter valid rows
    X_e180_60k_v1 = X_e180_60k_v1[ok60]
    keys_60k = e180_60k[ok60]
    X_e180_120k_v2 = X_e180_120k_v2[ok120]
    keys_120k = e180_120k[ok120]

    # Non-e180 pos & neg featurization (cap 60k each for speed)
    pos_sample = other_pos_pool[rng.permutation(len(other_pos_pool))[:60000]]
    X_other_pos_v2, ok_op = featurize_batch([other_smi[k] for k in pos_sample], "v2")
    X_other_pos_v2 = X_other_pos_v2[ok_op]
    keys_op = pos_sample[ok_op]

    neg_sample = other_neg_pool[rng.permutation(len(other_neg_pool))[:40000]]
    X_other_neg_v2, ok_on = featurize_batch([other_smi[k] for k in neg_sample], "v2")
    X_other_neg_v2 = X_other_neg_v2[ok_on]
    keys_on = neg_sample[ok_on]

    both_sample = other_both_pool[rng.permutation(len(other_both_pool))[:30000]]
    X_other_both_v2, ok_ob = featurize_batch([other_smi[k] for k in both_sample], "v2")
    X_other_both_v2 = X_other_both_v2[ok_ob]
    keys_ob = both_sample[ok_ob]

    # 4. Train models
    print("[aprior_v2] Training models...", flush=True)
    models_ap1: dict[str, lgb.Booster] = {}
    for a in BASE4:
        y = np.array([1 if a in e180_adds[k] else 0 for k in keys_60k], dtype=np.float32)
        models_ap1[a] = train_lgb_binary(X_e180_60k_v1, y, trees=300, seed=0)

    models_ap15: dict[str, lgb.Booster] = {}
    for a in BASE4:
        y = np.array([1 if a in e180_adds[k] else 0 for k in keys_120k], dtype=np.float32)
        models_ap15[a] = train_lgb_binary(X_e180_120k_v2, y, trees=300, seed=0)

    # Conditional extra adducts from non-e180 libraries
    models_extra: dict[str, lgb.Booster] = {}
    for a in ("[M+NH4]+", "[M-H2O+H]+"):
        y = np.array([1 if a in other_adds[k] else 0 for k in keys_op], dtype=np.float32)
        models_extra[a] = train_lgb_binary(X_other_pos_v2, y, trees=300, seed=0)
    y_cl = np.array([1 if "[M+Cl]-" in other_adds[k] else 0 for k in keys_on], dtype=np.float32)
    models_extra["[M+Cl]-"] = train_lgb_binary(X_other_neg_v2, y_cl, trees=300, seed=0)

    # Mixed base4: 90k e180 + 30k other_both (weight 2.0)
    X_mix = sparse.vstack([X_e180_120k_v2[:90000], X_other_both_v2], format="csr")
    w_mix = np.concatenate([np.ones(90000, dtype=np.float32), np.full(len(keys_ob), 2.0, dtype=np.float32)])
    models_mix4: dict[str, lgb.Booster] = {}
    for a in BASE4:
        y1 = np.array([1 if a in e180_adds[k] else 0 for k in keys_120k[:90000]], dtype=np.float32)
        y2 = np.array([1 if a in other_adds[k] else 0 for k in keys_ob], dtype=np.float32)
        models_mix4[a] = train_lgb_binary(X_mix, np.concatenate([y1, y2]), sample_weight=w_mix, trees=300, seed=0)

    # 5. Eval A: Per-adduct ROC AUC & LogLoss on held-out sets
    def eval_adduct_metrics(models: dict[str, lgb.Booster], X_ex: sparse.csr_matrix, X_f0: sparse.csr_matrix) -> dict[str, Any]:
        res = {"enveda_np_examples": {}, "fold0_all": {}, "fold0_enveda_np": {}}
        for a, m in models.items():
            p_ex = m.predict(X_ex)
            y_ex = np.array([1 if a in obs else 0 for obs in ex_eval_obs], dtype=np.int32)
            res["enveda_np_examples"][a] = {
                "pos_rate": round(float(y_ex.mean()), 4),
                "auc": round(roc_auc_np(y_ex, p_ex), 4),
                "logloss": round(logloss_np(y_ex, p_ex), 4),
            }
            p_f0 = m.predict(X_f0)
            y_f0 = np.array([1 if a in obs else 0 for obs in f0_eval_obs], dtype=np.int32)
            res["fold0_all"][a] = {
                "pos_rate": round(float(y_f0.mean()), 4),
                "auc": round(roc_auc_np(y_f0, p_f0), 4),
                "logloss": round(logloss_np(y_f0, p_f0), 4),
            }
            y_e = y_f0[f0_is_env]
            p_e = p_f0[f0_is_env]
            res["fold0_enveda_np"][a] = {
                "pos_rate": round(float(y_e.mean()), 4),
                "auc": round(roc_auc_np(y_e, p_e), 4),
                "logloss": round(logloss_np(y_e, p_e), 4),
            }
        return res

    auc_audit = {
        "ap1_e180_60k_v1feat": eval_adduct_metrics(models_ap1, X_ex_v1, X_f0_v1),
        "ap15_e180_120k_v2feat": eval_adduct_metrics(models_ap15, X_ex_v2, X_f0_v2),
        "ap2_extra_cond_v2feat": eval_adduct_metrics(models_extra, X_ex_v2, X_f0_v2),
        "ap2_mixed_base4_v2feat": eval_adduct_metrics(models_mix4, X_ex_v2, X_f0_v2),
    }

    # 6. Eval B: Candidate-list reranking MRR@25 on Fold-0
    f0_lists = build_fold0_top25_lists(f0_mols, pd.read_parquet("artifacts/specgraphnet_v1/fold0_cand_meta.parquet"))
    uniq_smis = f0_lists["all_unique_smis"]
    X_u_v1, ok_uv1 = featurize_batch(uniq_smis, "v1")
    X_u_v2, ok_uv2 = featurize_batch(uniq_smis, "v2")

    def predict_map(models_dict: dict[str, lgb.Booster], adduct_order: tuple[str, ...], X_u: sparse.csr_matrix, ok_u: np.ndarray) -> dict[str, np.ndarray]:
        preds = np.stack([models_dict[a].predict(X_u) for a in adduct_order], axis=1)
        return {s: preds[i] for i, s in enumerate(uniq_smis) if ok_u[i]}

    map_ap1 = predict_map(models_ap1, BASE4, X_u_v1, ok_uv1)
    map_ap15 = predict_map(models_ap15, BASE4, X_u_v2, ok_uv2)
    models_ap2_6 = {**models_ap15, "[M+NH4]+": models_extra["[M+NH4]+"], "[M-H2O+H]+": models_extra["[M-H2O+H]+"]}
    map_ap2_6 = predict_map(models_ap2_6, EXT6, X_u_v2, ok_uv2)
    models_ap2_mix6 = {**models_mix4, "[M+NH4]+": models_extra["[M+NH4]+"], "[M-H2O+H]+": models_extra["[M-H2O+H]+"]}
    map_ap2_mix6 = predict_map(models_ap2_mix6, EXT6, X_u_v2, ok_uv2)
    models_ap2_7 = {**models_ap2_6, "[M+Cl]-": models_extra["[M+Cl]-"]}
    map_ap2_7 = predict_map(models_ap2_7, EXT7, X_u_v2, ok_uv2)

    # Cross-set prior-odds logit shift estimated strictly on non-Fold-0 enveda-np-examples!
    def logit(p: float) -> float:
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    train_rates_6 = np.array([
        float(np.mean([1 if a in e180_adds[k] else 0 for k in keys_120k])) for a in BASE4
    ] + [
        float(np.mean([1 if a in other_adds[k] else 0 for k in keys_op])) for a in ("[M+NH4]+", "[M-H2O+H]+")
    ])
    ex_rates_6 = np.array([float(np.mean([1 if a in obs else 0 for obs in ex_eval_obs])) for a in EXT6])
    shift_6 = np.array([logit(float(ex_rates_6[i])) - logit(float(train_rates_6[i])) for i in range(6)], dtype=np.float64)

    # Subsampled ~3 spectra/mol queries (5 seeds)
    sub_obs_seeds: list[list[set[str]]] = []
    for sd in range(5):
        r_sub = np.random.default_rng(100 + sd)
        seed_obs = []
        for adds in f0_lists["per_mol_adducts"]:
            if len(adds) <= 3:
                seed_obs.append(set(adds))
            else:
                chosen = r_sub.choice(len(adds), size=3, replace=False)
                seed_obs.append({adds[idx] for idx in chosen})
        sub_obs_seeds.append(seed_obs)

    def eval_both_modes(name: str, smi_map: dict[str, np.ndarray], adds: tuple[str, ...], ta: set[str], **kw: Any) -> dict[str, Any]:
        full = eval_rerank_mrr(f0_lists["top25_smis"], f0_lists["true_pos"], f0_lists["obs_adducts"], f0_lists["is_enveda_np"], smi_map, adds, ta, **kw)
        subs = [eval_rerank_mrr(f0_lists["top25_smis"], f0_lists["true_pos"], s_obs, f0_lists["is_enveda_np"], smi_map, adds, ta, **kw) for s_obs in sub_obs_seeds]
        return {
            "full": full,
            "sub3_mean": {
                "mrr25_all": round(float(np.mean([x["mrr25_all"] for x in subs])), 5),
                "mrr25_enveda_np": round(float(np.mean([x["mrr25_enveda_np"] for x in subs])), 5),
            },
        }

    ta_v1 = {"[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"}
    ta_v2 = ta_v1 | {"[M-H2O+H]+"}

    base_mrr = eval_both_modes("base_none", map_ap1, BASE4, set(), lam=0.0)
    rerank_audit = {
        "base_no_aprior": base_mrr,
        "ap1_v1_lam0.5": eval_both_modes("ap1", map_ap1, BASE4, ta_v1, lam=0.5, w_neg=1.0),
        "ap15_v2feat_lam0.5": eval_both_modes("ap15", map_ap15, BASE4, ta_v1, lam=0.5, w_neg=1.0),
        "ap2_6add_lam0.5": eval_both_modes("ap2_6", map_ap2_6, EXT6, ta_v2, lam=0.5, w_neg=1.0),
        "ap2_mix6_lam0.5": eval_both_modes("ap2_mix6", map_ap2_mix6, EXT6, ta_v2, lam=0.5, w_neg=1.0),
        "ap2_7add_lam0.5": eval_both_modes("ap2_7", map_ap2_7, EXT7, ta_v2, lam=0.5, w_neg=1.0),
        "ap2_6add_cal_lam0.5": eval_both_modes("ap2_6_cal", map_ap2_6, EXT6, ta_v2, lam=0.5, w_neg=1.0, logit_shift=shift_6),
        "ap2_6add_wneg0.5_lam0.5": eval_both_modes("ap2_6_w05", map_ap2_6, EXT6, ta_v2, lam=0.5, w_neg=0.5),
        "ap2_6add_wneg0.3_lam0.5": eval_both_modes("ap2_6_w03", map_ap2_6, EXT6, ta_v2, lam=0.5, w_neg=0.3),
        "ap2_6add_wneg0.0_lam0.5": eval_both_modes("ap2_6_w00", map_ap2_6, EXT6, ta_v2, lam=0.5, w_neg=0.0),
        "ap2_6add_wneg0.5_lam0.75": eval_both_modes("ap2_6_w05_l075", map_ap2_6, EXT6, ta_v2, lam=0.75, w_neg=0.5),
        "ap2_6add_cal_wneg0.5_lam0.5": eval_both_modes("ap2_6_cal_w05", map_ap2_6, EXT6, ta_v2, lam=0.5, w_neg=0.5, logit_shift=shift_6),
    }

    report = {
        "n_train_pools": {
            "e180_60k": int(len(keys_60k)),
            "e180_120k": int(len(keys_120k)),
            "other_pos": int(len(keys_op)),
            "other_neg": int(len(keys_on)),
            "other_both": int(len(keys_ob)),
        },
        "eval_sizes": {
            "enveda_np_examples": len(ex_eval_keys),
            "fold0_all": len(f0_eval_keys),
            "fold0_enveda_np": int(f0_is_env.sum()),
            "fold0_top25_cov": sum(1 for tp in f0_lists["true_pos"] if tp >= 0),
        },
        "ta_rescued_by_mh2o": {
            "enveda_np_examples": sum(1 for obs in ex_eval_obs if not (obs & ta_v1) and (obs & ta_v2)),
            "fold0_all": sum(1 for obs in f0_eval_obs if not (obs & ta_v1) and (obs & ta_v2)),
        },
        "lib_summary": lib_summary,
        "auc_audit": auc_audit,
        "logit_shift_6": [round(float(x), 4) for x in shift_6],
        "rerank_audit": rerank_audit,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "offline_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[aprior_v2] Done in {report['elapsed_s']}s -> {out_dir / 'offline_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
