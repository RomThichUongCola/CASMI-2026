"""Fast, leak-free ablation of APRIOR 2.0 on the 250 enveda-np-examples Enveda timsTOF panel."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from scipy import sparse
from scipy.stats import rankdata

RDLogger.DisableLog("rdApp.*")

ALL_ADDUCTS = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+Cl]-",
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
_SMARTS_PATS = None
_GEN_1024 = None
_GEN_2048 = None


def _init_worker() -> None:
    global _SMARTS_PATS, _GEN_1024, _GEN_2048
    RDLogger.DisableLog("rdApp.*")
    _SMARTS_PATS = [Chem.MolFromSmarts(v) for v in AP_SMARTS.values()]
    _GEN_1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    _GEN_2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _featurize_chunk(args: tuple[list[str], bool]) -> tuple[list[int], list[int], list[float], list[int], list[int], list[float], list[bool]]:
    smis, need_v1 = args
    if _SMARTS_PATS is None:
        _init_worker()
    r2, c2, v2 = [], [], []
    r1, c1, v1 = [], [], []
    ok = []
    sm2_off = 2048 + 167
    d2_off = sm2_off + len(_SMARTS_PATS)
    sm1_off = 1024
    d1_off = sm1_off + len(_SMARTS_PATS)

    for idx, smi in enumerate(smis):
        try:
            m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        except Exception:
            m = None
        if m is None:
            ok.append(False)
            continue
        ok.append(True)

        fp2 = _GEN_2048.GetCountFingerprintAsNumPy(m)
        for k in np.flatnonzero(fp2):
            r2.append(idx)
            c2.append(int(k))
            v2.append(float(fp2[k]))

        mk = MACCSkeys.GenMACCSKeys(m)
        for b in mk.GetOnBits():
            r2.append(idx)
            c2.append(2048 + int(b))
            v2.append(1.0)

        sm_vals = [len(m.GetSubstructMatches(p)) for p in _SMARTS_PATS]
        for j, cnt in enumerate(sm_vals):
            if cnt:
                r2.append(idx)
                c2.append(sm2_off + j)
                v2.append(float(cnt))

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
        denom_c = max(n_c, 1.0)
        d19 = d11 + [
            float(rdMolDescriptors.CalcFractionCSP3(m)),
            float(rdMolDescriptors.CalcNumRings(m)),
            float(rdMolDescriptors.CalcNumAliphaticRings(m)),
            float(rdMolDescriptors.CalcNumRotatableBonds(m)),
            float(Descriptors.MolMR(m)),
            float(Descriptors.ExactMolWt(m)),
            n_o / denom_c,
            n_n / denom_c,
        ]
        for j, dv in enumerate(d19):
            if dv != 0.0 and np.isfinite(dv):
                r2.append(idx)
                c2.append(d2_off + j)
                v2.append(float(dv))

        if need_v1:
            fp1 = _GEN_1024.GetCountFingerprintAsNumPy(m)
            for k in np.flatnonzero(fp1):
                r1.append(idx)
                c1.append(int(k))
                v1.append(float(fp1[k]))
            for j, cnt in enumerate(sm_vals):
                if cnt:
                    r1.append(idx)
                    c1.append(sm1_off + j)
                    v1.append(float(cnt))
            for j, dv in enumerate(d11):
                if dv != 0.0 and np.isfinite(dv):
                    r1.append(idx)
                    c1.append(d1_off + j)
                    v1.append(float(dv))

    return r2, c2, v2, r1, c1, v1, ok


def featurize_union(smis: list[str], need_v1_mask: list[bool]) -> tuple[sparse.csr_matrix, sparse.csr_matrix | None, np.ndarray]:
    n = len(smis)
    chunk_sz = 2000
    tasks = []
    for st in range(0, n, chunk_sz):
        sl = slice(st, min(st + chunk_sz, n))
        tasks.append((smis[sl], any(need_v1_mask[sl])))

    r2_all, c2_all, v2_all = [], [], []
    r1_all, c1_all, v1_all = [], [], []
    ok_all = []
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as ex:
        for ch_idx, (r2, c2, v2, r1, c1, v1, ok) in enumerate(ex.map(_featurize_chunk, tasks)):
            off = ch_idx * chunk_sz
            r2_all.extend(x + off for x in r2)
            c2_all.extend(c2)
            v2_all.extend(v2)
            if r1:
                r1_all.extend(x + off for x in r1)
                c1_all.extend(c1)
                v1_all.extend(v1)
            ok_all.extend(ok)

    dim2 = 2048 + 167 + len(AP_SMARTS) + 19
    dim1 = 1024 + len(AP_SMARTS) + 11
    X2 = sparse.csr_matrix(
        (np.asarray(v2_all, np.float32), (np.asarray(r2_all, np.int32), np.asarray(c2_all, np.int32))),
        shape=(n, dim2),
        dtype=np.float32,
    )
    X1 = (
        sparse.csr_matrix(
            (np.asarray(v1_all, np.float32), (np.asarray(r1_all, np.int32), np.asarray(c1_all, np.int32))),
            shape=(n, dim1),
            dtype=np.float32,
        )
        if r1_all
        else None
    )
    return X2, X1, np.asarray(ok_all, dtype=bool)


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def logloss_np(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-3) -> float:
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def train_lgb(X: sparse.csr_matrix, y: np.ndarray, w: np.ndarray | None = None, trees: int = 300, seed: int = 0) -> lgb.Booster:
    ds = lgb.Dataset(X, label=y.astype(np.float32), weight=w, free_raw_data=False)
    return lgb.train(
        {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.5,
            "seed": seed,
            "num_threads": 4,
            "verbose": -1,
        },
        ds,
        num_boost_round=trees,
    )


def eval_panel(
    ex_keys: list[str],
    ex_obs_list: list[set[str]],
    ex_decoys: list[list[str]],
    smi_to_idx: dict[str, int],
    prob_matrix: np.ndarray,
    adducts: tuple[str, ...],
    w_neg_vec: np.ndarray,
    lam: float,
    logit_shifts: np.ndarray | None = None,
    gamma: float = 1.5,
    clip_eps: float = 1e-3,
) -> dict[str, Any]:
    """Evaluate pairwise win rate, pure MRR@25, and simulated keep1=True MRR@25 across r0 in {2,3,4,5,7,10,15}."""
    r0_list = (2, 3, 4, 5, 7, 10, 15)
    win_rates = []
    pure_mrr = []
    sim_mrr = []
    scored = 0

    P_all = np.clip(prob_matrix.astype(np.float64), clip_eps, 1.0 - clip_eps)
    if logit_shifts is not None:
        # logit_shifts can be (n_adducts,) or (len(ex_keys), n_adducts) for OOF CV
        if logit_shifts.ndim == 1:
            lg = np.log(P_all / (1.0 - P_all)) + logit_shifts[None, :]
            P_all = np.clip(1.0 / (1.0 + np.exp(-lg)), clip_eps, 1.0 - clip_eps)

    for qi, (ik, obs, decs) in enumerate(zip(ex_keys, ex_obs_list, ex_decoys)):
        if len(decs) < 5 or not (obs & set(adducts)):
            continue
        scored += 1
        y = np.array([1.0 if a in obs else 0.0 for a in adducts], dtype=np.float64)
        cands = [ik] + decs[:24]
        idxs = [smi_to_idx[s] for s in cands if s in smi_to_idx]
        if len(idxs) < 6:
            continue
        P = P_all[idxs]
        if logit_shifts is not None and logit_shifts.ndim == 2:
            lg = np.log(P / (1.0 - P)) + logit_shifts[qi][None, :]
            P = np.clip(1.0 / (1.0 + np.exp(-lg)), clip_eps, 1.0 - clip_eps)
        ll = (y[None, :] * np.log(P) + w_neg_vec[None, :] * (1.0 - y[None, :]) * np.log(1.0 - P)).sum(1)

        ll_true = float(ll[0])
        ll_dec = ll[1:]
        win_rates.append(float(np.mean(ll_true > ll_dec)))
        pure_rank = int(np.sum(ll_dec > ll_true)) + 1
        pure_mrr.append(1.0 / pure_rank if pure_rank <= 25 else 0.0)

        # Simulated keep1=True rerank across realistic starting ranks
        mol_sim = []
        for r0 in r0_list:
            if r0 > len(ll):
                continue
            # Put true at index r0-1, decoys in remaining slots (0..len(ll)-1)
            arr = [ll_dec[0]] + list(ll_dec[1 : r0 - 1]) + [ll_true] + list(ll_dec[r0 - 1 :])
            sc = [-gamma * math.log(i + 1) + lam * arr[i] for i in range(len(arr))]
            order = sorted(range(len(arr)), key=lambda i: (-sc[i], i))
            order = [0] + [i for i in order if i != 0]
            new_rank = order.index(r0 - 1) + 1
            mol_sim.append(1.0 / new_rank)
        if mol_sim:
            sim_mrr.append(float(np.mean(mol_sim)))

    base_sim = float(np.mean([1.0 / r for r in r0_list]))
    return {
        "scored": scored,
        "pair_win": round(float(np.mean(win_rates)), 5),
        "pure_mrr25": round(float(np.mean(pure_mrr)), 5),
        "sim_keep1_mrr25": round(float(np.mean(sim_mrr)), 5),
        "sim_delta_vs_base": round(float(np.mean(sim_mrr)) - base_sim, 5),
    }


def main() -> None:
    t0 = time.monotonic()
    out_dir = Path("artifacts/aprior_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    mols_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_mols.parquet")
    f0_mols = mols_df[mols_df["fold_identity"] == 0].reset_index(drop=True)
    eval_f0_keys = set(f0_mols["inchikey14"].astype(str))

    pf = pq.ParquetFile("data/raw/train.parquet")
    ex_smi: dict[str, str] = {}
    ex_adds: dict[str, set[str]] = defaultdict(set)
    ex_spec_adds: dict[str, list[str]] = defaultdict(list)

    # Store per-(lib, ik) adducts + canonical smi per ik
    ik_smi: dict[str, str] = {}
    lib_ik_adds: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
        for lib, ik, smi, add in zip(
            tbl.column("ingest_lib").to_pylist(),
            tbl.column("inchikey14").to_pylist(),
            tbl.column("normalized_smiles").to_pylist(),
            tbl.column("adduct").to_pylist(),
        ):
            if not ik or not smi or not add:
                continue
            if lib == "enveda-np-examples":
                ex_smi[ik] = smi
                ex_adds[ik].add(add)
                ex_spec_adds[ik].append(add)
            else:
                ik_smi.setdefault(ik, smi)
                lib_ik_adds[lib][ik].add(add)

    eval_ex_keys = set(ex_smi.keys())
    exclude_keys = eval_ex_keys | eval_f0_keys
    print(f"[panel] Streamed in {time.monotonic() - t0:.1f}s | ex={len(eval_ex_keys)} | f0={len(eval_f0_keys)}", flush=True)

    # Also load Fold-0 observed adducts for cross-check
    f0_spec_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_spectra.parquet", columns=["inchikey14", "adduct"])
    f0_adds: dict[str, set[str]] = defaultdict(set)
    for ik, add in zip(f0_spec_df["inchikey14"].astype(str), f0_spec_df["adduct"].astype(str)):
        if ik in eval_f0_keys:
            f0_adds[ik].add(add)

    # Load NP-Core isomers from np_superpool_v1 for the 250 enveda-np-examples
    sp = pd.read_parquet("artifacts/np_superpool/np_superpool_v1.parquet", columns=["raw_ik14", "smiles", "exact_mass", "is_np_core"])
    sp = sp[sp["is_np_core"].astype(bool) & sp["smiles"].notna()].sort_values("exact_mass").reset_index(drop=True)
    sp_mass = sp["exact_mass"].to_numpy(dtype=np.float64)
    sp_ik = sp["raw_ik14"].astype(str).to_numpy()
    sp_smi = sp["smiles"].astype(str).to_numpy()

    ex_keys_sorted = sorted(eval_ex_keys)
    ex_decoys: list[list[str]] = []
    rng_iso = np.random.default_rng(7)
    for ik in ex_keys_sorted:
        m = Chem.MolFromSmiles(ex_smi[ik])
        mass = float(Descriptors.ExactMolWt(m))
        tol = mass * 10e-6
        lo = int(np.searchsorted(sp_mass, mass - tol, side="left"))
        hi = int(np.searchsorted(sp_mass, mass + tol, side="right"))
        seen_k = {ik}
        cands = []
        for idx in range(lo, hi):
            k2 = sp_ik[idx]
            if k2 not in seen_k:
                seen_k.add(k2)
                cands.append(sp_smi[idx])
        if len(cands) > 24:
            sel = rng_iso.choice(len(cands), size=24, replace=False)
            cands = [cands[i] for i in sorted(sel)]
        ex_decoys.append(cands)

    # Build deduplicated training pools (excluding exclude_keys)
    rng = np.random.default_rng(0)

    def sample_pool(libs: set[str], req_adds: set[str] | None, cap: int) -> tuple[list[str], dict[str, set[str]]]:
        merged: dict[str, set[str]] = defaultdict(set)
        for lib in libs:
            for ik, adds in lib_ik_adds[lib].items():
                if ik in exclude_keys:
                    continue
                if req_adds is None or (adds & req_adds):
                    merged[ik] |= adds
        keys = np.array(sorted(merged.keys()))
        if len(keys) > cap:
            keys = keys[rng.permutation(len(keys))[:cap]]
        return list(keys), merged

    e180_keys, e180_map = sample_pool({"enveda-180"}, None, 60000)
    na_keys, na_map = sample_pool({"gnps", "mona", "riken", "msdial"}, POS_ADDUCTS, 50000)
    nh4_keys, nh4_map = sample_pool({"mona", "riken", "msdial", "gnps", "spectraverse"}, POS_ADDUCTS, 50000)
    h2o_keys, h2o_map = sample_pool({"msdial", "riken", "gnps", "mona", "pluskal_ms2"}, POS_ADDUCTS, 50000)
    cl_keys, cl_map = sample_pool({"pluskal_ms2", "gnps", "msdial"}, NEG_ADDUCTS, 35000)
    form_keys, form_map = sample_pool({"enveda-180", "pluskal_ms2", "mona", "riken"}, NEG_ADDUCTS, 50000)

    # Mixed pos/neg base pool: e180 60k + other_both up to 25k
    other_both_raw: dict[str, set[str]] = defaultdict(set)
    for lib in ("pluskal_ms2", "mona", "riken", "massbank", "msdial", "gnps"):
        for ik, adds in lib_ik_adds[lib].items():
            if ik not in exclude_keys:
                other_both_raw[ik] |= adds
    ob_keys = np.array(sorted(k for k, a in other_both_raw.items() if (a & POS_ADDUCTS) and (a & NEG_ADDUCTS)))
    if len(ob_keys) > 25000:
        ob_keys = ob_keys[rng.permutation(len(ob_keys))[:25000]]
    ob_keys_list = list(ob_keys)

    # Collect union of SMILES
    smi_set: dict[str, bool] = {}  # smi -> need_v1
    for ik in e180_keys:
        smi_set[ik_smi[ik]] = True
    for ik in ex_keys_sorted:
        smi_set[ex_smi[ik]] = True
    for decs in ex_decoys:
        for s in decs:
            smi_set[s] = True
    for s in f0_mols["smiles"].astype(str):
        smi_set[s] = True
    for ks in (na_keys, nh4_keys, h2o_keys, cl_keys, form_keys, ob_keys_list):
        for ik in ks:
            smi_set.setdefault(ik_smi[ik], False)

    all_smis = sorted(smi_set.keys())
    need_v1 = [smi_set[s] for s in all_smis]
    smi_to_idx = {s: i for i, s in enumerate(all_smis)}
    print(f"[panel] Featurizing {len(all_smis)} unique SMILES (4 workers)...", flush=True)
    tf0 = time.monotonic()
    X2, X1, ok_mask = featurize_union(all_smis, need_v1)
    print(f"[panel] Featurized in {time.monotonic() - tf0:.1f}s", flush=True)

    def idx_of_keys(ks: list[str], smap: dict[str, str]) -> tuple[np.ndarray, list[str]]:
        idxs, kept = [], []
        for ik in ks:
            i = smi_to_idx[smap[ik]]
            if ok_mask[i]:
                idxs.append(i)
                kept.append(ik)
        return np.asarray(idxs, dtype=np.int32), kept

    i_e180, k_e180 = idx_of_keys(e180_keys, ik_smi)
    i_na, k_na = idx_of_keys(na_keys, ik_smi)
    i_nh4, k_nh4 = idx_of_keys(nh4_keys, ik_smi)
    i_h2o, k_h2o = idx_of_keys(h2o_keys, ik_smi)
    i_cl, k_cl = idx_of_keys(cl_keys, ik_smi)
    i_form, k_form = idx_of_keys(form_keys, ik_smi)
    i_ob, k_ob = idx_of_keys(ob_keys_list, ik_smi)

    i_ex = np.asarray([smi_to_idx[ex_smi[ik]] for ik in ex_keys_sorted], dtype=np.int32)
    i_f0 = np.asarray([smi_to_idx[s] for s in f0_mols["smiles"].astype(str)], dtype=np.int32)
    f0_keys_list = list(f0_mols["inchikey14"].astype(str))

    # Train candidate models
    t_train0 = time.monotonic()
    candidates: dict[str, dict[str, tuple[lgb.Booster, np.ndarray, np.ndarray]]] = defaultdict(dict)

    def fit_and_eval(adduct: str, name: str, X_mat: sparse.csr_matrix, tr_idx: np.ndarray, tr_keys: list[str], tr_map: dict[str, set[str]], w: np.ndarray | None = None) -> None:
        y = np.array([1.0 if adduct in tr_map[k] else 0.0 for k in tr_keys], dtype=np.float32)
        m = train_lgb(X_mat[tr_idx], y, w=w, trees=300, seed=0)
        p_ex = m.predict(X_mat[i_ex])
        p_f0 = m.predict(X_mat[i_f0])
        p_all = m.predict(X_mat)
        candidates[adduct][name] = (m, p_ex, p_all)

    # Base4 on e180 v1 & v2
    for a in BASE4:
        fit_and_eval(a, "e180_60k_v1", X1, i_e180, k_e180, e180_map)
        fit_and_eval(a, "e180_60k_v2", X2, i_e180, k_e180, e180_map)

    # Specialized NP pools
    fit_and_eval("[M+Na]+", "na_pos_libs_v2", X2, i_na, k_na, na_map)
    fit_and_eval("[M+NH4]+", "nh4_pos_libs_v2", X2, i_nh4, k_nh4, nh4_map)
    fit_and_eval("[M-H2O+H]+", "h2o_pos_libs_v2", X2, i_h2o, k_h2o, h2o_map)
    fit_and_eval("[M+Cl]-", "cl_neg_libs_v2", X2, i_cl, k_cl, cl_map)
    fit_and_eval("[M+CH2O2-H]-", "formate_neg_mix_v2", X2, i_form, k_form, form_map)

    # e180 + other_both mixed for [M+H]+, [M-H]-, [M+Na]+, [M+CH2O2-H]-
    i_mix = np.concatenate([i_e180, i_ob])
    k_mix = k_e180 + k_ob
    mix_map = {**e180_map, **{k: other_both_raw[k] for k in k_ob}}
    w_mix1 = np.ones(len(i_mix), dtype=np.float32)
    w_mix2 = np.concatenate([np.ones(len(i_e180), np.float32), np.full(len(i_ob), 2.0, np.float32)])
    for a in BASE4:
        fit_and_eval(a, "mix_e180_ob_w1_v2", X2, i_mix, k_mix, mix_map, w=w_mix1)
        fit_and_eval(a, "mix_e180_ob_w2_v2", X2, i_mix, k_mix, mix_map, w=w_mix2)

    train_elapsed = round(time.monotonic() - t_train0, 1)

    # Eval A: Per-adduct ROC AUC & LogLoss
    auc_table: dict[str, Any] = {}
    best_model_name: dict[str, str] = {}
    for a in EXT7:
        auc_table[a] = {}
        y_ex = np.array([1 if a in ex_adds[k] else 0 for k in ex_keys_sorted], dtype=np.int32)
        y_f0 = np.array([1 if a in f0_adds[k] else 0 for k in f0_keys_list], dtype=np.int32)
        best_auc = -1.0
        for name, (m, p_ex, p_all) in candidates[a].items():
            p_f0 = p_all[i_f0]
            auc_ex = roc_auc_np(y_ex, p_ex)
            auc_f0 = roc_auc_np(y_f0, p_f0)
            auc_table[a][name] = {
                "ex_auc": round(auc_ex, 4),
                "ex_logloss": round(logloss_np(y_ex, p_ex), 4),
                "f0_auc": round(auc_f0, 4),
                "f0_logloss": round(logloss_np(y_f0, p_f0), 4),
            }
            if auc_ex > best_auc:
                best_auc = auc_ex
                best_model_name[a] = name

    # Build probability matrices for Eval B
    P_ap1 = np.stack([candidates[a]["e180_60k_v1"][2] for a in BASE4], axis=1)
    P_best6 = np.stack([candidates[a][best_model_name[a]][2] for a in EXT6], axis=1)
    P_best7 = np.stack([candidates[a][best_model_name[a]][2] for a in EXT7], axis=1)
    # Also e180_v2 for Base4 + specialized extras (keeps timsTOF base rates for Base4)
    P_e180_6 = np.stack(
        [candidates[a]["e180_60k_v2"][2] for a in BASE4]
        + [candidates["[M+NH4]+"]["nh4_pos_libs_v2"][2], candidates["[M-H2O+H]+"]["h2o_pos_libs_v2"][2]],
        axis=1,
    )

    # 10-seed 3-spectra/mol subsampled observations for 250 enveda-np-examples
    sub_obs_10: list[list[set[str]]] = []
    for sd in range(10):
        r_s = np.random.default_rng(200 + sd)
        s_list = []
        for ik in ex_keys_sorted:
            sp_list = ex_spec_adds[ik]
            if len(sp_list) <= 3:
                s_list.append(set(sp_list))
            else:
                ch = r_s.choice(len(sp_list), size=3, replace=False)
                s_list.append({sp_list[idx] for idx in ch})
        sub_obs_10.append(s_list)

    ex_obs_full = [ex_adds[k] for k in ex_keys_sorted]

    # 5-fold CV prior-odds logit shift on 250 enveda-np-examples
    def logit(p: float) -> float:
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    folds_ex = np.arange(len(ex_keys_sorted)) % 5
    rng_f = np.random.default_rng(13)
    rng_f.shuffle(folds_ex)
    tr_rates_best6 = np.array([
        float(np.mean(P_best6[i_ex, j])) for j in range(6)  # approx train marginal? Use actual train positive rates below!
    ])
    # Exact train positive rates for best6
    pool_rates = {
        "e180_60k_v1": lambda a: float(np.mean([a in e180_map[k] for k in k_e180])),
        "e180_60k_v2": lambda a: float(np.mean([a in e180_map[k] for k in k_e180])),
        "na_pos_libs_v2": lambda a: float(np.mean([a in na_map[k] for k in k_na])),
        "nh4_pos_libs_v2": lambda a: float(np.mean([a in nh4_map[k] for k in k_nh4])),
        "h2o_pos_libs_v2": lambda a: float(np.mean([a in h2o_map[k] for k in k_h2o])),
        "cl_neg_libs_v2": lambda a: float(np.mean([a in cl_map[k] for k in k_cl])),
        "formate_neg_mix_v2": lambda a: float(np.mean([a in form_map[k] for k in k_form])),
        "mix_e180_ob_w1_v2": lambda a: float(np.mean([a in mix_map[k] for k in k_mix])),
        "mix_e180_ob_w2_v2": lambda a: float(np.mean([a in mix_map[k] for k in k_mix])),
    }
    tr_rates_6 = np.array([pool_rates[best_model_name[a]](a) for a in EXT6], dtype=np.float64)
    oof_shift_6 = np.zeros((len(ex_keys_sorted), 6), dtype=np.float64)
    for f_id in range(5):
        tr_mask = folds_ex != f_id
        va_mask = folds_ex == f_id
        ex_r = np.array([np.mean([1.0 if a in ex_obs_full[i] else 0.0 for i in np.flatnonzero(tr_mask)]) for a in EXT6])
        sh = np.array([logit(float(ex_r[j])) - logit(float(tr_rates_6[j])) for j in range(6)], dtype=np.float64)
        oof_shift_6[va_mask] = sh

    def run_both(P_mat: np.ndarray, adds: tuple[str, ...], w_neg_vec: np.ndarray, lam: float, shifts: np.ndarray | None = None) -> dict[str, Any]:
        full_res = eval_panel(ex_keys_sorted, ex_obs_full, ex_decoys, smi_to_idx, P_mat, adds, w_neg_vec, lam, shifts)
        sub_res = [eval_panel(ex_keys_sorted, s_obs, ex_decoys, smi_to_idx, P_mat, adds, w_neg_vec, lam, shifts) for s_obs in sub_obs_10]
        return {
            "full": full_res,
            "sub3_mean": {
                "pair_win": round(float(np.mean([x["pair_win"] for x in sub_res])), 5),
                "pure_mrr25": round(float(np.mean([x["pure_mrr25"] for x in sub_res])), 5),
                "sim_keep1_mrr25": round(float(np.mean([x["sim_keep1_mrr25"] for x in sub_res])), 5),
                "sim_delta_vs_base": round(float(np.mean([x["sim_delta_vs_base"] for x in sub_res])), 5),
            },
        }

    rerank_table: dict[str, Any] = {
        "ap1_exact_lam0.5": run_both(P_ap1, BASE4, np.ones(4), 0.5),
        "e180_base4_plus_nh4_h2o_sym_lam0.5": run_both(P_e180_6, EXT6, np.ones(6), 0.5),
        "best6_sym_lam0.5": run_both(P_best6, EXT6, np.ones(6), 0.5),
        "best7_sym_lam0.5": run_both(P_best7, EXT7, np.ones(7), 0.5),
        "best6_oof_cal_sym_lam0.5": run_both(P_best6, EXT6, np.ones(6), 0.5, oof_shift_6),
    }

    # Split w_neg grid on P_best6 and P_e180_6
    # Mode adducts: [M+H]+, [M-H]- (indices 0, 1); Rare adducts: [M+CH2O2-H]-, [M+Na]+, [M+NH4]+, [M-H2O+H]+ (indices 2,3,4,5)
    for wm, wr in ((1.0, 0.5), (1.0, 0.25), (1.0, 0.0), (0.7, 0.3), (0.5, 0.25), (0.5, 0.0), (0.3, 0.3), (0.0, 0.0)):
        wv6 = np.array([wm, wm, wr, wr, wr, wr], dtype=np.float64)
        for lam in (0.35, 0.5, 0.65):
            rerank_table[f"best6_wm{wm}_wr{wr}_lam{lam}"] = run_both(P_best6, EXT6, wv6, lam)
            if lam == 0.5 and (wm, wr) in ((1.0, 0.25), (1.0, 0.0), (0.5, 0.0), (0.3, 0.3)):
                rerank_table[f"e180_6_wm{wm}_wr{wr}_lam{lam}"] = run_both(P_e180_6, EXT6, wv6, lam)

    report = {
        "n_unique_smiles": len(all_smis),
        "n_eval_ex_with_ge5_isomers": sum(1 for d in ex_decoys if len(d) >= 5),
        "train_all_candidates_s": train_elapsed,
        "best_model_per_adduct": best_model_name,
        "auc_table": auc_table,
        "rerank_table": rerank_table,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "enveda_panel_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[panel] Done in {report['elapsed_s']}s -> {out_dir / 'enveda_panel_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
