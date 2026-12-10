"""Memory-safe offline A/B audit of NPX 1.0 vs NPX 2.0, E180X 1.2 table coverage, and APRIOR adduct rates."""

from __future__ import annotations

import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from scipy import sparse

RDLogger.DisableLog("rdApp.*")


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos = y_t == 1
    neg = y_t == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_s, kind="mergesort")
    ranks = np.empty_like(y_s)
    ranks[order] = np.arange(1, len(y_s) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _featurize_sparse(smiles_list: list[str], fp_bits: int, with_maccs: bool) -> sparse.csr_matrix:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_bits)
    HAL = {"F", "Cl", "Br", "I"}
    blocks, buf = [], []
    for smi in smiles_list:
        try:
            m = Chem.MolFromSmiles(str(smi))
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            atoms = [a.GetSymbol() for a in m.GetAtoms()]
            heavy = max(1, m.GetNumHeavyAtoms())
            nC = atoms.count("C")
            d = [
                Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
                rdMolDescriptors.CalcFractionCSP3(m), rdMolDescriptors.CalcNumRings(m),
                rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcNumAliphaticRings(m),
                rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
                rdMolDescriptors.CalcNumAmideBonds(m), rdMolDescriptors.CalcNumRotatableBonds(m),
                heavy, atoms.count("N") / heavy, atoms.count("O") / heavy, atoms.count("S"),
                sum(a in HAL for a in atoms), atoms.count("O") / max(1, nC), atoms.count("N") / max(1, nC),
                len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
            ]
            parts = [np.asarray(gen.GetCountFingerprintAsNumPy(m), dtype=np.float32)]
            if with_maccs:
                parts.append(np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.float32)[:167])
            parts.append(np.asarray(d, dtype=np.float32))
            buf.append(np.concatenate(parts))
            if len(buf) >= 5000:
                blocks.append(sparse.csr_matrix(np.stack(buf)))
                buf.clear()
        except Exception:
            continue
    if buf:
        blocks.append(sparse.csr_matrix(np.stack(buf)))
    return sparse.vstack(blocks, format="csr")


def _eval_cls(probs_pos: np.ndarray, probs_neg: np.ndarray) -> dict[str, float]:
    y = np.concatenate([np.ones(len(probs_pos)), np.zeros(len(probs_neg))])
    s = np.concatenate([probs_pos, probs_neg])
    return {
        "auc": round(_roc_auc(y, s), 4),
        "median_p": round(float(np.median(probs_pos)), 4),
        "share_p_gt_0_5": round(float((probs_pos > 0.5).mean()), 4),
        "false_neg_lt_0_02": round(float((probs_pos < 0.02).mean()), 4),
    }


def main() -> None:
    t0 = time.time()
    out_dir = Path("artifacts/npx_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stream train.parquet row-group by row-group (< 150 MB RAM)
    ex_map: dict[str, str] = {}
    e180_map: dict[str, str] = {}
    lib_sets: dict[str, set[str]] = defaultdict(set)
    solo_smiles: dict[str, str] = {}
    adduct_sets_ex: dict[str, set[str]] = defaultdict(set)
    adduct_sets_e180: dict[str, set[str]] = defaultdict(set)

    pf = pq.ParquetFile("data/raw/train.parquet")
    for rg_i in range(pf.num_row_groups):
        tb = pf.read_row_group(rg_i, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
        libs = tb["ingest_lib"].to_pylist()
        iks = tb["inchikey14"].to_pylist()
        smis = tb["normalized_smiles"].to_pylist()
        adds = tb["adduct"].to_pylist()
        for lib, ik, smi, add in zip(libs, iks, smis, adds):
            if not ik or not smi:
                continue
            lib_sets[ik].add(lib)
            if lib == "enveda-np-examples":
                ex_map.setdefault(ik, smi)
                if add:
                    adduct_sets_ex[ik].add(add)
            elif lib == "enveda-180":
                e180_map.setdefault(ik, smi)
                if add:
                    adduct_sets_e180[ik].add(add)
            elif lib in ("pluskal_ms2", "drug_plus"):
                solo_smiles.setdefault(ik, smi)
        del tb
    gc.collect()
    print(f"[audit] Streamed train.parquet in {time.time()-t0:.1f}s (e180={len(e180_map)}, ex={len(ex_map)})", flush=True)

    adduct_audit = {}
    for name, aset in (("enveda-np-examples", adduct_sets_ex), ("enveda-180", adduct_sets_e180)):
        n_m = max(1, len(aset))
        adduct_audit[name] = {
            "n_mols": n_m,
            **{a: round(sum(a in s for s in aset.values()) / n_m, 4) for a in ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M-H2O+H]+", "[M+NH4]+", "[M+Cl]-")},
        }

    # 2. Load NP tables & Fold-0 benchmark
    nat_df = pd.read_parquet("artifacts/prior_dl/np/natural_products.parquet", columns=["ik14", "smiles"]).dropna().drop_duplicates("ik14")
    pm_df = pd.read_parquet("artifacts/poolprobe/pool_meta.parquet", columns=["key", "src"])
    sp_df = pd.read_parquet(
        "artifacts/np_superpool/np_superpool_v1.parquet",
        columns=["scorer_key", "smiles", "is_np_core", "is_multicomponent"],
    )
    sp_np = sp_df.loc[(sp_df["is_np_core"] == 1) & (~sp_df["is_multicomponent"].astype(bool)), ["scorer_key", "smiles"]].drop_duplicates("scorer_key")
    f0_df = pd.read_parquet("artifacts/np_benchmark/np_class2_strict_mols.parquet", columns=["scorer_key", "smiles", "fold_identity"])
    f0_df = f0_df.loc[f0_df["fold_identity"] == 0].drop_duplicates("scorer_key")

    table_v1 = set(nat_df["ik14"]) | set(ex_map) | set(pm_df.loc[pm_df["src"] >= 2, "key"])
    table_v2 = table_v1 | set(sp_np["scorer_key"])
    e180_keys = set(e180_map)
    ex_keys = set(ex_map)
    f0_keys = set(f0_df["scorer_key"])

    table_audit = {
        "table_v1_keys": len(table_v1),
        "table_v2_keys": len(table_v2),
        "delta_keys": len(table_v2 - table_v1),
        "ex_cov_v1": round(len(ex_keys & table_v1) / len(ex_keys), 4),
        "ex_cov_v2": round(len(ex_keys & table_v2) / len(ex_keys), 4),
        "f0_cov_v1": round(len(f0_keys & table_v1) / len(f0_keys), 4),
        "f0_cov_v2": round(len(f0_keys & table_v2) / len(f0_keys), 4),
        "e180_overlap_v1_pct": round(100.0 * len(e180_keys & table_v1) / len(e180_keys), 4),
        "e180_overlap_v2_pct": round(100.0 * len(e180_keys & table_v2) / len(e180_keys), 4),
    }

    excl_keys = ex_keys | f0_keys
    nat_clean = nat_df[~nat_df["ik14"].isin(excl_keys)]
    sp_np_clean = sp_np[~sp_np["scorer_key"].isin(excl_keys)]

    e180_clean_smis = [smi for ik, smi in e180_map.items() if ik not in table_v2]
    solo_syn_smis = [solo_smiles[ik] for ik, ls in lib_sets.items() if (ls <= {"pluskal_ms2"} or ls <= {"drug_plus"}) and ik not in table_v2 and ik in solo_smiles]

    rng = np.random.default_rng(42)
    perm_e180 = rng.permutation(len(e180_clean_smis))
    e180_eval_smi = [e180_clean_smis[i] for i in perm_e180[:2000]]
    e180_train_smis = [e180_clean_smis[i] for i in perm_e180[2000:]]

    ex_smi = list(ex_map.values())
    f0_smi = f0_df["smiles"].tolist()
    pos1_smi = nat_clean.sample(27000, random_state=0)["smiles"].tolist()
    neg1_smi = [e180_train_smis[i] for i in rng.choice(len(e180_train_smis), size=27000, replace=False)]

    nat_union = pd.concat([
        nat_clean[["ik14", "smiles"]].rename(columns={"ik14": "k"}),
        sp_np_clean[["scorer_key", "smiles"]].rename(columns={"scorer_key": "k"}),
    ]).drop_duplicates("k")
    pos2_smi = nat_union.sample(52000, random_state=42)["smiles"].tolist()
    syn_pool = e180_train_smis + solo_syn_smis
    neg2_smi = [syn_pool[i] for i in rng.choice(len(syn_pool), size=min(52000, len(syn_pool)), replace=False)]

    del nat_df, pm_df, sp_df, sp_np, f0_df, nat_clean, sp_np_clean, nat_union, lib_sets, solo_smiles, ex_map, e180_map, adduct_sets_ex, adduct_sets_e180, e180_clean_smis, e180_train_smis, solo_syn_smis, syn_pool
    gc.collect()
    print(f"[audit] Sampled SMILES, starting sparse NPX 1.0 ({time.time()-t0:.1f}s)...", flush=True)

    # 3. NPX 1.0 baseline (25k vs 25k, 1024+19, 300 trees)
    X1_p = _featurize_sparse(pos1_smi, 1024, False)
    X1_n = _featurize_sparse(neg1_smi, 1024, False)
    X1 = sparse.vstack([X1_p, X1_n], format="csr")
    y1 = np.concatenate([np.ones(X1_p.shape[0]), np.zeros(X1_n.shape[0])])
    perm1 = rng.permutation(len(y1))
    X1, y1 = X1[perm1], y1[perm1]
    hold1 = 4000
    m1 = lgb.train(
        {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 40,
         "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 0, "n_jobs": 4, "verbose": -1},
        lgb.Dataset(X1[hold1:], label=y1[hold1:]), num_boost_round=300,
    )
    X1_ex = _featurize_sparse(ex_smi, 1024, False)
    X1_f0 = _featurize_sparse(f0_smi, 1024, False)
    X1_e180 = _featurize_sparse(e180_eval_smi, 1024, False)
    npx1_res = {
        "holdout_auc": round(_roc_auc(y1[:hold1], m1.predict(X1[:hold1])), 4),
        "enveda_np_examples": _eval_cls(m1.predict(X1_ex), m1.predict(X1_e180)),
        "fold0_unseen_np": _eval_cls(m1.predict(X1_f0), m1.predict(X1_e180)),
    }
    del X1, X1_p, X1_n, m1, X1_ex, X1_f0, X1_e180
    gc.collect()
    print(f"[audit] NPX 1.0 done ({time.time()-t0:.1f}s), starting sparse NPX 2.0...", flush=True)

    # 4. NPX 2.0 candidate (50k vs 50k, 2048+MACCS+19, 2-seed 400 trees)
    X2_p = _featurize_sparse(pos2_smi, 2048, True)
    X2_n = _featurize_sparse(neg2_smi, 2048, True)
    X2 = sparse.vstack([X2_p, X2_n], format="csr")
    y2 = np.concatenate([np.ones(X2_p.shape[0]), np.zeros(X2_n.shape[0])])
    perm2 = rng.permutation(len(y2))
    X2, y2 = X2[perm2], y2[perm2]
    hold2 = 4000
    dtrain2 = lgb.Dataset(X2[hold2:], label=y2[hold2:])
    models2 = [
        lgb.train(
            {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 40,
             "feature_fraction": 0.4, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": sd, "n_jobs": 4, "verbose": -1},
            dtrain2, num_boost_round=400,
        )
        for sd in (0, 1)
    ]
    X2_ex = _featurize_sparse(ex_smi, 2048, True)
    X2_f0 = _featurize_sparse(f0_smi, 2048, True)
    X2_e180 = _featurize_sparse(e180_eval_smi, 2048, True)
    p2_hold = np.mean([m.predict(X2[:hold2]) for m in models2], axis=0)
    p2_ex = np.mean([m.predict(X2_ex) for m in models2], axis=0)
    p2_f0 = np.mean([m.predict(X2_f0) for m in models2], axis=0)
    p2_e180 = np.mean([m.predict(X2_e180) for m in models2], axis=0)
    npx2_res = {
        "holdout_auc": round(_roc_auc(y2[:hold2], p2_hold), 4),
        "enveda_np_examples": _eval_cls(p2_ex, p2_e180),
        "fold0_unseen_np": _eval_cls(p2_f0, p2_e180),
    }

    report: dict[str, Any] = {
        "table_audit": table_audit,
        "adduct_audit": adduct_audit,
        "npx_1_0": npx1_res,
        "npx_2_0": npx2_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "offline_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
