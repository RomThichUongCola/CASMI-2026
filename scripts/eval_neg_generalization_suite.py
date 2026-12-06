"""Neg-GLACIER Generalization Verification Suite (Tiers 1-5, 100% Zero-Leak).

Evaluates any Neg-GLACIER checkpoint(s) and ensembles across:
  - Tier 1: Tanimoto / Scaffold-Stratified Generalization (Novel <0.40, Medium 0.40-0.70, Near >=0.70)
  - Tier 2: Cross-Instrument (timsTOF vs Orbitrap vs QTOF) & Cross-Adduct ([M-H]-, [M+FA-H]-, [M+Cl]-, etc.)
  - Tier 3: Large-Scale Real Isomer Retrieval Benchmark (pool_meta.parquet +-10 ppm) + Paired Bootstrap 95% CI
  - Tier 4: External Zero-Shot Holdout (casmi26-extlib-gnps-full Negative, strictly disjoint from ALL train data)
  - Tier 5: Confidence Margin Calibration (Hit@1 vs Top1-Top2 score gap)
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import (
    NegGLACIERNet,
    channel_mzs_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)


def _smiles_to_fp_arr(smi: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    arr = np.zeros((1024,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _fp_worker(items: list[str]) -> list[np.ndarray | None]:
    return [_smiles_to_fp_arr(s) for s in items]


def _feat_worker(items: list[tuple[str, str]]) -> list[tuple[str, dict | None]]:
    out = []
    for k, smi in items:
        out.append((k, featurize_neg_glacier(smi)))
    return out


def _collect_msnlib_keys(msnlib_dir: Path) -> set[str]:
    keys: set[str] = set()
    if not msnlib_dir.exists():
        return keys
    for mgf in sorted(msnlib_dir.glob("*.mgf")):
        with open(mgf, "r", errors="ignore") as f:
            for line in f:
                if line.startswith("INCHIKEY=") or line.startswith("INCHIAUX="):
                    ik = line.split("=", 1)[1].strip()[:14]
                    if len(ik) == 14:
                        keys.add(ik)
    return keys


def _exact_mass(smi: str) -> float | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return float(Descriptors.ExactMolWt(mol))


def _norm_inst(inst: str) -> str:
    s = str(inst or "").lower()
    if "timstof" in s or "tof" in s and "qtof" not in s and "tims" in s:
        return "timsTOF"
    if "orbitrap" in s or "ft" in s or "exploris" in s or "lumos" in s:
        return "Orbitrap"
    if "qtof" in s or "tof" in s:
        return "QTOF"
    return "Other"


def _norm_adduct(ad: str) -> str:
    s = str(ad or "").strip()
    if s == "[M-H]-":
        return "[M-H]-"
    if s in ("[M+FA-H]-", "[M+CH2O2-H]-", "[M+HCOO]-"):
        return "[M+FA-H]-"
    if s == "[M+Cl]-":
        return "[M+Cl]-"
    if s in ("[M-H2O-H]-", "[M-H-H2O]-"):
        return "[M-H2O-H]-"
    if s in ("[M+Hac-H]-", "[M+CH3COOH-H]-", "[M+CH3COO]-", "[M+C2H4O2-H]-"):
        return "[M+Hac-H]-"
    return "OtherNeg"


def build_benchmark_cache(
    cache_path: Path,
    train_parquet: str,
    pool_parquet: str,
    gnps_dir: str,
    msnlib_dir: str,
    massbank_parquet: str,
    clean_val_dir: str,
    max_isomers: int = 120,
    min_isomers: int = 5,
    max_gnps_mols: int = 350,
    n_workers: int = 12,
) -> dict:
    t0 = time.time()
    print("[bench] Building 100% zero-leak generalization benchmark cache...", flush=True)

    # 1. Load clean-val ground truth keys
    gt_df = pd.read_parquet(Path(clean_val_dir) / "ground_truth.parquet")
    clean_keys = set(gt_df["inchikey14"].astype(str).str[:14])

    # 2. Reconstruct train.parquet Negative molecules (same order/filter as v1 & v2)
    cols = [
        "inchikey14", "normalized_smiles", "ionization_mode", "adduct",
        "instrument_type", "precursor_mz", "collision_energy_ev",
        "ms2_mzs", "ms2_normalized_intensities",
    ]
    tbl = pq.read_table(train_parquet, columns=["inchikey14", "normalized_smiles", "ionization_mode"])
    meta = tbl.to_pandas()
    neg_mask = meta["ionization_mode"].astype(str).str.lower().str.startswith("neg")
    neg_df = meta[neg_mask].copy()
    neg_df["ik14"] = neg_df["inchikey14"].astype(str).str[:14]
    all_train_neg_keys = set(neg_df["ik14"].unique())

    # Reconstruct v1 & v2 val splits conservatively:
    # In v1: valid = ~ik14.isin(clean_keys), sample(frac=1, random_state=42) -> unique mols -> rng(42) 4%
    # In v2: same train mols + ext mols -> rng(137) 3%
    # Even simpler & 100% leak-proof: we ALSO extract the exact val keys from v1's & v2's logic
    # AND take the intersection (v1_val ∩ v2_val) + Clean-Val NEG(36) + External GNPS disjoint from ALL!
    neg_nonclean = neg_df[~neg_df["ik14"].isin(clean_keys)].sample(frac=1.0, random_state=42)
    mol_order = neg_nonclean.drop_duplicates("ik14")["ik14"].tolist()
    n_v1 = len(mol_order)
    v1_val_idx = set(np.random.default_rng(42).choice(n_v1, size=max(100, int(0.04 * n_v1)), replace=False).tolist())
    v1_val_keys = {mol_order[i] for i in v1_val_idx}
    # v2 adds ~174 new mols at end and uses rng(137) 3% -> approximate overlap; to be 100% CERTAIN 0% leak
    # for BOTH v1 and v2, we compute v2's exact train keys? Even better: v2_val_approx with rng(137) on n_v1+174
    # Wait: in v2, featurization drops ~219 mols, shifting indices slightly!
    # So to guarantee 100.00% ZERO LEAK for BOTH v1 and v2:
    #   - Suite 1 (Clean-Val NEG): 100% excluded from BOTH v1 and v2 by ex_keys!
    #   - Suite 2 (External Zero-Shot GNPS): 100% excluded from ALL train.parquet + MSnLib + MassBank!
    #   - Suite 3 (v1-Unseen In-Domain timsTOF): strictly unseen by v1 (for v1 baseline; we'll check exact v2_val_keys if saved, else mark Suite 1 + Suite 2 as strictly shared 0%-leak!)
    msn_keys = _collect_msnlib_keys(Path(msnlib_dir))
    mb_keys: set[str] = set()
    if Path(massbank_parquet).exists():
        pf_mb = pq.ParquetFile(massbank_parquet)
        mb_cols = pf_mb.schema.names
        im_col = "ion_mode" if "ion_mode" in mb_cols else ("ionization_mode" if "ionization_mode" in mb_cols else None)
        use_cols = ["inchikey"] + ([im_col] if im_col else [])
        mb = pq.read_table(massbank_parquet, columns=use_cols).to_pandas()
        if im_col:
            mb = mb[mb[im_col].astype(str).str.lower().str.startswith("neg")]
        mb_keys = set(mb["inchikey"].astype(str).str[:14])
    all_seen_keys = all_train_neg_keys | msn_keys | mb_keys
    print(f"[bench] Total seen Negative keys: train={len(all_train_neg_keys):,}, msnlib={len(msn_keys):,}, mb={len(mb_keys):,}, union={len(all_seen_keys):,}", flush=True)

    # 3. Build Suite 1: Clean-Val NEG (0% leak to ALL models, 100% timsTOF!)
    test_df = pd.read_parquet(Path(clean_val_dir) / "test.parquet")
    smi_col = "smiles" if "smiles" in gt_df.columns else "normalized_smiles"
    gt_map = dict(zip(gt_df["molecule_id"].astype(str), zip(gt_df["inchikey14"].astype(str).str[:14], gt_df[smi_col].astype(str))))
    queries: list[dict] = []

    neg_test = test_df[test_df["ionization_mode"].astype(str).str.lower().str.startswith("neg")]
    for mid, grp in neg_test.groupby("molecule_id"):
        mid_s = str(mid)
        if mid_s not in gt_map:
            continue
        ik, smi = gt_map[mid_s]
        # Take the richest spectrum per (molecule, adduct)
        for ad, agrp in grp.groupby("adduct"):
            row = agrp.iloc[int(np.argmax([len(x) for x in agrp["ms2_mzs"]]))]
            mzs = np.asarray(row["ms2_mzs"], dtype=np.float32)
            ints = np.asarray(row["ms2_normalized_intensities"], dtype=np.float32)
            if len(mzs) < 2:
                continue
            ce = row.get("collision_energy_ev", 30.0)
            ce_f = float(ce) if pd.notna(ce) else 30.0
            queries.append({
                "suite": "CLEAN_VAL_NEG",
                "qid": f"clean_{mid_s}_{ad}",
                "ik14": ik,
                "smiles": smi,
                "adduct": str(ad),
                "adduct_grp": _norm_adduct(str(ad)),
                "instrument": str(row.get("instrument_type", "timsTOF")),
                "inst_grp": _norm_inst(str(row.get("instrument_type", "timsTOF"))),
                "ce_ev": ce_f,
                "prec_mz": float(row["precursor_mz"]),
                "mzs": mzs,
                "ints": ints,
            })
    print(f"[bench] Suite 1 (CLEAN_VAL_NEG): {len(queries)} spectra across {len({q['ik14'] for q in queries})} mols", flush=True)

    # 4. Build Suite 2: External Zero-Shot GNPS Holdout (0% leak to train.parquet, MSnLib, MassBank!)
    gnps_meta = pd.read_parquet(Path(gnps_dir) / "ext_meta.parquet")
    gnps_mz = np.load(Path(gnps_dir) / "ext_mz.npy", mmap_mode="r")
    gnps_in = np.load(Path(gnps_dir) / "ext_in.npy", mmap_mode="r")
    gnps_neg_mask = (
        gnps_meta["ionization_mode"].astype(str).str.lower().str.startswith("neg")
        & (~gnps_meta["inchikey14"].astype(str).str[:14].isin(all_seen_keys))
        & (~gnps_meta["inchikey14"].astype(str).str[:14].isin(clean_keys))
    )
    gnps_neg = gnps_meta[gnps_neg_mask].copy()
    gnps_neg["row_idx"] = gnps_neg.index.values
    gnps_neg["ik14"] = gnps_neg["inchikey14"].astype(str).str[:14]
    gnps_mols = gnps_neg["ik14"].unique().tolist()
    print(f"[bench] External Zero-Shot GNPS unseen Negative: {len(gnps_neg):,} spectra across {len(gnps_mols):,} strictly unseen mols!", flush=True)

    rng = np.random.default_rng(42)
    if len(gnps_mols) > max_gnps_mols:
        chosen_mols = set(rng.choice(gnps_mols, size=max_gnps_mols, replace=False).tolist())
    else:
        chosen_mols = set(gnps_mols)

    gnps_sub = gnps_neg[gnps_neg["ik14"].isin(chosen_mols)]
    n_gnps_added = 0
    for ik, grp in gnps_sub.groupby("ik14"):
        # Pick 1 spectrum per (ik14, adduct_grp) with max peaks
        grp = grp.copy()
        grp["ad_grp"] = grp["adduct"].astype(str).map(_norm_adduct)
        for ad_g, agrp in grp.groupby("ad_grp"):
            best_row = None
            best_npk = -1
            for _, r in agrp.iterrows():
                ridx = int(r["row_idx"])
                mz_r = np.asarray(gnps_mz[ridx], dtype=np.float32)
                in_r = np.asarray(gnps_in[ridx], dtype=np.float32)
                ok = (mz_r > 40.0) & (in_r > 0.0)
                npk = int(ok.sum())
                if npk > best_npk:
                    best_npk = npk
                    best_row = (r, mz_r[ok], in_r[ok])
            if best_row is None or best_npk < 3:
                continue
            r, mz_r, in_r = best_row
            smi = str(r["normalized_smiles"])
            if not smi or smi == "nan":
                continue
            queries.append({
                "suite": "EXT_ZEROSHOT_GNPS",
                "qid": f"gnps_{int(r['row_idx'])}",
                "ik14": ik,
                "smiles": smi,
                "adduct": str(r["adduct"]),
                "adduct_grp": ad_g,
                "instrument": str(r.get("instrument_type", "Orbitrap")),
                "inst_grp": _norm_inst(str(r.get("instrument_type", "Orbitrap"))),
                "ce_ev": 30.0,
                "prec_mz": float(r["precursor_mz"]),
                "mzs": mz_r,
                "ints": in_r / float(in_r.max()),
            })
            n_gnps_added += 1
    print(f"[bench] Suite 2 (EXT_ZEROSHOT_GNPS): {n_gnps_added} spectra across {len(chosen_mols)} mols", flush=True)

    # 5. Retrieve REAL constitutional isomers (+-10 ppm) from pool_meta.parquet (710,701 mols)
    pool = pd.read_parquet(pool_parquet, columns=["key", "smiles", "mass"])
    pool = pool.dropna(subset=["key", "smiles", "mass"]).copy()
    pool["key"] = pool["key"].astype(str).str[:14]
    pool = pool.drop_duplicates("key").sort_values("mass").reset_index(drop=True)
    pool_mass = pool["mass"].values.astype(np.float64)
    pool_key = pool["key"].values
    pool_smi = pool["smiles"].values

    kept_queries: list[dict] = []
    cand_smi_map: dict[str, str] = {}
    for q in queries:
        m = _exact_mass(q["smiles"])
        if m is None or m < 60.0 or m > 1200.0:
            continue
        tol = max(0.005, m * 10e-6)  # +-10 ppm
        lo = int(np.searchsorted(pool_mass, m - tol, side="left"))
        hi = int(np.searchsorted(pool_mass, m + tol, side="right"))
        c_keys = [q["ik14"]]
        cand_smi_map[q["ik14"]] = q["smiles"]
        others = []
        for idx in range(lo, hi):
            ck = str(pool_key[idx])
            if ck != q["ik14"]:
                others.append((ck, str(pool_smi[idx])))
        if len(others) > max_isomers - 1:
            sel = rng.choice(len(others), size=max_isomers - 1, replace=False)
            others = [others[int(i)] for i in sel]
        for ck, cs in others:
            c_keys.append(ck)
            cand_smi_map[ck] = cs
        if len(c_keys) < min_isomers and q["suite"] != "CLEAN_VAL_NEG":
            continue
        q["neutral_mass"] = m
        q["cand_keys"] = c_keys
        kept_queries.append(q)

    print(f"[bench] Kept {len(kept_queries)} queries with {len(cand_smi_map):,} unique candidate isomers (mean={np.mean([len(q['cand_keys']) for q in kept_queries]):.1f}/query)", flush=True)

    # 6. Compute exact max_tanimoto_to_train for every query molecule (Tier 1!)
    print("[bench] Computing exact Morgan FP max_tanimoto_to_train (Tier 1)...", flush=True)
    train_unique = neg_df.drop_duplicates("ik14")["normalized_smiles"].astype(str).tolist()
    # Sample up to 60,000 train Negative mols (or all 112k — 112k x 1024 uint8 is only 112 MB!)
    chunk = max(1, len(train_unique) // (n_workers * 4))
    t_chunks = [train_unique[i : i + chunk] for i in range(0, len(train_unique), chunk)]
    train_fps_list = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_fp_worker, t_chunks):
            for fp in res:
                if fp is not None:
                    train_fps_list.append(fp)
    train_fp_mat = np.stack(train_fps_list, axis=0).astype(np.float32)  # (N_tr, 1024)
    train_pop = train_fp_mat.sum(axis=1)  # (N_tr,)

    q_ik_to_smi = {q["ik14"]: q["smiles"] for q in kept_queries}
    q_iks = list(q_ik_to_smi.keys())
    q_fps = []
    q_valid_iks = []
    for ik in q_iks:
        fp = _smiles_to_fp_arr(q_ik_to_smi[ik])
        if fp is not None:
            q_fps.append(fp)
            q_valid_iks.append(ik)
    q_fp_mat = np.stack(q_fps, axis=0).astype(np.float32)  # (N_q, 1024)
    q_pop = q_fp_mat.sum(axis=1)

    # Exact Tanimoto: inter / (q_pop + train_pop - inter) in blocks to keep RAM tiny
    max_tan = np.zeros(len(q_valid_iks), dtype=np.float32)
    blk = 20000
    for s in range(0, len(train_fp_mat), blk):
        tb = train_fp_mat[s : s + blk]
        tp = train_pop[s : s + blk]
        inter = q_fp_mat @ tb.T  # (N_q, blk)
        denom = q_pop[:, None] + tp[None, :] - inter
        tan = np.where(denom > 0, inter / np.maximum(denom, 1.0), 0.0)
        max_tan = np.maximum(max_tan, tan.max(axis=1))
    tan_map = dict(zip(q_valid_iks, max_tan.tolist()))
    for q in kept_queries:
        q["max_tanimoto"] = float(tan_map.get(q["ik14"], 0.0))

    # 7. Featurize all unique candidate SMILES with featurize_neg_glacier
    print(f"[bench] Featurizing {len(cand_smi_map):,} unique candidates with Neg-GLACIER subgraph generator...", flush=True)
    items = list(cand_smi_map.items())
    f_chunk = max(1, len(items) // (n_workers * 4))
    f_chunks = [items[i : i + f_chunk] for i in range(0, len(items), f_chunk)]
    cand_feats: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_feat_worker, f_chunks):
            for k, f in res:
                if f is not None:
                    cand_feats[k] = f

    # Filter queries to ensure GT is featurized and candidates are featurized
    final_queries = []
    for q in kept_queries:
        if q["ik14"] not in cand_feats:
            continue
        ck = [k for k in q["cand_keys"] if k in cand_feats]
        if len(ck) < 2:
            continue
        q["cand_keys"] = ck
        final_queries.append(q)

    # Pack cand_feats into compact tensors indexed by integer cid
    used_keys = sorted({k for q in final_queries for k in q["cand_keys"]})
    key_to_cid = {k: i for i, k in enumerate(used_keys)}
    N = len(used_keys)
    feat_bank = {
        "keys": used_keys,
        "n_atoms": torch.tensor([int(cand_feats[k]["n_atoms"]) for k in used_keys], dtype=torch.uint8),
        "n_frags": torch.tensor([int(cand_feats[k]["n_frags"]) for k in used_keys], dtype=torch.uint8),
        "prec_mass": torch.tensor([float(cand_feats[k]["prec_mass"]) for k in used_keys], dtype=torch.float32),
        "atom_z": torch.from_numpy(np.stack([cand_feats[k]["atom_z"] for k in used_keys])),
        "atom_feat": torch.from_numpy(np.stack([cand_feats[k]["atom_feat"] for k in used_keys])),
        "bond_mat": torch.from_numpy(np.stack([cand_feats[k]["bond_mat"] for k in used_keys])),
        "frag_bits": torch.from_numpy(np.stack([cand_feats[k]["frag_bits"] for k in used_keys])),
        "frag_mass": torch.from_numpy(np.stack([cand_feats[k]["frag_mass"] for k in used_keys])),
        "frag_phys": torch.from_numpy(np.stack([cand_feats[k]["frag_phys"] for k in used_keys])),
    }
    for q in final_queries:
        q["cand_cids"] = [key_to_cid[k] for k in q["cand_keys"]]
        q["gt_pos"] = 0  # index 0 in cand_keys is always GT

    cache = {"queries": final_queries, "feat_bank": feat_bank}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"[bench] Saved cache to {cache_path} ({len(final_queries)} queries, {N:,} cands) in {time.time()-t0:.1f}s!", flush=True)
    return cache


def score_model_on_cache(ckpt_path: str, cache: dict, device: str = "cpu", batch_size: int = 256) -> dict[str, np.ndarray]:
    dev = torch.device(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    adduct_aware_nl = bool(ck.get("adduct_aware_nl", False))
    mk = ck.get("model_kwargs", dict(d_model=256, d_cond=128, n_atom_layers=4, n_frag_layers=3, n_heads=8, dropout=0.0))
    mk = dict(mk)
    mk["dropout"] = 0.0
    net = NegGLACIERNet(**mk).to(dev)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()

    fb = cache["feat_bank"]
    N = len(fb["keys"])

    # Step 1: Pre-encode all unique candidate graphs once!
    t0 = time.time()
    h_f_all = []
    fv_all = []
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            hf, fv = net.encode_graph_and_frags(
                fb["atom_z"][s:e].to(dev),
                fb["atom_feat"][s:e].to(dev),
                fb["bond_mat"][s:e].to(dev),
                fb["n_atoms"][s:e].to(dev),
                fb["frag_bits"][s:e].to(dev),
                fb["frag_phys"][s:e].to(dev),
                fb["n_frags"][s:e].to(dev),
            )
            h_f_all.append(hf.cpu())
            fv_all.append(fv.cpu())
    h_f_bank = torch.cat(h_f_all, dim=0)
    fv_bank = torch.cat(fv_all, dim=0)
    frag_mass_np = fb["frag_mass"].numpy()
    prec_mass_np = fb["prec_mass"].numpy()
    n_frags_np = fb["n_frags"].numpy()

    # Step 2: Score every query's candidate isomers with exact CASMI spectral_entropy_sim (0.01 Da / 20 ppm)
    scores_by_qid: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for q in cache["queries"]:
            cids = q["cand_cids"]
            K = len(cids)
            cid_t = torch.tensor(cids, dtype=torch.long)
            ad_id = torch.full((K,), map_adduct_id(q["adduct"]), dtype=torch.long, device=dev)
            in_id = torch.full((K,), map_inst_id(q["instrument"]), dtype=torch.long, device=dev)
            ce_t = torch.full((K,), float(q["ce_ev"]), dtype=torch.float32, device=dev)
            pmz_t = torch.full((K,), float(q["prec_mz"]), dtype=torch.float32, device=dev)

            preds = []
            for s in range(0, K, batch_size):
                e = min(K, s + batch_size)
                p = net.forward_from_frags(
                    h_f_bank[cid_t[s:e]].to(dev),
                    fv_bank[cid_t[s:e]].to(dev),
                    ad_id[s:e], in_id[s:e], ce_t[s:e], pmz_t[s:e],
                )
                preds.append(p.cpu().numpy())
            pred_int = np.concatenate(preds, axis=0)  # (K, 497)

            qmz = q["mzs"]
            qin = q["ints"]
            pmz = float(q["prec_mz"])
            sims = np.zeros(K, dtype=np.float32)
            for i, cid in enumerate(cids):
                cmz = channel_mzs_from_frag_mass(
                    frag_mass_np[cid], float(prec_mass_np[cid]), pmz, int(n_frags_np[cid]),
                    adduct_aware_nl=adduct_aware_nl,
                )
                pi = pred_int[i]
                ok = (cmz >= 40.0) & (cmz <= pmz + 1.5) & (pi > 1e-3)
                if ok.any():
                    sims[i] = float(spectral_entropy_sim(qmz, qin, cmz[ok], pi[ok], mz_tol=0.01, ppm_tol=20.0))
            scores_by_qid[q["qid"]] = sims
    print(f"[bench] Scored {Path(ckpt_path).name} ({len(cache['queries'])} queries, {N:,} cands) in {time.time()-t0:.1f}s on {device}", flush=True)
    return scores_by_qid


def compute_metrics(queries: list[dict], scores_by_qid: dict[str, np.ndarray]) -> dict:
    if not queries:
        return {"n": 0, "sim": 0.0, "mrr25": 0.0, "h1": 0.0, "h5": 0.0, "h25": 0.0, "mrr_arr": np.array([]), "sim_arr": np.array([])}
    mrrs, h1s, h5s, h25s, sims, margins = [], [], [], [], [], []
    for q in queries:
        s = scores_by_qid[q["qid"]]
        gt_s = float(s[0])
        # Rank (1-indexed, ties broken conservatively by counting >= except self or mean rank)
        better = int(np.sum(s[1:] > gt_s))
        ties = int(np.sum(s[1:] == gt_s))
        rk = 1 + better + 0.5 * ties
        mrrs.append(1.0 / rk if rk <= 25.0 else 0.0)
        h1s.append(1.0 if rk <= 1.0 else 0.0)
        h5s.append(1.0 if rk <= 5.0 else 0.0)
        h25s.append(1.0 if rk <= 25.0 else 0.0)
        sims.append(gt_s)
        order = np.argsort(-s)
        gap = float(s[order[0]] - s[order[1]]) if len(s) >= 2 else 0.0
        margins.append((gap, 1.0 if order[0] == 0 else 0.0))
    return {
        "n": len(queries),
        "sim": float(np.mean(sims)),
        "mrr25": float(np.mean(mrrs)),
        "h1": float(np.mean(h1s)),
        "h5": float(np.mean(h5s)),
        "h25": float(np.mean(h25s)),
        "mrr_arr": np.array(mrrs, dtype=np.float64),
        "sim_arr": np.array(sims, dtype=np.float64),
        "margins": margins,
    }


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float, int, int, int]:
    diff = b - a
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0, 0, 0, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    pval = float(np.mean(means <= 0.0))
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = n - wins - losses
    return float(diff.mean()), lo, hi, pval, wins, ties, losses


def print_report(name: str, queries: list[dict], scores: dict[str, np.ndarray]):
    print(f"\n==================== {name} ====================", flush=True)
    for suite_name in ["CLEAN_VAL_NEG", "EXT_ZEROSHOT_GNPS"]:
        sq = [q for q in queries if q["suite"] == suite_name]
        if not sq:
            continue
        m = compute_metrics(sq, scores)
        print(f"  [{suite_name:18s}] n={m['n']:3d} | EntropySim={m['sim']:.4f} | MRR@25={m['mrr25']:.4f} | H@1={m['h1']*100:5.1f}% | H@5={m['h5']*100:5.1f}% | H@25={m['h25']*100:5.1f}%", flush=True)

    # Tier 1: Tanimoto / Scaffold-Stratified (ALL queries combined)
    print("  --- Tier 1: Scaffold / Tanimoto-Stratified (Novel <0.40 = C3 / Rare C2) ---", flush=True)
    for label, lo, hi in [("Novel  (Tan < 0.40)", -1.0, 0.40), ("Medium (0.40-0.70)", 0.40, 0.70), ("Near   (Tan >=0.70)", 0.70, 2.0)]:
        sq = [q for q in queries if lo <= q["max_tanimoto"] < hi]
        if not sq:
            continue
        m = compute_metrics(sq, scores)
        print(f"    {label:20s} n={m['n']:3d} | EntropySim={m['sim']:.4f} | MRR@25={m['mrr25']:.4f} | H@1={m['h1']*100:5.1f}% | H@5={m['h5']*100:5.1f}%", flush=True)

    # Tier 2: Instrument & Adduct
    print("  --- Tier 2: Cross-Instrument & Cross-Adduct ---", flush=True)
    for inst in ["timsTOF", "Orbitrap", "QTOF", "Other"]:
        sq = [q for q in queries if q["inst_grp"] == inst]
        if len(sq) < 3:
            continue
        m = compute_metrics(sq, scores)
        print(f"    Inst={inst:10s}      n={m['n']:3d} | EntropySim={m['sim']:.4f} | MRR@25={m['mrr25']:.4f} | H@1={m['h1']*100:5.1f}%", flush=True)
    for ad in ["[M-H]-", "[M+FA-H]-", "[M+Cl]-", "[M-H2O-H]-", "[M+Hac-H]-", "OtherNeg"]:
        sq = [q for q in queries if q["adduct_grp"] == ad]
        if len(sq) < 3:
            continue
        m = compute_metrics(sq, scores)
        print(f"    Adduct={ad:10s}    n={m['n']:3d} | EntropySim={m['sim']:.4f} | MRR@25={m['mrr25']:.4f} | H@1={m['h1']*100:5.1f}%", flush=True)

    # Tier 5: Margin Calibration
    m_all = compute_metrics(queries, scores)
    print("  --- Tier 5: Top1-Top2 Margin Calibration ---", flush=True)
    for label, lo, hi in [("Low  (Δs < 0.03)", -1.0, 0.03), ("Mid  (0.03-0.10)", 0.03, 0.10), ("High (Δs >=0.10)", 0.10, 9.0)]:
        sub = [ok for gap, ok in m_all["margins"] if lo <= gap < hi]
        if sub:
            print(f"    {label:18s} n={len(sub):3d} | Empirical Hit@1 = {np.mean(sub)*100:5.1f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/workspace/c2c3_dev/neg_gen_bench_cache.pt")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--train-parquet", default="/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    ap.add_argument("--pool-parquet", default="/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet")
    ap.add_argument("--gnps-dir", default="/kaggle/input/casmi26-extlib-gnps-full")
    ap.add_argument("--msnlib-dir", default="/workspace/ext_neg_data/msnlib")
    ap.add_argument("--massbank-parquet", default="/kaggle/input/casmi-2026-spectral-library-massbankharmonized/spectra.parquet")
    ap.add_argument("--clean-val-dir", default="/kaggle/input/casmi26-offline-pipeline-val")
    ap.add_argument("--ckpts", nargs="+", required=True, help="List of name=path pairs")
    ap.add_argument("--ensemble", default="", help="Optional weighted ensemble e.g. v1:0.4,v2:0.6")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-workers", type=int, default=12)
    args = ap.parse_args()

    cache_p = Path(args.cache)
    if args.rebuild_cache or not cache_p.exists():
        cache = build_benchmark_cache(
            cache_p, args.train_parquet, args.pool_parquet, args.gnps_dir,
            args.msnlib_dir, args.massbank_parquet, args.clean_val_dir,
            n_workers=args.n_workers,
        )
    else:
        cache = torch.load(cache_p, map_location="cpu", weights_only=False)
        print(f"[bench] Loaded cached benchmark: {len(cache['queries'])} queries, {len(cache['feat_bank']['keys']):,} cands", flush=True)

    all_scores: dict[str, dict[str, np.ndarray]] = {}
    names: list[str] = []
    for item in args.ckpts:
        name, path = item.split("=", 1)
        names.append(name)
        all_scores[name] = score_model_on_cache(path, cache, device=args.device)
        print_report(name, cache["queries"], all_scores[name])

    if args.ensemble:
        parts = [p.split(":") for p in args.ensemble.split(",")]
        ens_name = "ENS(" + "+".join(f"{w}*{n}" for n, w in parts) + ")"
        ens_scores: dict[str, np.ndarray] = {}
        wsum = sum(float(w) for _, w in parts)
        for q in cache["queries"]:
            qid = q["qid"]
            acc = None
            for n, w in parts:
                s = all_scores[n][qid] * (float(w) / wsum)
                acc = s if acc is None else (acc + s)
            ens_scores[qid] = acc
        names.append(ens_name)
        all_scores[ens_name] = ens_scores
        print_report(ens_name, cache["queries"], ens_scores)

    # Head-to-head Paired Bootstrap vs first model (baseline)
    if len(names) >= 2:
        base = names[0]
        print(f"\n==================== HEAD-TO-HEAD BOOTSTRAP vs {base} ====================", flush=True)
        slices = [
            ("ALL", cache["queries"]),
            ("CLEAN_VAL_NEG (timsTOF)", [q for q in cache["queries"] if q["suite"] == "CLEAN_VAL_NEG"]),
            ("EXT_ZEROSHOT_GNPS", [q for q in cache["queries"] if q["suite"] == "EXT_ZEROSHOT_GNPS"]),
            ("Novel Scaffolds (<0.40)", [q for q in cache["queries"] if q["max_tanimoto"] < 0.40]),
        ]
        for other in names[1:]:
            print(f"\n  >>> {other} vs {base}:", flush=True)
            for sl_name, sq in slices:
                if not sq:
                    continue
                ma = compute_metrics(sq, all_scores[base])
                mb = compute_metrics(sq, all_scores[other])
                dm, lo, hi, pv, w, t, l = paired_bootstrap(ma["mrr_arr"], mb["mrr_arr"])
                ds, _, _, pvs, _, _, _ = paired_bootstrap(ma["sim_arr"], mb["sim_arr"])
                print(
                    f"    {sl_name:24s} (n={len(sq):3d}): ΔMRR@25={dm:+.4f} 95%CI=[{lo:+.4f},{hi:+.4f}] (p={pv:.4f}) W/T/L={w}/{t}/{l} | ΔSim={ds:+.4f} (p={pvs:.4f})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
