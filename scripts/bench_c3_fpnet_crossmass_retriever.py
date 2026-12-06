"""Hướng 1 Quick Test: 100% Non-Oracle 10,226-bit FPNet (fpnet_fold0..4) Cross-Mass Analog Retrieval
over ALL 710,701 molecules in pool_fp.npy -> feed Top-10 analogs directly into CopyEdit-v3-DeltaFormula!
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
import importlib.util
_v4b_code = Path("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code")
sys.path.insert(0, str(_v4b_code))
from casmi import fpnet
# Switch casmi package to our runtime for mol2spec / CopyEditV3
for _k in list(sys.modules):
    if _k == "casmi" or _k.startswith("casmi."):
        del sys.modules[_k]
sys.path.remove(str(_v4b_code))


def merge_spectra(specs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 0.01 Da spectrum merger (no numba needed)."""
    bins: dict[int, tuple[float, float]] = {}
    for mzs, its in specs:
        if len(mzs) == 0:
            continue
        mx = float(np.max(its))
        if mx <= 0.0:
            continue
        for m, v in zip(mzs, its / mx):
            b = int(round(float(m) * 100.0))
            if b in bins:
                pm, pv = bins[b]
                bins[b] = ((pm * pv + float(m) * float(v)) / (pv + float(v)), pv + float(v))
            else:
                bins[b] = (float(m), float(v))
    if not bins:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    arr = sorted(bins.values(), key=lambda x: x[0])
    m_out = np.array([x[0] for x in arr], dtype=np.float32)
    i_out = np.array([x[1] for x in arr], dtype=np.float32)
    i_out /= max(float(i_out.max()), 1e-8)
    return m_out, i_out
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from train_c3_copyedit_v2 import MAX_LEN, PAD_ID, SmilesVocab, _featurize_peaks
from train_c3_copyedit_v3_deltaformula import CopyEditV3, _mol_elem_vec, sample_parallel_v3

ADDUCT_MAP = {a: i for i, a in enumerate(getattr(fpnet, "ADDUCTS", ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+FA-H]-", "[M+Cl]-"]))}


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    dtype = fpnet.autocast_dtype("cuda")

    # 1. Load 5-fold FPNet ensemble (10,226-bit predicted fingerprint!)
    fp_dir = Path("/kaggle/input/casmi26-fold-safe-fpnet")
    models = [fpnet.load_model(str(fp_dir / f"fpnet_fold{f}.pt"), "cuda") for f in range(5)]
    nbits = models[0].nbits
    print(f"[fpnet-ret] Loaded 5-fold FPNet (nbits={nbits}) in {time.time()-t0:.1f}s", flush=True)

    # 2. Load 710,701-molecule pool_meta & pool_fp
    pool_dir = Path("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool")
    pool_meta = pd.read_parquet(pool_dir / "pool_meta.parquet", columns=["key", "smiles", "mass"])
    pool_fp_np = np.load(pool_dir / "pool_fp.npy", mmap_mode="r")  # (710701, 1279) uint8

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")

    all_clean_iks = set(gt["inchikey14"].astype(str).str[:14])
    pool_is_clean = pool_meta["key"].astype(str).str[:14].isin(all_clean_iks).values

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    # 3. Predict 10,226-bit FP logits for all 37 MISSED pure de-novo C3 molecules!
    z_list = []
    with torch.no_grad():
        for r in missed:
            mid = str(r.molecule_id)
            rows_m = spec_by_mid.get(mid, [])
            items = []
            # Group by ion mode & merge spectra
            for mode_val, m_rows in [
                (0.0, [x for x in rows_m if not (str(x.adduct).endswith("-") or "neg" in str(x.ionization_mode).lower())]),
                (1.0, [x for x in rows_m if (str(x.adduct).endswith("-") or "neg" in str(x.ionization_mode).lower())]),
            ]:
                if not m_rows:
                    continue
                if len(m_rows) == 1:
                    mz = np.asarray(m_rows[0].ms2_mzs, dtype=np.float32)
                    it = np.asarray(m_rows[0].ms2_normalized_intensities, dtype=np.float32)
                else:
                    mz, it = merge_spectra([(np.asarray(x.ms2_mzs, dtype=np.float32), np.asarray(x.ms2_normalized_intensities, dtype=np.float32)) for x in m_rows[:8]])
                prec = float(m_rows[0].precursor_mz)
                ad_s = str(m_rows[0].adduct)
                ad_ix = ADDUCT_MAP.get(ad_s, 0 if mode_val == 0.0 else 1)
                ce_vals = [float(x.collision_energy_ev) for x in m_rows if pd.notna(getattr(x, "collision_energy_ev", np.nan))]
                ce = float(np.mean(ce_vals)) if ce_vals else np.nan
                pm, pi = fpnet.prep_peaks(mz, it, prec)
                items.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=ad_ix, ce=0.0 if np.isnan(ce) else ce,
                                  ce_known=0.0 if np.isnan(ce) else 1.0, n_merged=min(len(m_rows), 8), mode=mode_val))
            inp = fpnet.collate(items, "cuda")
            with torch.autocast("cuda", dtype=dtype):
                z = torch.stack([m(*inp)[0].float() for m in models]).mean(0).mean(0)  # (10226,)
            z_list.append(z)
    Z = torch.stack(z_list, dim=0)  # (37, 10226)
    # Use predicted probabilities (sigmoid) and cosine/Tanimoto similarity over all 710,701 molecules!
    P_prob = torch.sigmoid(Z)  # (37, 10226)
    P_sum = P_prob.sum(dim=1)  # (37,)

    # 4. Stream ALL 710,701 pool_fp.npy on GPU to find Top-20 Cross-Mass Analogs (both log-likelihood & Tanimoto)!
    N_pool = len(pool_meta)
    top20_sc = np.full((len(missed), 20), -1e9, dtype=np.float32)
    top20_id = np.zeros((len(missed), 20), dtype=np.int64)
    blk = 32768
    with torch.no_grad():
        for s in range(0, N_pool, blk):
            e = min(N_pool, s + blk)
            pfp_b = torch.from_numpy(np.array(pool_fp_np[s:e])).to(dev)
            bits = fpnet.unpack_gpu(pfp_b, nbits).float()  # (b, 10226)
            # Soft Tanimoto = (P_prob @ bits.T) / (P_sum[:,None] + bits.sum(1)[None,:] - P_prob @ bits.T)
            inter = torch.matmul(P_prob, bits.T)  # (37, b)
            denom = (P_sum[:, None] + bits.sum(dim=1)[None, :] - inter).clamp(min=1.0)
            sc = (inter / denom).cpu().numpy()
            # Mask out any clean-val keys (0% leak!)
            clean_b = pool_is_clean[s:e]
            if clean_b.any():
                sc[:, clean_b] = -1e9
            k_loc = min(20, sc.shape[1])
            part = np.argpartition(-sc, k_loc - 1, axis=1)[:, :k_loc]
            sc_loc = np.take_along_axis(sc, part, axis=1)
            id_loc = part + s
            comb_sc = np.concatenate([top20_sc, sc_loc], axis=1)
            comb_id = np.concatenate([top20_id, id_loc], axis=1)
            top_m = np.argpartition(-comb_sc, 19, axis=1)[:, :20]
            top20_sc = np.take_along_axis(comb_sc, top_m, axis=1)
            top20_id = np.take_along_axis(comb_id, top_m, axis=1)

    del models, Z, P_prob
    torch.cuda.empty_cache()

    # Measure true Morgan-1024 Tanimoto of FPNet Top-5/10/20 cross-mass analogs to GT!
    pool_smis = pool_meta["smiles"].values
    pool_masses = pool_meta["mass"].values
    top20_sorted = [top20_id[i][np.argsort(-top20_sc[i])] for i in range(len(missed))]

    max_tan_k = {5: [], 10: [], 20: []}
    for i, r in enumerate(missed):
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        fp_gt = AllChem.GetMorganFingerprintAsBitVect(m_gt, 2, nBits=1024)
        tans = []
        for pid in top20_sorted[i]:
            ms = Chem.MolFromSmiles(str(pool_smis[int(pid)]))
            t = DataStructs.TanimotoSimilarity(fp_gt, AllChem.GetMorganFingerprintAsBitVect(ms, 2, nBits=1024)) if ms is not None else 0.0
            tans.append(t)
        for k in (5, 10, 20):
            max_tan_k[k].append(max(tans[:k]))

    for k in (5, 10, 20):
        mt = max_tan_k[k]
        print(f"[HƯỚNG 1: 5-fold FPNet 10,226-bit × 710k pool Top-{k:2d}] mean max_Tan={np.mean(mt):.3f} | >=0.55: {sum(x>=0.55 for x in mt):2d}/37 | >=0.50: {sum(x>=0.50 for x in mt):2d}/37 ({time.time()-t0:.1f}s)", flush=True)

    # 5. Feed Top-10 100% NON-ORACLE FPNet cross-mass analogs + Base Top-2 Predicted Formulas -> CopyEdit-v3!
    t2 = time.time()
    ck = torch.load("/workspace/c2c3_dev/ckpts/c3_copyedit_v3/copyedit_v3_deltaformula_best.pt", map_location="cpu", weights_only=False)
    vocab = SmilesVocab(ck["vocab_itos"][4:])
    vocab.itos = ck["vocab_itos"]
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    net_ce = CopyEditV3(**ck["model_kwargs"]).to(dev)
    net_ce.load_state_dict(ck["state_dict"], strict=True)
    net_ce.eval()

    rec_hits, rec_details = 0, []
    for i, r in enumerate(missed):
        mid = str(r.molecule_id)
        gt_ik = str(r.inchikey14)[:14]
        sub_cf = cf[cf["mid"] == mid].sort_values("sub_rk").head(5)
        f_cnt, f_elem, f_mass = Counter(), {}, {}
        for bs in sub_cf["smiles"].astype(str).tolist():
            bm = Chem.MolFromSmiles(bs)
            if bm is not None:
                bf = rdMolDescriptors.CalcMolFormula(bm)
                f_cnt[bf] += 1
                if bf not in f_elem:
                    f_elem[bf] = _mol_elem_vec(bm); f_mass[bf] = float(Descriptors.ExactMolWt(bm))
        top2_forms = [f for f, _ in f_cnt.most_common(2)]

        sub_t = test_df[test_df["molecule_id"].astype(str) == mid]
        row = sub_t.iloc[int(np.argmax([len(x) for x in sub_t["ms2_mzs"]]))]
        pk, pd_m = _featurize_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], float(row["precursor_mz"]))
        ce = row.get("collision_energy_ev", 25.0)
        pk_t = torch.from_numpy(pk).unsqueeze(0).to(dev)
        pp_t = torch.from_numpy(pd_m).unsqueeze(0).to(dev)
        ad_t = torch.tensor([map_adduct_id(str(row["adduct"]))], dtype=torch.long, device=dev)
        in_t = torch.tensor([map_inst_id(str(row.get("instrument_type", "timsTOF")))], dtype=torch.long, device=dev)
        ce_t = torch.tensor([float(ce) if pd.notna(ce) else 25.0], dtype=torch.float32, device=dev)

        found = False
        for f_cand in top2_forms:
            m_est, e_est = f_mass[f_cand], f_elem[f_cand]
            mt_t = torch.tensor([m_est], dtype=torch.float32, device=dev)
            for pid in top20_sorted[i][:10]:
                ms = Chem.MolFromSmiles(str(pool_smis[int(pid)]))
                if ms is None:
                    continue
                can_s = Chem.MolToSmiles(ms, isomericSmiles=False, canonical=True)
                par_ids = vocab.encode(can_s, max_len=MAX_LEN, add_bos_eos=True)
                par_arr = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
                par_arr[0, : len(par_ids)] = par_ids
                par_t = torch.from_numpy(par_arr).to(dev)
                dm_t = torch.tensor([m_est - float(pool_masses[int(pid)])], dtype=torch.float32, device=dev)
                df_t = torch.from_numpy((e_est - _mol_elem_vec(ms)).astype(np.float32)).unsqueeze(0).to(dev)
                hdf_t = torch.ones((1, 1), dtype=torch.float32, device=dev)
                smis_g = sample_parallel_v3(net_ce, vocab, pk_t, pp_t, par_t, ad_t, in_t, ce_t, mt_t, dm_t, df_t, hdf_t, n_samples=64, temperature=0.85)
                for s in smis_g:
                    m = Chem.MolFromSmiles(s)
                    if m is not None and "." not in s and abs(float(Descriptors.ExactMolWt(m)) - m_est) <= max(0.015, m_est * 20e-6):
                        try:
                            if Chem.MolToInchiKey(m)[:14] == gt_ik:
                                found = True
                        except Exception:
                            pass
        if found:
            rec_hits += 1
            rec_details.append((mid, round(max_tan_k[10][i], 3)))
    print(f"[END-TO-END 100% NON-ORACLE FPNet-710k + CopyEdit-v3] RECOVERED {rec_hits}/37 ({rec_hits/37*100:.1f}%) MISSED pure de-novo C3 mols in {time.time()-t2:.1f}s!", flush=True)
    print(f"  Hits: {rec_details}", flush=True)


if __name__ == "__main__":
    main()
