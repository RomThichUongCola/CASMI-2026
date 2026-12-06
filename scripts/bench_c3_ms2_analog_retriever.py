"""Benchmark 100% Non-Oracle MS2-to-Cross-Mass-Analog Retrievers on the 37 MISSED pure de-novo C3 mols:
  - Method 1: SpecCrossRanker-v7 Dual-Encoder (z_spec @ z_mol.T across all 275k train_structs!)
  - Method 2: Fast Direct+Neutral-Loss MS2 Cosine (0.1 Da binned fragment + NL similarity against train.parquet!)
  - Method 3: Union (Top-5 SCR-v7 + Top-5 MS2-NL-Cosine = 10 Non-Oracle analogs) -> CopyEdit-v3 End-to-End Recall!
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _encode_query_spectra, _load_model
from phase_h3_overlay import _feat_worker
from train_c3_copyedit_v2 import MAX_LEN, PAD_ID, SmilesVocab, _featurize_peaks
from train_c3_copyedit_v3_deltaformula import CopyEditV3, _mol_elem_vec, sample_parallel_v3


def _fp_elem_chunk(smis):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0, None, None))
        else:
            can = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            if not can or "." in can:
                out.append((None, 0.0, None, None))
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append((arr, float(Descriptors.ExactMolWt(m)), can, _mol_elem_vec(m)))
    return out


def _spec_to_frag_nl_vec(mzs, ints, pmz: float, n_bins: int = 2000) -> np.ndarray:
    """Compact L2-normalized [Frag 0..1000 Da (0.5 Da) | NL 0..1000 Da (0.5 Da)] sqrt-intensity vector."""
    v = np.zeros(n_bins * 2, dtype=np.float32)
    if mzs is None or ints is None or len(mzs) == 0:
        return v
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 40.0) & (mzs <= pmz + 1.0)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) == 0:
        return v
    w = np.sqrt(ints / max(float(ints.max()), 1e-8))
    b_f = np.clip((mzs * 2.0).astype(np.int32), 0, n_bins - 1)
    np.add.at(v[:n_bins], b_f, w)
    nl = pmz - mzs
    ok_nl = (nl >= 10.0) & (nl < 1000.0)
    if ok_nl.any():
        b_n = np.clip((nl[ok_nl] * 2.0).astype(np.int32), 0, n_bins - 1)
        np.add.at(v[n_bins:], b_n, w[ok_nl])
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-8:
        v /= nrm
    return v


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    tr = pd.read_parquet("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet")

    all_clean_iks = set(gt["inchikey14"].astype(str).str[:14])
    tr = tr[~tr["inchikey14"].astype(str).str[:14].isin(all_clean_iks)].reset_index(drop=True)
    smis = tr["smiles"].astype(str).tolist()
    iks_tr = tr["inchikey14"].astype(str).str[:14].tolist()

    # 1. Compute Morgan FPs + exact mass + elem_vec for 275k train_structs
    ch = max(1, len(smis) // 48)
    chunks = [smis[i : i + ch] for i in range(0, len(smis), ch)]
    fps_l, mass_l, can_l, elem_l, valid_iks = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        idx = 0
        for res in ex.map(_fp_elem_chunk, chunks):
            for arr, m, can, ev in res:
                if arr is not None:
                    fps_l.append(arr); mass_l.append(m); can_l.append(can); elem_l.append(ev); valid_iks.append(iks_tr[idx])
                idx += 1
    N = len(can_l)
    fp_mat = np.stack(fps_l).astype(np.float32)
    fp_pop = fp_mat.sum(axis=1)
    masses = np.array(mass_l, dtype=np.float32)
    elems = np.stack(elem_l)
    ik_to_idx = {ik: i for i, ik in enumerate(valid_iks)}
    print(f"[ret] Loaded {N:,} train_structs in {time.time()-t0:.1f}s", flush=True)

    # 2. Identify the 37 MISSED pure de-novo C3 molecules
    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    # Ground-truth Tanimoto matrix to all 275k train_structs (ONLY for measuring retriever quality!)
    gt_tans = []
    for r in missed:
        m = Chem.MolFromSmiles(str(r.smiles))
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        inter = fp_mat @ arr
        gt_tans.append(inter / np.maximum(fp_pop + arr.sum() - inter, 1.0))

    # 3. METHOD 1: SpecCrossRanker-v7 Dual-Encoder (z_spec @ z_mol.T across all 275k train_structs!)
    t1 = time.time()
    v7_ckpt = "/workspace/c2c3_dev/ckpts/v7/speccrossranker_v7_timstof_realiso_ema.pt"
    net_v7 = _load_model(v7_ckpt, dev)
    mol_feats_idx, mol_feats = [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for i, (_, val) in enumerate(ex.map(_feat_worker, can_l, chunksize=256)):
            if val is not None:
                mol_feats_idx.append(i); mol_feats.append(val)
    n_m = len(mol_feats)
    zm_all = torch.empty((n_m, 512), dtype=torch.float16, device=dev)
    with torch.inference_mode():
        for st in range(0, n_m, 1024):
            ch_m = mol_feats[st : st + 1024]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch_m])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch_m])).to(dev)
            ap = torch.from_numpy(np.stack([x[2] for x in ch_m])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch_m])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch_m])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch_m], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch_m])).to(dev)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                mf = expand_mol_feat_v3_torch(r2, r3, ap, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = net_v7.encode_molecules(mf, af, na.to(torch.int32), pt)
                zm_all[st : st + len(ch_m)] = mo["z_mol"].to(torch.float16)
    mol_feats_idx_np = np.array(mol_feats_idx, dtype=np.int64)

    v7_top20_list = []
    for i, r in enumerate(missed):
        mid = str(r.molecule_id)
        so = _encode_query_spectra(net_v7, spec_by_mid.get(mid, []), dev, amp_dtype)
        qz = so["z_spec"][0].to(torch.float16)
        sims = torch.matmul(zm_all, qz).float()
        top20_local = torch.topk(sims, k=20).indices.cpu().numpy()
        v7_top20_list.append(mol_feats_idx_np[top20_local])
    del net_v7, zm_all, mol_feats
    torch.cuda.empty_cache()

    for k in (5, 10, 20):
        mt = [float(gt_tans[i][v7_top20_list[i][:k]].max()) for i in range(len(missed))]
        print(f"[METHOD 1: SCR-v7 z_spec@z_mol Top-{k:2d}] mean max_Tan={np.mean(mt):.3f} | >=0.55: {sum(x>=0.55 for x in mt):2d}/37 | >=0.50: {sum(x>=0.50 for x in mt):2d}/37 ({time.time()-t1:.1f}s)", flush=True)

    # 4. METHOD 2: Direct + Neutral-Loss MS2 Spectral Analog Search across train.parquet (100% physical!)
    t2 = time.time()
    q_vecs = []
    for r in missed:
        mid = str(r.molecule_id)
        rows_m = spec_by_mid.get(mid, [])
        # Average normalized Frag+NL vector across query spectra
        vs = [_spec_to_frag_nl_vec(x.ms2_mzs, x.ms2_normalized_intensities, float(x.precursor_mz)) for x in rows_m]
        qv = np.mean(vs, axis=0)
        nrm = float(np.linalg.norm(qv))
        if nrm > 1e-8: qv /= nrm
        q_vecs.append(qv)
    Q_ms = torch.from_numpy(np.stack(q_vecs)).to(dev, dtype=torch.float16)  # (37, 4000)

    # Stream train.parquet row groups (keep 1 richest spectrum per unique mol in train_structs)
    best_ms_sc = np.full((len(missed), 20), -1.0, dtype=np.float32)
    best_ms_idx = np.zeros((len(missed), 20), dtype=np.int64)
    pf = pq.ParquetFile("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    cols = ["inchikey14", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "num_peaks"]
    seen_ik: set[str] = set()
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        df["ik"] = df["inchikey14"].astype(str).str[:14]
        df = df[df["ik"].isin(ik_to_idx) & (~df["ik"].isin(seen_ik)) & (df["num_peaks"].fillna(0) >= 4)]
        df = df.sort_values("num_peaks", ascending=False).drop_duplicates("ik")
        if len(df) == 0:
            continue
        vecs, idxs = [], []
        for row in df.itertuples(index=False):
            seen_ik.add(row.ik)
            v = _spec_to_frag_nl_vec(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
            if v.any():
                vecs.append(v); idxs.append(ik_to_idx[row.ik])
        if not vecs:
            continue
        V_gpu = torch.from_numpy(np.stack(vecs)).to(dev, dtype=torch.float16)
        sim_b = torch.matmul(Q_ms, V_gpu.T).float().cpu().numpy()  # (37, b)
        idxs_np = np.array(idxs, dtype=np.int64)
        k_loc = min(20, sim_b.shape[1])
        part = np.argpartition(-sim_b, k_loc - 1, axis=1)[:, :k_loc]
        sc_loc = np.take_along_axis(sim_b, part, axis=1)
        id_loc = idxs_np[part]
        comb_sc = np.concatenate([best_ms_sc, sc_loc], axis=1)
        comb_id = np.concatenate([best_ms_idx, id_loc], axis=1)
        top_m = np.argpartition(-comb_sc, 19, axis=1)[:, :20]
        best_ms_sc = np.take_along_axis(comb_sc, top_m, axis=1)
        best_ms_idx = np.take_along_axis(comb_id, top_m, axis=1)

    ms_top20_list = [best_ms_idx[i][np.argsort(-best_ms_sc[i])] for i in range(len(missed))]
    for k in (5, 10, 20):
        mt = [float(gt_tans[i][ms_top20_list[i][:k]].max()) for i in range(len(missed))]
        print(f"[METHOD 2: MS2 Frag+NL Cosine Top-{k:2d}] mean max_Tan={np.mean(mt):.3f} | >=0.55: {sum(x>=0.55 for x in mt):2d}/37 | >=0.50: {sum(x>=0.50 for x in mt):2d}/37 ({time.time()-t2:.1f}s)", flush=True)

    # 5. METHOD 3: Union (Top-5 SCR-v7 + Top-5 MS2 Frag+NL Cosine = 10 Non-Oracle Analogs!) -> CopyEdit-v3 End-to-End!
    union_list = []
    for i in range(len(missed)):
        u = list(dict.fromkeys(list(v7_top20_list[i][:5]) + list(ms_top20_list[i][:5])))
        union_list.append(np.array(u, dtype=np.int64))
    mt_u = [float(gt_tans[i][union_list[i]].max()) for i in range(len(missed))]
    print(f"[METHOD 3: UNION (5 SCR-v7 + 5 MS2-NL)] mean max_Tan={np.mean(mt_u):.3f} | >=0.55: {sum(x>=0.55 for x in mt_u):2d}/37 | >=0.50: {sum(x>=0.50 for x in mt_u):2d}/37", flush=True)

    # Run 100% NON-ORACLE CopyEdit-v3 on the Union Top-10 analogs + Base Top-2 Predicted Formulas!
    t3 = time.time()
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
        n_cands = 0
        for f_cand in top2_forms:
            m_est, e_est = f_mass[f_cand], f_elem[f_cand]
            mt_t = torch.tensor([m_est], dtype=torch.float32, device=dev)
            for j in union_list[i]:
                par_ids = vocab.encode(can_l[int(j)], max_len=MAX_LEN, add_bos_eos=True)
                par_arr = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
                par_arr[0, : len(par_ids)] = par_ids
                par_t = torch.from_numpy(par_arr).to(dev)
                dm_t = torch.tensor([m_est - float(masses[int(j)])], dtype=torch.float32, device=dev)
                df_t = torch.from_numpy((e_est - elems[int(j)]).astype(np.float32)).unsqueeze(0).to(dev)
                hdf_t = torch.ones((1, 1), dtype=torch.float32, device=dev)
                smis_g = sample_parallel_v3(net_ce, vocab, pk_t, pp_t, par_t, ad_t, in_t, ce_t, mt_t, dm_t, df_t, hdf_t, n_samples=64, temperature=0.85)
                for s in smis_g:
                    m = Chem.MolFromSmiles(s)
                    if m is not None and "." not in s and abs(float(Descriptors.ExactMolWt(m)) - m_est) <= max(0.015, m_est * 20e-6):
                        n_cands += 1
                        try:
                            if Chem.MolToInchiKey(m)[:14] == gt_ik:
                                found = True
                        except Exception:
                            pass
        if found:
            rec_hits += 1
            rec_details.append((mid, round(mt_u[i], 3)))
    print(f"[END-TO-END 100% NON-ORACLE CopyEdit-v3 + MS2-Analog Retriever] RECOVERED {rec_hits}/37 ({rec_hits/37*100:.1f}%) MISSED pure de-novo C3 mols in {time.time()-t3:.1f}s!", flush=True)
    print(f"  Hits: {rec_details}", flush=True)


if __name__ == "__main__":
    main()
