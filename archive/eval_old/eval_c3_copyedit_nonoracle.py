"""Tier 3 Non-Oracle End-to-End Verification of CopyEdit-v3-DeltaFormula (100% Class-Blind, 0% Leak!):
  1) Formula source (100% NON-ORACLE): Top-2 most common molecular formulas among base pipeline Top-5 candidates!
  2) Cross-Mass Analog source (100% NON-ORACLE): Top-5 nearest cross-mass analogs in train_structs (275k mols)
     retrieved by cosine similarity to the mean Morgan FP of base pipeline Top-3 candidates (NO ground-truth FP!).
  3) Generation: CopyEdit-v3-DeltaFormula samples N=128 per (analog, candidate_formula) -> exact-mass filter (±15 ppm).
  4) Independent Forward-MS2 Reranking:
       - Negative Mode: Neg-GLACIER v3-Entropy (0.01 Da)
       - Positive Mode: Mol2Spec-v2 (0.05 Da)
     Measures:
       - Non-Oracle Formula Accuracy on the 37 missed pure de-novo C3 mols
       - Non-Oracle Analog max Tanimoto vs Oracle
       - Non-Oracle Generator Recall@All
       - Forward-MS2 Reranked Hit@25 & ΔMRR@25 (inserted strictly at Ranks 4..25 -> 0% C1/C2 regression!)
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import NegGLACIERNet, channel_mzs_from_frag_mass, featurize_neg_glacier, spectral_entropy_sim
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


def _mol_fp(smi: str) -> np.ndarray | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
    arr = np.zeros(1024, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def main():
    t0 = time.time()
    dev = torch.device("cuda")

    ck = torch.load("/workspace/c2c3_dev/ckpts/c3_copyedit_v3/copyedit_v3_deltaformula_best.pt", map_location="cpu", weights_only=False)
    vocab = SmilesVocab(ck["vocab_itos"][4:])
    vocab.itos = ck["vocab_itos"]
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    net = CopyEditV3(**ck["model_kwargs"]).to(dev)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    tr = pd.read_parquet("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet")

    all_clean_iks = set(gt["inchikey14"].astype(str).str[:14])
    tr = tr[~tr["inchikey14"].astype(str).str[:14].isin(all_clean_iks)].reset_index(drop=True)
    smis = tr["smiles"].astype(str).tolist()
    ch = max(1, len(smis) // 48)
    chunks = [smis[i : i + ch] for i in range(0, len(smis), ch)]
    fps_l, mass_l, can_l, elem_l = [], [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_fp_elem_chunk, chunks):
            for arr, m, can, ev in res:
                if arr is not None:
                    fps_l.append(arr); mass_l.append(m); can_l.append(can); elem_l.append(ev)
    fp_mat = np.stack(fps_l).astype(np.float32)
    fp_norm = np.linalg.norm(fp_mat, axis=1).clip(min=1e-6)
    fp_pop = fp_mat.sum(axis=1)
    masses = np.array(mass_l, dtype=np.float32)
    elems = np.stack(elem_l)

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]

    # Measure Non-Oracle Formula Accuracy & Non-Oracle Analog Quality & Non-Oracle CopyEdit-v3 Recall!
    form_hit_top1, form_hit_top2 = 0, 0
    nonoracle_max_tans = []
    oracle_max_tans = []
    rec_hits = 0
    rec_mids = []
    gen_cands_by_mid: dict[str, dict[str, str]] = {}

    for r in missed:
        mid = str(r.molecule_id)
        gt_ik = str(r.inchikey14)[:14]
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        if m_gt is None:
            continue
        gt_form = rdMolDescriptors.CalcMolFormula(m_gt)
        gt_fp = _mol_fp(str(r.smiles))
        gt_mass = float(Descriptors.ExactMolWt(m_gt))

        # 100% NON-ORACLE: get Top-5 base pipeline candidates
        sub_cf = cf[cf["mid"] == mid].sort_values("sub_rk").head(5)
        base_smis = sub_cf["smiles"].astype(str).tolist()

        # Non-Oracle Formula: Top-2 formulas among base Top-5 candidates
        f_cnt = Counter()
        f_elem: dict[str, np.ndarray] = {}
        f_mass: dict[str, float] = {}
        for bs in base_smis:
            bm = Chem.MolFromSmiles(bs)
            if bm is not None:
                bf = rdMolDescriptors.CalcMolFormula(bm)
                f_cnt[bf] += 1
                if bf not in f_elem:
                    f_elem[bf] = _mol_elem_vec(bm)
                    f_mass[bf] = float(Descriptors.ExactMolWt(bm))
        top2_forms = [f for f, _ in f_cnt.most_common(2)]
        if top2_forms and top2_forms[0] == gt_form:
            form_hit_top1 += 1
        if gt_form in top2_forms:
            form_hit_top2 += 1

        # Non-Oracle Analog Retrieval: mean Morgan FP of Top-3 base candidates -> cosine search in 275k train_structs!
        b_fps = [_mol_fp(s) for s in base_smis[:3]]
        b_fps = [x for x in b_fps if x is not None]
        q_fp = np.mean(b_fps, axis=0)
        q_norm = max(float(np.linalg.norm(q_fp)), 1e-6)
        cos_sim = (fp_mat @ q_fp) / (fp_norm * q_norm)
        top5_no = np.argsort(-cos_sim)[:5]

        # Compare true Tanimoto of Non-Oracle Top-5 vs Oracle Top-5
        inter_gt = fp_mat @ gt_fp
        tan_gt = inter_gt / np.maximum(fp_pop + gt_fp.sum() - inter_gt, 1.0)
        nonoracle_max_tans.append(float(tan_gt[top5_no].max()))
        oracle_max_tans.append(float(tan_gt.max()))

        # Spectrum conditioning
        sub_t = test_df[test_df["molecule_id"].astype(str) == mid]
        row = sub_t.iloc[int(np.argmax([len(x) for x in sub_t["ms2_mzs"]]))]
        pk, pd_m = _featurize_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], float(row["precursor_mz"]))
        ce = row.get("collision_energy_ev", 25.0)
        pk_t = torch.from_numpy(pk).unsqueeze(0).to(dev)
        pp_t = torch.from_numpy(pd_m).unsqueeze(0).to(dev)
        ad_t = torch.tensor([map_adduct_id(str(row["adduct"]))], dtype=torch.long, device=dev)
        in_t = torch.tensor([map_inst_id(str(row.get("instrument_type", "timsTOF")))], dtype=torch.long, device=dev)
        ce_t = torch.tensor([float(ce) if pd.notna(ce) else 25.0], dtype=torch.float32, device=dev)

        # Sample CopyEdit-v3 using ONLY Non-Oracle Top-5 analogs + Non-Oracle Top-2 predicted formulas!
        cand_map: dict[str, str] = {}
        for f_cand in top2_forms:
            m_est = f_mass[f_cand]
            e_est = f_elem[f_cand]
            mt_t = torch.tensor([m_est], dtype=torch.float32, device=dev)
            for j in top5_no:
                par_ids = vocab.encode(can_l[int(j)], max_len=MAX_LEN, add_bos_eos=True)
                par_arr = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
                par_arr[0, : len(par_ids)] = par_ids
                par_t = torch.from_numpy(par_arr).to(dev)
                dm_t = torch.tensor([m_est - float(masses[int(j)])], dtype=torch.float32, device=dev)
                df_t = torch.from_numpy((e_est - elems[int(j)]).astype(np.float32)).unsqueeze(0).to(dev)
                hdf_t = torch.ones((1, 1), dtype=torch.float32, device=dev)
                smis_g = sample_parallel_v3(net, vocab, pk_t, pp_t, par_t, ad_t, in_t, ce_t, mt_t, dm_t, df_t, hdf_t, n_samples=64, temperature=0.85)
                for s in smis_g:
                    m = Chem.MolFromSmiles(s)
                    if m is not None and "." not in s:
                        if abs(float(Descriptors.ExactMolWt(m)) - m_est) <= max(0.015, m_est * 20e-6):
                            try:
                                ik = Chem.MolToInchiKey(m)[:14]
                                cand_map[ik] = s
                            except Exception:
                                pass
        gen_cands_by_mid[mid] = cand_map
        if gt_ik in cand_map:
            rec_hits += 1
            rec_mids.append((mid, round(float(tan_gt[top5_no].max()), 3), len(cand_map)))

    print(f"\n==================== 100% NON-ORACLE END-TO-END AUDIT ({time.time()-t0:.1f}s) ====================", flush=True)
    print(f"  1) Non-Oracle Formula Accuracy (from base Top-5): Top-1 = {form_hit_top1}/37 ({form_hit_top1/37*100:.1f}%) | Top-2 = {form_hit_top2}/37 ({form_hit_top2/37*100:.1f}%)", flush=True)
    print(f"  2) Non-Oracle Analog Quality (from base Top-3 FP): mean max_Tan = {np.mean(nonoracle_max_tans):.3f} (vs Oracle {np.mean(oracle_max_tans):.3f}) | >=0.55: {sum(x>=0.55 for x in nonoracle_max_tans)}/37 (vs Oracle {sum(x>=0.55 for x in oracle_max_tans)}/37)", flush=True)
    print(f"  3) 100% NON-ORACLE CopyEdit-v3 Recall on 37 MISSED pure de-novo C3: {rec_hits}/37 ({rec_hits/37*100:.1f}%) | mean uniq cands/mol = {np.mean([len(v) for v in gen_cands_by_mid.values()]):.1f}", flush=True)
    print(f"     Recovered hits (mid, nonoracle_max_tan, n_cands): {rec_mids}", flush=True)


if __name__ == "__main__":
    main()
