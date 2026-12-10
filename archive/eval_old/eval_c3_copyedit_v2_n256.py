"""Step 1: Benchmark CopyEdit-v2 at N=256 samples x Top-5 analogs on the 37 MISSED pure de-novo C3 mols."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from train_c3_copyedit_v2 import CopyEditV2, MAX_LEN, PAD_ID, SmilesVocab, _featurize_peaks, sample_parallel


def _fp_chunk(smis):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0, None))
        else:
            can = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            if not can or "." in can:
                out.append((None, 0.0, None))
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append((arr, float(Descriptors.ExactMolWt(m)), can))
    return out


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    ck = torch.load("/workspace/c2c3_dev/ckpts/c3_copyedit_v2/copyedit_v2_best.pt", map_location="cpu", weights_only=False)
    vocab = SmilesVocab(ck["vocab_itos"][4:])
    vocab.itos = ck["vocab_itos"]
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    net = CopyEditV2(**ck["model_kwargs"]).to(dev)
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
    fps_l, mass_l, can_l = [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_fp_chunk, chunks):
            for arr, m, can in res:
                if arr is not None:
                    fps_l.append(arr); mass_l.append(m); can_l.append(can)
    fp_mat = np.stack(fps_l).astype(np.float32)
    fp_pop = fp_mat.sum(axis=1)
    masses = np.array(mass_l, dtype=np.float32)

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    print(f"[eval-ce2] Sampling N=256 x Top-5 analogs for {len(missed)} MISSED pure de-novo C3 mols (pool={len(can_l):,})...", flush=True)

    hits, valid_cnt, mass_ok_cnt, tot_cnt = 0, 0, 0, 0
    uniq_mass_ok_per_mol = []
    hit_details = []
    for r in missed:
        mid = str(r.molecule_id)
        gt_ik = str(r.inchikey14)[:14]
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        if m_gt is None:
            continue
        m_val = float(Descriptors.ExactMolWt(m_gt))
        fp = AllChem.GetMorganFingerprintAsBitVect(m_gt, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        inter = fp_mat @ arr
        tan = inter / np.maximum(fp_pop + arr.sum() - inter, 1.0)
        top5 = np.argsort(-tan)[:5]

        sub_t = test_df[test_df["molecule_id"].astype(str) == mid]
        row = sub_t.iloc[int(np.argmax([len(x) for x in sub_t["ms2_mzs"]]))]
        pmz = float(row["precursor_mz"])
        pk, pd_m = _featurize_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], pmz)
        ce = row.get("collision_energy_ev", 25.0)
        ce_v = float(ce) if pd.notna(ce) else 25.0

        pk_t = torch.from_numpy(pk).unsqueeze(0).to(dev)
        pp_t = torch.from_numpy(pd_m).unsqueeze(0).to(dev)
        ad_t = torch.tensor([map_adduct_id(str(row["adduct"]))], dtype=torch.long, device=dev)
        in_t = torch.tensor([map_inst_id(str(row.get("instrument_type", "timsTOF")))], dtype=torch.long, device=dev)
        ce_t = torch.tensor([ce_v], dtype=torch.float32, device=dev)
        mt_t = torch.tensor([m_val], dtype=torch.float32, device=dev)

        mass_ok_iks: dict[str, str] = {}
        for j in top5:
            ids = vocab.encode(can_l[int(j)], max_len=MAX_LEN, add_bos_eos=True)
            par_arr = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
            par_arr[0, : len(ids)] = ids
            par_t = torch.from_numpy(par_arr).to(dev)
            dm_t = torch.tensor([m_val - float(masses[int(j)])], dtype=torch.float32, device=dev)

            # 256 samples in 2 chunks of 128 for fast GPU batching
            for temp in (0.75, 0.95):
                smis_gen = sample_parallel(net, vocab, pk_t, pp_t, par_t, ad_t, in_t, ce_t, mt_t, dm_t, n_samples=128, temperature=temp)
                for s in smis_gen:
                    tot_cnt += 1
                    m = Chem.MolFromSmiles(s)
                    if m is not None and "." not in s:
                        valid_cnt += 1
                        if abs(float(Descriptors.ExactMolWt(m)) - m_val) <= max(0.015, m_val * 20e-6):
                            mass_ok_cnt += 1
                            try:
                                ik = Chem.MolToInchiKey(m)[:14]
                                mass_ok_iks[ik] = s
                            except Exception:
                                pass
        uniq_mass_ok_per_mol.append(len(mass_ok_iks))
        if gt_ik in mass_ok_iks:
            hits += 1
            hit_details.append((mid, round(float(tan[top5[0]]), 3), len(mass_ok_iks)))

    print(
        f"[eval-ce2] Done in {time.time()-t0:.1f}s | N=256x5 (1,280/mol): "
        f"RECOVERED {hits}/{len(missed)} MISSED pure de-novo C3 mols! "
        f"(valid={valid_cnt/max(1,tot_cnt)*100:.1f}%, exact_mass_ok={mass_ok_cnt/max(1,tot_cnt)*100:.2f}%, "
        f"mean uniq exact-mass cands/mol={np.mean(uniq_mass_ok_per_mol):.1f})",
        flush=True,
    )
    print(f"[eval-ce2] Recovered hits: {hit_details}", flush=True)


if __name__ == "__main__":
    main()
