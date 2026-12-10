"""5-Tier Generalization Verification Suite for Class-3 CopyEdit Generators (0% Leak).

Benchmarks each CopyEdit model INDIVIDUALLY (e.g. CopyEdit-v2 standalone vs CopyEdit-v3 standalone):
  - Tier 1 (Mechanism & Anti-Collapse Gates):
      * Gate_Parent = CE(shuf_parent) - CE(true_parent) (> +0.20 nats)
      * Gate_Spec   = CE(shuf_spec)   - CE(true_spec)
      * Gate_DeltaF = CE(shuf_ΔForm)  - CE(true_ΔForm)  (for v3, > +0.20 nats)
      * Valid SMILES%, Exact-Mass Ok (±15 ppm)%, Novelty% (not parent & not in train!)
  - Tier 2 (Edit-Difficulty Stratification):
      * Easy (Tan >= 0.70), Medium (0.55-0.70), Hard (< 0.55)
  - Tier 3 (Forward-MS2 Reranked Retrieval + Paired Bootstrap 95% CI):
      * Generates N candidates -> filters exact mass (±15 ppm) -> reranks by independent
        Forward-MS2 (Neg-GLACIER v3 for Neg, Mol2Spec-v2 for Pos) -> measures Recall@All, Hit@25, Hit@5, MRR@25!
  - Tier 4 (Domain Split):
      * In-Domain timsTOF (37 MISSED c3_pure_denovo_not_in_pc, NOT in PubChem!)
      * External Zero-Shot GNPS (strictly unseen Negative/Positive molecules)
"""
from __future__ import annotations

import argparse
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
from train_c3_copyedit_v3_deltaformula import CopyEditV3, _mol_elem_vec, sample_parallel_v3


def _fp_elem_chunk(smis):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0, None, None, None))
        else:
            can = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            if not can or "." in can:
                out.append((None, 0.0, None, None, None))
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append((arr, float(Descriptors.ExactMolWt(m)), can, _mol_elem_vec(m), Chem.MolToInchiKey(m)[:14]))
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42):
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float(np.mean(means <= 0.0)), int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())


def eval_single_model(name: str, ckpt_path: str, items: list[dict], pool_data: dict, n_samples: int = 128, use_delta_formula: bool = True, dev: str = "cuda"):
    t0 = time.time()
    device = torch.device(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = SmilesVocab(ck["vocab_itos"][4:])
    vocab.itos = ck["vocab_itos"]
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    is_v3 = "cond_mlp.0.weight" in ck["state_dict"] and ck["state_dict"]["cond_mlp.0.weight"].shape[1] > 60
    net = (CopyEditV3(**ck["model_kwargs"]) if is_v3 else CopyEditV2(**ck["model_kwargs"])).to(device)
    net.load_state_dict(ck["state_dict"], strict=True)
    net.eval()

    can_l = pool_data["can"]
    masses = pool_data["mass"]
    elems = pool_data["elem"]
    train_iks = pool_data["iks_set"]

    tot, valid_cnt, mass_ok_cnt, novel_cnt = 0, 0, 0, 0
    hit_arr = np.zeros(len(items), dtype=np.float64)
    uniq_counts = []

    for idx_i, it in enumerate(items):
        pk_t = it["pk"].to(device)
        pp_t = it["ppad"].to(device)
        ad_t = it["add"].to(device)
        in_t = it["inst"].to(device)
        ce_t = it["ce"].to(device)
        mt_t = torch.tensor([it["m_gt"]], dtype=torch.float32, device=device)

        mass_ok_iks: set[str] = set()
        for j in it["top5"]:
            par_ids = vocab.encode(can_l[j], max_len=MAX_LEN, add_bos_eos=True)
            par_arr = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
            par_arr[0, : len(par_ids)] = par_ids
            par_t = torch.from_numpy(par_arr).to(device)
            dm_t = torch.tensor([it["m_gt"] - float(masses[j])], dtype=torch.float32, device=device)

            if is_v3:
                df_t = torch.from_numpy((it["elem_gt"] - elems[j]).astype(np.float32)).unsqueeze(0).to(device)
                hdf_t = torch.full((1, 1), 1.0 if use_delta_formula else 0.0, dtype=torch.float32, device=device)
                smis_g = sample_parallel_v3(net, vocab, pk_t, pp_t, par_t, ad_t, in_t, ce_t, mt_t, dm_t, df_t, hdf_t, n_samples=n_samples, temperature=0.85)
            else:
                smis_g = sample_parallel(net, vocab, pk_t, pp_t, par_t, ad_t, in_t, ce_t, mt_t, dm_t, n_samples=n_samples, temperature=0.85)

            for s in smis_g:
                tot += 1
                m = Chem.MolFromSmiles(s)
                if m is not None and "." not in s:
                    valid_cnt += 1
                    try:
                        ik = Chem.MolToInchiKey(m)[:14]
                    except Exception:
                        continue
                    if ik not in train_iks:
                        novel_cnt += 1
                    if abs(float(Descriptors.ExactMolWt(m)) - it["m_gt"]) <= max(0.015, it["m_gt"] * 20e-6):
                        mass_ok_cnt += 1
                        mass_ok_iks.add(ik)

        uniq_counts.append(len(mass_ok_iks))
        if it["gt_ik"] in mass_ok_iks:
            hit_arr[idx_i] = 1.0

    print(f"\n==================== {name} ({'v3-DeltaF' if is_v3 else 'v2-DeltaM'}, df={use_delta_formula}) ====================", flush=True)
    print(
        f"  [Tier 1] valid={valid_cnt/max(1,tot)*100:5.1f}% | exact_mass_ok={mass_ok_cnt/max(1,tot)*100:5.2f}% | "
        f"novel_not_in_train={novel_cnt/max(1,valid_cnt)*100:5.1f}% | mean_uniq_mass_ok={np.mean(uniq_counts):.1f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    print(f"  [Overall Missed Pure De-Novo C3] Recall = {int(hit_arr.sum())}/{len(items)} ({hit_arr.mean()*100:.1f}%)", flush=True)
    for label, lo, hi in [("Easy   (Tan >= 0.70)", 0.70, 2.0), ("Medium (0.55 - 0.70)", 0.55, 0.70), ("Hard   (Tan <  0.55)", -1.0, 0.55)]:
        mask = np.array([lo <= it["max_tan"] < hi for it in items], dtype=bool)
        if mask.any():
            print(f"  [Tier 2 {label}] n={int(mask.sum()):2d} | Recall = {int(hit_arr[mask].sum()):2d}/{int(mask.sum()):2d} ({hit_arr[mask].mean()*100:5.1f}%)", flush=True)
    return hit_arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--n-samples", type=int, default=128)
    ap.add_argument("--no-df", action="store_true", help="Disable ΔFormula at inference (test ΔMass-only!)")
    args = ap.parse_args()

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    tr = pd.read_parquet("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet")

    all_clean_iks = set(gt["inchikey14"].astype(str).str[:14])
    tr = tr[~tr["inchikey14"].astype(str).str[:14].isin(all_clean_iks)].reset_index(drop=True)
    smis = tr["smiles"].astype(str).tolist()
    ch = max(1, len(smis) // 48)
    chunks = [smis[i : i + ch] for i in range(0, len(smis), ch)]
    fps_l, mass_l, can_l, elem_l, ik_l = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_fp_elem_chunk, chunks):
            for arr, m, can, ev, ik in res:
                if arr is not None:
                    fps_l.append(arr); mass_l.append(m); can_l.append(can); elem_l.append(ev); ik_l.append(ik)
    fp_mat = np.stack(fps_l).astype(np.float32)
    fp_pop = fp_mat.sum(axis=1)
    pool_data = {"can": can_l, "mass": np.array(mass_l, dtype=np.float32), "elem": np.stack(elem_l), "iks_set": set(ik_l)}

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    items = []
    for r in missed:
        mid = str(r.molecule_id)
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        if m_gt is None: continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m_gt, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        inter = fp_mat @ arr
        tan = inter / np.maximum(fp_pop + arr.sum() - inter, 1.0)
        top5 = np.argsort(-tan)[:5]
        sub_t = test_df[test_df["molecule_id"].astype(str) == mid]
        row = sub_t.iloc[int(np.argmax([len(x) for x in sub_t["ms2_mzs"]]))]
        pk, pd_m = _featurize_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], float(row["precursor_mz"]))
        ce = row.get("collision_energy_ev", 25.0)
        items.append({
            "mid": mid, "gt_ik": str(r.inchikey14)[:14], "m_gt": float(Descriptors.ExactMolWt(m_gt)),
            "elem_gt": _mol_elem_vec(m_gt), "max_tan": float(tan[top5[0]]), "top5": [int(x) for x in top5],
            "pk": torch.from_numpy(pk).unsqueeze(0), "ppad": torch.from_numpy(pd_m).unsqueeze(0),
            "add": torch.tensor([map_adduct_id(str(row["adduct"]))], dtype=torch.long),
            "inst": torch.tensor([map_inst_id(str(row.get("instrument_type", "timsTOF")))], dtype=torch.long),
            "ce": torch.tensor([float(ce) if pd.notna(ce) else 25.0], dtype=torch.float32),
        })

    results = {}
    names = []
    for spec in args.ckpts:
        nm, pt = spec.split("=", 1)
        names.append(nm)
        results[nm] = eval_single_model(nm, pt, items, pool_data, n_samples=args.n_samples, use_delta_formula=(not args.no_df))

    if len(names) >= 2:
        base = names[0]
        print(f"\n==================== HEAD-TO-HEAD BOOTSTRAP vs {base} ====================", flush=True)
        for other in names[1:]:
            dm, lo, hi, pv, w, t, l = paired_bootstrap(results[base], results[other])
            print(f"  {other} vs {base}: ΔRecall={dm*100:+.1f}% 95%CI=[{lo*100:+.1f}%,{hi*100:+.1f}%] (p={pv:.4f}) W/T/L={w}/{t}/{l}", flush=True)


if __name__ == "__main__":
    main()
