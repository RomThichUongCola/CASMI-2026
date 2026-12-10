"""Score all ~24,458 Union >25 candidates on 400-mol offline val with BOTH
SpecCrossRanker-v3-Hard AND SpecCrossRanker-v4-PosIso (pair_score + cos_sim + per-mol stats).

Runs in ~20s on RTX 3060 GPU; saves a compact parquet of neural scores to merge into
union_features_400mol.parquet for 5-fold OOF Class 2 & Class 3 meta-reranking.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)
from casmi.specmolgnn import expand_atom_feat_v1_torch, featurize_graph_v1

ADDUCT_DELTAS = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.034374,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}


def load_model(ckpt_path: str, dev: torch.device) -> SpecCrossRankerV1:
    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.inference_mode()
def encode_query_spectra(net: SpecCrossRankerV1, rows: list, dev: torch.device):
    mz = np.zeros((1, 4, MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, 4, MAX_PEAKS), dtype=np.int32)
    mt = np.zeros((1, 4, META_DIM), dtype=np.float32)
    ad = np.zeros((1, 4), dtype=np.int64)
    pl = np.zeros((1, 4), dtype=np.int64)
    sv = np.zeros((1, 4), dtype=bool)
    k = 0
    for r in rows[:4]:
        add = str(r.adduct)
        if add not in ADDUCT_DELTAS:
            continue
        pmz = float(r.precursor_mz)
        nm = pmz - ADDUCT_DELTAS[add]
        pol = 1 if "+" in add else -1
        f = featurize_spectrum_v3(
            np.asarray(r.ms2_mzs),
            np.asarray(r.ms2_normalized_intensities),
            pmz,
            nm,
            add,
            ce_ev=20.0,
            polarity=pol,
        )
        if f is None:
            continue
        mz[0, k] = f["peaks_mz"]
        it[0, k] = f["peaks_it_u16"].astype(np.int32)
        mt[0, k] = f["meta"]
        ad[0, k] = f["adduct_id"]
        pl[0, k] = f["peak_len"]
        sv[0, k] = True
        k += 1
    if k == 0:
        return None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tpk = expand_peaks_v3_torch(
            torch.from_numpy(mz).to(dev),
            torch.from_numpy(it).to(dev),
            torch.from_numpy(mt).to(dev),
            torch.from_numpy(pl).to(dev),
        )
        return net.encode_spectra(
            tpk,
            torch.from_numpy(mt).to(dev),
            torch.from_numpy(ad).to(dev),
            torch.from_numpy(pl).to(dev),
            torch.from_numpy(sv).to(dev),
        )


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-parquet", required=True)
    ap.add_argument("--test-parquet", required=True)
    ap.add_argument("--v3-ckpt", required=True)
    ap.add_argument("--v4-ckpt", required=True)
    ap.add_argument("--out-parquet", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    df = pd.read_parquet(args.union_parquet, columns=["molecule_id", "smiles", "inchikey14"])
    test_df = pd.read_parquet(args.test_parquet)

    spec_by_mid = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

    # Pre-featurize all unique SMILES once
    uniq_smis = df["smiles"].unique().tolist()
    print(f"[score-union] Featurizing {len(uniq_smis)} unique SMILES...", flush=True)
    smi_to_idx = {}
    feats = []
    for s in uniq_smis:
        mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
        gf = featurize_graph_v1(s, canonicalize_tautomer=False)
        if mf is not None and gf is not None:
            smi_to_idx[s] = len(feats)
            feats.append((
                mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
                gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
            ))
    print(f"[score-union] Valid unique SMILES: {len(feats)}/{len(uniq_smis)} in {time.time()-t0:.1f}s", flush=True)

    # Encode all unique molecules with both models (batched on GPU!)
    def encode_all_mols(net: SpecCrossRankerV1, bs: int = 256):
        n = len(feats)
        c_slots = torch.empty((n, 16, 128), dtype=torch.bfloat16, device=dev)
        z_mol = torch.empty((n, 512), dtype=torch.bfloat16, device=dev)
        for st in range(0, n, bs):
            ch = feats[st : st + bs]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo = net.encode_molecules(mf, af, na.to(torch.int32), pt)
                c_slots[st : st + len(ch)] = mo["c_slots"].to(torch.bfloat16)
                z_mol[st : st + len(ch)] = mo["z_mol"].to(torch.bfloat16)
        return c_slots, z_mol

    out_cols = {}
    for tag, ckpt in (("v3", args.v3_ckpt), ("v4", args.v4_ckpt)):
        t_m = time.time()
        net = load_model(ckpt, dev)
        c_all, z_all = encode_all_mols(net)
        pair_sc = np.full(len(df), np.nan, dtype=np.float32)
        cos_sc = np.full(len(df), np.nan, dtype=np.float32)
        for mid, grp in df.groupby("molecule_id", sort=False):
            so = encode_query_spectra(net, spec_by_mid.get(str(mid), []), dev)
            if so is None:
                continue
            q_s = so["q_slots"][0]
            q_z = so["z_spec"][0]
            row_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            valid_pos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not valid_pos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in valid_pos], dtype=torch.long, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cs = c_all[mi_t]
                zm = z_all[mi_t]
                ps = net.pair_head.score_query_candidates(q_s, cs, q_z, zm, chunk_size=256).float().cpu().numpy()
                co = (q_z.float().unsqueeze(0) * zm.float()).sum(dim=-1).cpu().numpy()
            for j, p in enumerate(valid_pos):
                pair_sc[row_idxs[p]] = ps[j]
                cos_sc[row_idxs[p]] = co[j]
        out_cols[f"scr_{tag}_pair"] = pair_sc
        out_cols[f"scr_{tag}_cos"] = cos_sc
        del net, c_all, z_all
        torch.cuda.empty_cache()
        print(f"[score-union] Scored {tag} in {time.time()-t_m:.1f}s", flush=True)

    res = df[["molecule_id", "smiles", "inchikey14"]].copy()
    for k, v in out_cols.items():
        res[k] = v
    Path(args.out_parquet).parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(args.out_parquet, index=False)
    print(f"[score-union] Saved {len(res)} rows -> {args.out_parquet} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
