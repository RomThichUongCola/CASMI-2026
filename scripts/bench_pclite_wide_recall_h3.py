"""Phase H3 Class-2 Wide Recall Expansion:
Binary-search PubChemLite (385,760 structures, 26MB) within ±15 ppm of measured neutral masses
for all active (mlib < 0.65) molecules, score NEW candidates with SpecCrossRanker-(v4 + v5)
using 10-worker multiprocessing + GPU batching, and keep Top-25 NEW candidates/mol.
"""

from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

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


def _feat_worker(s: str):
    mf = featurize_molecule_v3(s, canonicalize_tautomer=False)
    gf = featurize_graph_v1(s, canonicalize_tautomer=False)
    if mf is None or gf is None:
        return s, None
    return s, (
        mf["fp_r2_u8"], mf["fp_r3_pack"], mf["fp_ap_pack"], mf["maccs_desc_fp16"],
        gf["atom_u8"], np.uint8(gf["n_atoms"]), gf["pair_triu_u8"],
    )


def _load_model(ckpt_path: str, dev: torch.device) -> SpecCrossRankerV1:
    net = SpecCrossRankerV1().to(dev)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck.get("state_dict", ck).items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.inference_mode()
def _encode_query(net: SpecCrossRankerV1, rows: list, dev: torch.device):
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
            np.asarray(r.ms2_mzs), np.asarray(r.ms2_normalized_intensities),
            pmz, nm, add, ce_ev=20.0, polarity=pol,
        )
        if f is None:
            continue
        mz[0, k], it[0, k], mt[0, k], ad[0, k], pl[0, k], sv[0, k] = (
            f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"], True,
        )
        k += 1
    if k == 0:
        return None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tpk = expand_peaks_v3_torch(
            torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev),
            torch.from_numpy(mt).to(dev), torch.from_numpy(pl).to(dev),
        )
        return net.encode_spectra(
            tpk, torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev),
            torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pclite-dir", required=True)
    ap.add_argument("--union-keys", required=True)
    ap.add_argument("--test-parquet", required=True)
    ap.add_argument("--gt-parquet", required=True)
    ap.add_argument("--v4-ckpt", required=True)
    ap.add_argument("--v5-ckpt", required=True)
    ap.add_argument("--ppm", type=float, default=15.0)
    ap.add_argument("--max-per-mol", type=int, default=400)
    ap.add_argument("--keep-top", type=int, default=25)
    ap.add_argument("--out-parquet", required=True)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    pc_dir = Path(args.pclite_dir)
    pc_mass = np.load(pc_dir / "pubchemlite_mass.npy")
    pc_meta = pickle.load(open(pc_dir / "pubchemlite_meta.pkl", "rb"))
    pc_keys = pc_meta["keys"]
    pc_smis = pc_meta["smiles"]
    print(f"[pclite-h3] Loaded PubChemLite: {len(pc_mass)} structures (sorted={bool(np.all(pc_mass[:-1] <= pc_mass[1:]))})", flush=True)

    uk = pd.read_parquet(args.union_keys)
    existing_iks = {str(mid): set(grp["inchikey14"].astype(str).str[:14]) for mid, grp in uk.groupby("molecule_id", sort=False)}
    test_df = pd.read_parquet(args.test_parquet)
    gt = pd.read_parquet(args.gt_parquet)
    gt_map = {str(r.molecule_id): (str(r.class_label), str(r.inchikey14)[:14]) for r in gt.itertuples(index=False)}

    spec_by_mid = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

    # 1. Binary search mass windows for all 400 mols
    new_rows = []
    for mid, rows in spec_by_mid.items():
        ex_ik = existing_iks.get(mid, set())
        nms = []
        for r in rows:
            add = str(r.adduct)
            if add in ADDUCT_DELTAS:
                nm = float(r.precursor_mz) - ADDUCT_DELTAS[add]
                if not any(abs(nm - x) < 0.005 for x in nms):
                    nms.append(nm)
        seen_new = set()
        for nm in nms[:3]:
            tol = max(0.005, nm * args.ppm * 1e-6)
            lo = int(np.searchsorted(pc_mass, nm - tol, side="left"))
            hi = int(np.searchsorted(pc_mass, nm + tol, side="right"))
            for idx in range(lo, min(hi, lo + args.max_per_mol)):
                ik = str(pc_keys[idx])[:14]
                if not ik or ik in ex_ik or ik in seen_new:
                    continue
                seen_new.add(ik)
                new_rows.append((mid, str(pc_smis[idx]), ik))

    cand_df = pd.DataFrame(new_rows, columns=["molecule_id", "smiles", "inchikey14"])
    print(f"[pclite-h3] Found {len(cand_df)} NEW PubChemLite candidates across {cand_df['molecule_id'].nunique()} mols in {time.time()-t0:.1f}s", flush=True)

    # Check how many NEW hits we just captured before scoring!
    for cls in ("C2", "C3"):
        hits = 0
        for mid, grp in cand_df.groupby("molecule_id", sort=False):
            c_l, gik = gt_map.get(str(mid), ("", ""))
            if c_l == cls and gik in set(grp["inchikey14"]):
                hits += 1
        print(f"  [pclite-h3] NEW mass-window hits in {cls}: +{hits}", flush=True)

    # 2. Multiprocessing featurization of unique new SMILES
    uniq_smis = cand_df["smiles"].unique().tolist()
    smi_to_idx = {}
    feats = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for s, val in ex.map(_feat_worker, uniq_smis, chunksize=64):
            if val is not None:
                smi_to_idx[s] = len(feats)
                feats.append(val)
    print(f"[pclite-h3] Featurized {len(feats)}/{len(uniq_smis)} unique SMILES in {time.time()-t0:.1f}s", flush=True)

    # 3. Score with v4-PosIso and v5-PosIso-25k on GPU
    @torch.inference_mode()
    def encode_all(net: SpecCrossRankerV1, bs: int = 256):
        n = len(feats)
        cs = torch.empty((n, 16, 128), dtype=torch.bfloat16, device=dev)
        zm = torch.empty((n, 512), dtype=torch.bfloat16, device=dev)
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
                cs[st : st + len(ch)] = mo["c_slots"].to(torch.bfloat16)
                zm[st : st + len(ch)] = mo["z_mol"].to(torch.bfloat16)
        return cs, zm

    for tag, ckpt in (("v4", args.v4_ckpt), ("v5", args.v5_ckpt)):
        net = _load_model(ckpt, dev)
        c_all, z_all = encode_all(net)
        p_arr = np.full(len(cand_df), np.nan, dtype=np.float32)
        c_arr = np.full(len(cand_df), np.nan, dtype=np.float32)
        for mid, grp in cand_df.groupby("molecule_id", sort=False):
            so = _encode_query(net, spec_by_mid.get(str(mid), []), dev)
            if so is None:
                continue
            q_s, q_z = so["q_slots"][0], so["z_spec"][0]
            r_idxs = grp.index.to_numpy()
            m_idxs = [smi_to_idx.get(s, -1) for s in grp["smiles"].tolist()]
            vpos = [p for p, mi in enumerate(m_idxs) if mi >= 0]
            if not vpos:
                continue
            mi_t = torch.tensor([m_idxs[p] for p in vpos], dtype=torch.long, device=dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                ps = net.pair_head.score_query_candidates(q_s, c_all[mi_t], q_z, z_all[mi_t], chunk_size=256).detach().float().cpu().numpy()
                co = (q_z.float().unsqueeze(0) * z_all[mi_t].float()).sum(dim=-1).detach().cpu().numpy()
            for j, p in enumerate(vpos):
                p_arr[r_idxs[p]] = ps[j]
                c_arr[r_idxs[p]] = co[j]
        cand_df[f"scr_{tag}_pair"] = p_arr
        cand_df[f"scr_{tag}_cos"] = c_arr
        del net, c_all, z_all
        torch.cuda.empty_cache()

    # Keep top-K per molecule by v4_cos + v5_pair
    cand_df["sort_key"] = cand_df["scr_v4_cos"].fillna(-9) + 0.5 * cand_df["scr_v5_pair"].fillna(-9)
    kept = cand_df.sort_values(["molecule_id", "sort_key"], ascending=[True, False]).groupby("molecule_id", sort=False).head(args.keep_top).drop(columns=["sort_key"])
    for cls in ("C2", "C3"):
        hits = sum(gt_map.get(str(mid), ("", ""))[1] in set(grp["inchikey14"]) for mid, grp in kept.groupby("molecule_id", sort=False) if gt_map.get(str(mid), ("", ""))[0] == cls)
        print(f"  [pclite-h3] KEPT top-{args.keep_top} NEW hits in {cls}: +{hits}", flush=True)

    Path(args.out_parquet).parent.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(args.out_parquet, index=False)
    print(f"[pclite-h3] Saved {len(kept)} rows -> {args.out_parquet} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
