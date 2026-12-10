"""Benchmark Pure-C3 De Novo Evolutionary Graph Search (14 CPUs + batched RTX 3060 GPU)
guided by SpecCrossRanker-(v4+v5) on the 54 missing C3 molecules of clean 50/25/25.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.speccrossranker import SpecCrossRankerV1
from casmi.specgraphnet_v3 import expand_mol_feat_v3_torch
from casmi.specmolgnn import expand_atom_feat_v1_torch
from phase_h2_overlay import _can, _encode_query_spectra, _ik14, _load_model, _mutate_8op
from phase_h3_overlay import _feat_worker, _mut_worker

CACHE_DIR = Path("/workspace/stage_cache_502525_clean")
VAL_DIR = Path("/kaggle/input/casmi26-offline-pipeline-val")


def main() -> None:
    t0 = time.time()
    gt = pd.read_parquet(VAL_DIR / "ground_truth.parquet")
    test_df = pd.read_parquet(VAL_DIR / "test.parquet")
    sub = pd.read_csv(CACHE_DIR / "submission.csv").set_index("molecule_id")
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    # Collect all 54 missing C3 molecules
    targets = []
    for r in gt[gt["class_label"] == "C3"].itertuples(index=False):
        mid = str(r.molecule_id)
        gik = str(r.inchikey14)[:14]
        smis = [s.strip() for s in str(sub.loc[mid, "smiles"]).split(";") if s.strip()][:25]
        if gik not in [_ik14(s) for s in smis]:
            targets.append((mid, gik, str(r.subclass), smis[:8]))
    print(f"[PureC3-v5] Evaluating {len(targets)} missing C3 molecules on 14 CPUs + RTX 3060", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    m4 = _load_model("/workspace/c2c3_dev/ckpts/v4/speccrossranker_v4_posiso_ema.pt", dev)
    m5 = _load_model("/workspace/c2c3_dev/ckpts/v5/speccrossranker_v5_posiso_25k_ema.pt", dev)

    n_workers = min(14, max(2, os.cpu_count() or 4))

    @torch.inference_mode()
    def _score_ens(q4_s, q4_z, q5_s, q5_z, smis: list[str], ex_pool: ProcessPoolExecutor, bs: int = 512) -> np.ndarray:
        if not smis:
            return np.zeros(0, dtype=np.float32)
        feats = list(ex_pool.map(_feat_worker, smis, chunksize=32))
        vpos = [i for i, (_, v) in enumerate(feats) if v is not None]
        out = np.full(len(smis), -1e9, dtype=np.float32)
        if not vpos:
            return out
        vals = [feats[i][1] for i in vpos]
        for st in range(0, len(vals), bs):
            ch = vals[st : st + bs]
            r2 = torch.from_numpy(np.stack([x[0] for x in ch])).to(dev)
            r3 = torch.from_numpy(np.stack([x[1] for x in ch])).to(dev)
            ap_a = torch.from_numpy(np.stack([x[2] for x in ch])).to(dev)
            mc = torch.from_numpy(np.stack([x[3] for x in ch])).to(dev)
            at = torch.from_numpy(np.stack([x[4] for x in ch])).to(dev)
            na = torch.from_numpy(np.asarray([x[5] for x in ch], dtype=np.uint8)).to(dev)
            pt = torch.from_numpy(np.stack([x[6] for x in ch])).to(dev)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                mf = expand_mol_feat_v3_torch(r2, r3, ap_a, mc)[0]
                af = expand_atom_feat_v1_torch(at, na.to(torch.int32))
                mo4 = m4.encode_molecules(mf, af, na.to(torch.int32), pt)
                mo5 = m5.encode_molecules(mf, af, na.to(torch.int32), pt)
                c4 = (q4_z.float().unsqueeze(0) * mo4["z_mol"].float()).sum(dim=-1)
                p4 = m4.pair_head.score_query_candidates(q4_s, mo4["c_slots"], q4_z, mo4["z_mol"], chunk_size=256).float()
                c5 = (q5_z.float().unsqueeze(0) * mo5["z_mol"].float()).sum(dim=-1)
                p5 = m5.pair_head.score_query_candidates(q5_s, mo5["c_slots"], q5_z, mo5["z_mol"], chunk_size=256).float()
                sc = (0.35 * c4 + 0.20 * p4 + 0.25 * c5 + 0.20 * p5).detach().cpu().numpy()
            for j, val in enumerate(sc):
                out[vpos[st + j]] = val
        return out

    pool_hits = 0
    top5_hits = 0
    top25_hits = 0
    mrr25_sum = 0.0
    mrr_tail5_sum = 0.0
    hit_details = []

    with ProcessPoolExecutor(max_workers=n_workers) as ex_pool:
        for idx, (mid, gik, subc, seeds) in enumerate(targets, 1):
            so4 = _encode_query_spectra(m4, spec_by_mid.get(mid, []), dev, amp_dtype)
            so5 = _encode_query_spectra(m5, spec_by_mid.get(mid, []), dev, amp_dtype)
            if so4 is None or so5 is None:
                continue
            q4_s, q4_z = so4["q_slots"][0], so4["z_spec"][0]
            q5_s, q5_z = so5["q_slots"][0], so5["z_spec"][0]

            seed_iks = {_ik14(s) for s in seeds}
            # 3 generations of evolutionary graph search across all 14 CPUs
            beam = list(seeds[:6])
            all_pool: dict[str, tuple[str, float]] = {}  # ik14 -> (smi, score)
            for gen in range(3):
                n_mut = 60 if gen == 0 else 45
                tasks = [(s, n_mut, 1000 * idx + 100 * gen + j) for j, s in enumerate(beam)]
                cand_smis = []
                seen_gen = set(all_pool.keys()) | seed_iks
                for res_list in ex_pool.map(_mut_worker, tasks):
                    for s in res_list:
                        ik = _ik14(s)
                        if ik and ik not in seen_gen:
                            seen_gen.add(ik)
                            cand_smis.append((ik, s))
                if not cand_smis:
                    break
                scores = _score_ens(q4_s, q4_z, q5_s, q5_z, [x[1] for x in cand_smis], ex_pool)
                for (ik, s), sc in zip(cand_smis, scores):
                    if np.isfinite(sc) and sc > -1e8:
                        all_pool[ik] = (s, float(sc))
                # Next beam: top-12 highest-scoring novel candidates + top-2 original seeds
                ranked = sorted(all_pool.items(), key=lambda kv: -kv[1][1])
                beam = [v[0] for _, v in ranked[:12]]

            ranked = sorted(all_pool.items(), key=lambda kv: -kv[1][1])
            ranked_iks = [k for k, _ in ranked]
            if gik in ranked_iks:
                rk = ranked_iks.index(gik) + 1
                pool_hits += 1
                if rk <= 25:
                    top25_hits += 1
                    mrr25_sum += 1.0 / rk
                if rk <= 5:
                    top5_hits += 1
                    mrr_tail5_sum += 1.0 / (20 + rk)
                hit_details.append((mid, subc, rk, len(ranked)))

    n = len(targets)
    print(f"\n=== PURE-C3 v5 DE NOVO RESULTS on {n} MISSING C3 ({time.time()-t0:.1f}s) ===")
    print(f"  Pool recall: {pool_hits}/{n} ({100*pool_hits/n:.1f}%)")
    print(f"  Top-25:      {top25_hits}/{n} ({100*top25_hits/n:.1f}%), Standalone MRR@25={mrr25_sum/n:.5f}")
    print(f"  Top-5:       {top5_hits}/{n} ({100*top5_hits/n:.1f}%), Tail(21..25) MRR gain on C3={mrr_tail5_sum/100:.5f}")
    for d in hit_details:
        print("   HIT:", d)


if __name__ == "__main__":
    main()
