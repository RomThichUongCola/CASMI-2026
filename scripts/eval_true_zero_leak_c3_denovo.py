"""100% Zero-Leakage True Class-3 De-novo Evaluation of `Spec2MolGen-v2-EMA` on `artifacts/true_zero_leak_c3_val/`.

0% encoder leakage AND 0% decoder leakage (EVERY molecule is strictly absent from `data/raw/train.parquet`)!
Evaluates stratified across all 3 difficulty tiers:
  - Tier A  (`tier_a_hard_unseen_scaffold`): 0% in train, Murcko scaffold NEVER in train, Max-Tanimoto < 0.60!
  - Tier A2 (`tier_a2_unseen_scaffold_sim60p`): 0% in train, Murcko scaffold NEVER in train, Max-Tanimoto >= 0.60.
  - Tier B  (`tier_b_analog_known_scaffold`): 0% in train, analog on known scaffold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "src")
sys.path.insert(0, "src/casmi")
import sgn_v3_infer as _s3
import specmolgnn_infer as _sg
import speccrossranker_infer as _sx
import spec2mol_gen_infer as _gen


def _build_spec_tensors(recs: list, dev: torch.device):
    s = len(recs)
    mz = np.zeros((1, s, _s3.MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, s, _s3.MAX_PEAKS), dtype=np.int32)
    mt = np.zeros((1, s, _s3.META_DIM), dtype=np.float32)
    ad = np.zeros((1, s), dtype=np.int64)
    pl = np.ones((1, s), dtype=np.int64)
    sv = np.ones((1, s), dtype=bool)
    for i, r in enumerate(recs):
        f = _s3.featurize_spectrum_v3(r["mzs"], r["its"], r["prec"], r["nm"], r["add"], ce_ev=None, polarity=r["pol"])
        mz[0, i], it[0, i], mt[0, i], ad[0, i], pl[0, i] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], max(1, f["peak_len"])
    t_mt, t_ad, t_pl, t_sv = torch.from_numpy(mt).to(dev), torch.from_numpy(ad).to(dev), torch.from_numpy(pl).to(dev), torch.from_numpy(sv).to(dev)
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tier", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--out", default="artifacts/true_zero_leak_c3_val/v2_ema_zero_leak_eval.json")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdf = pd.read_parquet("artifacts/true_zero_leak_c3_val/true_c3_val_mols.parquet")
    sdf = pd.read_parquet("artifacts/true_zero_leak_c3_val/true_c3_val_spectra.parquet")
    sgrp = {k: g for k, g in sdf.groupby("inchikey14")}

    # Prioritize diverse public NP sources (msnlib + massbank_open_nov first, then enveda180_novel)
    src_prio = {"msnlib": 0, "massbank_open_nov": 1, "enveda180_novel": 2}
    mdf["prio"] = mdf["source"].map(src_prio).fillna(9)
    tiers = ["tier_a_hard_unseen_scaffold", "tier_a2_unseen_scaffold_sim60p", "tier_b_analog_known_scaffold"]
    chosen = []
    for t in tiers:
        sub = mdf.loc[mdf["tier"] == t].sort_values(["prio", "n_spectra", "inchikey14"], ascending=[True, False, True]).head(args.per_tier)
        chosen.append(sub)
    cdf = pd.concat(chosen, ignore_index=True)
    print(f"[zero-leak-c3] Evaluating Spec2MolGen-v2-EMA on {len(cdf)} 100%-zero-leak external mols ({args.per_tier}/tier, N={args.n_samples}) on {dev}", flush=True)

    xr = _sx.load_speccrossranker_v1("artifacts/speccrossranker_v1_full/speccrossranker_v1_full.pt", dev)
    gm = _gen.load_spec2mol_gen("artifacts/spec2mol_gen_v2/spec2mol_gen_v2_ema.pt", dev)

    mol_z, mol_s = {}, {}

    def _encode_mols(smis):
        miss = [s for s in smis if s not in mol_z]
        if not miss:
            return
        bm, ba, bn, bp, bs = [], [], [], [], []
        with torch.inference_mode():
            for s in miss:
                mf, gf = _s3.featurize_molecule_v3(s), _sg.featurize_graph_v1(s)
                if mf is not None and gf is not None:
                    bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(s)
                if len(bs) >= 128:
                    zm, cs = xr.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
                    for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                        mol_z[si] = zi; mol_s[si] = ci
                    bm, ba, bn, bp, bs = [], [], [], [], []
            if bs:
                zm, cs = xr.encode_molecules(torch.from_numpy(np.stack(bm)).to(dev), torch.from_numpy(np.stack(ba)).to(dev), torch.tensor(bn, dtype=torch.int32, device=dev), torch.from_numpy(np.stack(bp)).to(dev))
                for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                    mol_z[si] = zi; mol_s[si] = ci

    # Encode all spectra once
    q_data = []
    with torch.inference_mode():
        for r in cdf.itertuples(index=False):
            ik = str(r.inchikey14)
            grp = sgrp[ik].head(6)
            recs = [
                {"mzs": np.asarray(sr.ms2_mzs, dtype=np.float32), "its": np.asarray(sr.ms2_normalized_intensities, dtype=np.float32),
                 "prec": float(sr.precursor_mz), "nm": float(r.exact_mass), "add": str(sr.adduct), "pol": str(sr.ionization_mode)}
                for sr in grp.itertuples(index=False)
            ]
            tpk, t_mt, t_ad, t_pl, t_sv = _build_spec_tensors(recs, dev)
            zs, qs, fp, el = xr.encode_spectra_with_cond(tpk, t_mt, t_ad, t_pl, t_sv)
            q_data.append({
                "ik14": ik, "tier": str(r.tier), "source": str(r.source), "formula": str(r.formula),
                "mass": float(r.exact_mass), "max_tan": float(r.max_tanimoto_train),
                "zs": zs[0], "qs": qs[0], "fp": fp[0], "el": el[0],
            })

    summary = {}
    for mode_name, use_formula in [("formula", True), ("mass_only", False)]:
        tm0 = time.time()
        tier_stats = {t: {"n": 0, "tot": 0, "valid": 0, "m10": 0, "hit_all": 0, "b_t1": 0, "b_t5": 0, "b_mrr": 0.0, "f_mrr": 0.0} for t in tiers}
        for qi, q in enumerate(q_data):
            fv = torch.from_numpy(_gen.encode_formula_vec(q["formula"], q["mass"])).unsqueeze(0).to(dev) if use_formula else torch.zeros((1, _gen.FORMULA_DIM), dtype=torch.float32, device=dev)
            ms = torch.tensor([[q["mass"] / 1000.0]], dtype=torch.float32, device=dev)
            smis = gm.sample_smiles_batch_kv(
                q["qs"].unsqueeze(0), q["fp"].unsqueeze(0), q["zs"].unsqueeze(0), q["el"].unsqueeze(0), fv, ms,
                n_samples=args.n_samples, max_new_tokens=110, temperature=args.temp, top_p=0.92,
            )[0]
            st = tier_stats[q["tier"]]
            st["n"] += 1
            tol = q["mass"] * 10e-6
            cnt, ik2s = Counter(), {}
            for s in smis:
                st["tot"] += 1
                if not s:
                    continue
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                st["valid"] += 1
                Chem.RemoveStereochemistry(m)
                if abs(float(Descriptors.ExactMolWt(m)) - q["mass"]) <= tol:
                    st["m10"] += 1
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik:
                        cnt[ik] += 1
                        if ik not in ik2s:
                            ik2s[ik] = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            tik = q["ik14"]
            if tik in cnt:
                st["hit_all"] += 1
            f_ord = [ik for ik, _ in cnt.most_common(25)]
            if tik in f_ord:
                st["f_mrr"] += 1.0 / (f_ord.index(tik) + 1)
            if ik2s:
                _encode_mols(list(ik2s.values()))
                items = [(ik, ik2s[ik], fr) for ik, fr in cnt.items() if ik2s[ik] in mol_z]
                if items:
                    cz = torch.stack([mol_z[s] for _, s, _ in items]).to(dev)
                    cs = torch.stack([mol_s[s] for _, s, _ in items]).to(dev)
                    with torch.inference_mode():
                        sc = xr.pair_head.score_query_candidates(q["qs"], cs, q["zs"], cz, chunk_size=256).cpu().numpy()
                    bsc = sc + 0.03 * np.log1p(np.array([it[2] for it in items], dtype=np.float64))
                    b_ord = [items[i][0] for i in np.argsort(-bsc)[:25]]
                    if tik in b_ord:
                        rk = b_ord.index(tik) + 1
                        st["b_mrr"] += 1.0 / rk
                        if rk == 1:
                            st["b_t1"] += 1
                        if rk <= 5:
                            st["b_t5"] += 1
            if (qi + 1) % 20 == 0:
                print(f"  [{mode_name}] {qi+1}/{len(q_data)} ({time.time()-tm0:.1f}s)", flush=True)

        mode_out = {}
        print(f"\n=== 100% ZERO-LEAKAGE EXTERNAL CLASS-3 DE-NOVO ({mode_name}, N={args.n_samples}, T={args.temp}) ===", flush=True)
        for t in tiers:
            st = tier_stats[t]
            n = max(1, st["n"])
            rec = {
                "n": st["n"],
                "valid_rate": round(st["valid"] / max(1, st["tot"]), 4),
                "mass10ppm_rate": round(st["m10"] / max(1, st["tot"]), 4),
                "recall_all": round(st["hit_all"] / n, 4),
                "hits": st["hit_all"],
                "blend_top1": round(st["b_t1"] / n, 4),
                "blend_top5": round(st["b_t5"] / n, 4),
                "blend_mrr25": round(st["b_mrr"] / n, 5),
                "freq_mrr25": round(st["f_mrr"] / n, 5),
            }
            mode_out[t] = rec
            print(
                f"  {t:32s} | valid={rec['valid_rate']:.3f} m10={rec['mass10ppm_rate']:.3f} | "
                f"rec={rec['recall_all']:.4f} ({rec['hits']}/{rec['n']}) | t1={rec['blend_top1']:.4f} t5={rec['blend_top5']:.4f} | "
                f"blend_mrr25={rec['blend_mrr25']:.5f}",
                flush=True,
            )
        # Overall
        tot_n = sum(tier_stats[t]["n"] for t in tiers)
        tot_hits = sum(tier_stats[t]["hit_all"] for t in tiers)
        tot_mrr = sum(tier_stats[t]["b_mrr"] for t in tiers) / max(1, tot_n)
        mode_out["overall"] = {"n": tot_n, "hits": tot_hits, "recall_all": round(tot_hits / max(1, tot_n), 4), "blend_mrr25": round(tot_mrr, 5)}
        print(f"  {'OVERALL':32s} | rec={mode_out['overall']['recall_all']:.4f} ({tot_hits}/{tot_n}) | blend_mrr25={tot_mrr:.5f}", flush=True)
        summary[mode_name] = mode_out

    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\n[zero-leak-c3] Saved -> {args.out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
