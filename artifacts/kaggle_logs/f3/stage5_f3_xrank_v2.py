"""Isolated Stage-5 Post-VT Top-25 SpecCrossRanker-v2-NP RRF Reranker (Top-2 strictly locked)."""

from __future__ import annotations

import gc
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import sgn_v3_infer as _s3
import specmolgnn_infer as _sg
import speccrossranker_infer as _sx


_ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": 0.000548580,
}


def _parse_ce(v):
    if v is None:
        return None
    if isinstance(v, (int, float, np.floating, np.integer)):
        fv = float(v)
        return fv if np.isfinite(fv) and fv > 0.0 else None
    arr = np.asarray(v, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(arr.mean()) if len(arr) > 0 else None


def _feat_worker(smi: str):
    return (_s3.featurize_molecule_v3(smi), _sg.featurize_graph_v1(smi))


def _load_specs(comp_dir: str, target_mids: set[str]) -> dict[str, list]:
    tp = os.path.join(comp_dir, "test.parquet")
    if not os.path.isfile(tp):
        hits = sorted(glob.glob(os.path.join(comp_dir, "**", "test.parquet"), recursive=True), key=len)
        assert hits, f"test.parquet not found under {comp_dir}"
        tp = hits[0]
    pf = pq.ParquetFile(tp)
    cols = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev"]
    avail = [c for c in cols if c in pf.schema_arrow.names]
    spec_by_mol: dict[str, list] = {}
    for rg in range(pf.num_row_groups):
        tdf = pf.read_row_group(rg, columns=avail).to_pandas()
        tdf["molecule_id"] = tdf["molecule_id"].astype(str)
        tdf = tdf.loc[tdf["molecule_id"].isin(target_mids)]
        if len(tdf) == 0:
            continue
        for r in tdf.itertuples(index=False):
            m = str(r.molecule_id)
            prec = float(r.precursor_mz)
            add = str(getattr(r, "adduct", "[M+H]+"))
            pol = str(getattr(r, "ionization_mode", "positive"))
            ce = _parse_ce(getattr(r, "collision_energy_ev", None))
            nm = prec - _ADDUCT_DELTAS.get(
                _s3.ADDUCT_ALIASES.get(add, add),
                1.007276 if pol.lower().startswith("p") else -1.007276,
            )
            spec_by_mol.setdefault(m, []).append((r.ms2_mzs, r.ms2_normalized_intensities, prec, nm, add, ce, pol))
    return spec_by_mol


def _build_spec3_tensors(recs: list, dev: torch.device):
    s = len(recs)
    mz = np.zeros((1, s, _s3.MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, s, _s3.MAX_PEAKS), dtype=np.int32)
    mt = np.zeros((1, s, _s3.META_DIM), dtype=np.float32)
    ad = np.zeros((1, s), dtype=np.int64)
    pl = np.zeros((1, s), dtype=np.int64)
    sv = np.ones((1, s), dtype=bool)
    for i, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs):
        f = _s3.featurize_spectrum_v3(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
        mz[0, i], it[0, i], mt[0, i], ad[0, i], pl[0, i] = (
            f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"],
        )
    t_mt, t_ad, t_pl, t_sv = (
        torch.from_numpy(mt).to(dev),
        torch.from_numpy(ad).to(dev),
        torch.from_numpy(pl).to(dev),
        torch.from_numpy(sv).to(dev),
    )
    tpk = _s3.expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), t_mt, t_pl)
    return tpk, t_mt, t_ad, t_pl, t_sv


def _rerank_rrf_locked(cands: list[str], scores: np.ndarray, w_x: float, k: float, lock_k: int) -> list[str]:
    if len(cands) <= lock_k + 1 or w_x <= 0.0:
        return cands
    sub_c = cands[lock_k:]
    sub_s = scores[lock_k:]
    finite = np.isfinite(sub_s)
    if finite.sum() < 2:
        return cands
    fill_val = float(np.nanmin(sub_s[finite])) - 1.0
    sub_s_clean = np.where(finite, sub_s, fill_val)
    base_ranks = np.arange(1, len(sub_c) + 1, dtype=np.float64)
    x_order = np.argsort(-sub_s_clean, kind="stable")
    x_ranks = np.empty_like(base_ranks)
    x_ranks[x_order] = np.arange(1, len(sub_c) + 1, dtype=np.float64)
    fused = (1.0 / (k + base_ranks)) + w_x * (1.0 / (k + x_ranks))
    new_ord = np.argsort(-fused, kind="stable")
    return cands[:lock_k] + [sub_c[i] for i in new_ord]


def main() -> None:
    t0 = time.time()
    sub_in = sys.argv[1]
    sub_out = sys.argv[2]
    pub_pq = sys.argv[3]
    comp_dir = sys.argv[4]
    ckpt_name = sys.argv[5]
    lib_gate = float(sys.argv[6])
    w_x_c23 = float(sys.argv[7])
    w_x_c1 = float(sys.argv[8])
    rrf_k = float(sys.argv[9])
    lock_k = int(sys.argv[10])
    max_mols = int(sys.argv[11])
    search_root = sys.argv[12] if len(sys.argv) > 12 else "/kaggle/input"

    hits = sorted(glob.glob(f"{search_root}/**/{ckpt_name}", recursive=True), key=len)
    assert hits, f"Checkpoint {ckpt_name} not found under {search_root}"
    ckpt_path = hits[0]

    sub_df = pd.read_csv(sub_in)
    assert list(sub_df.columns) == ["molecule_id", "smiles"], f"Bad submission columns: {sub_df.columns}"
    sub_df["molecule_id"] = sub_df["molecule_id"].astype(str)

    mol_lib: dict[str, float] = {}
    work_dir = os.path.dirname(os.path.abspath(sub_in))
    for cand_pq in (os.path.join(work_dir, "frozen_candidate_evidence.parquet"), pub_pq):
        if cand_pq and os.path.isfile(cand_pq):
            pdf = pd.read_parquet(cand_pq, columns=["molecule_id", "library_max"])
            pdf["molecule_id"] = pdf["molecule_id"].astype(str)
            mol_lib = pdf.groupby("molecule_id")["library_max"].max().fillna(0.0).to_dict()
            break

    work_indices = list(range(min(len(sub_df), max_mols))) if max_mols > 0 else list(range(len(sub_df)))
    target_mids = {str(sub_df.iloc[i]["molecule_id"]) for i in work_indices}
    spec_by_mol = _load_specs(comp_dir, target_mids)

    row_cands = {i: [s for s in str(sub_df.iloc[i]["smiles"]).split(";") if s] for i in work_indices}
    uniq_smis = sorted({s for cs in row_cands.values() for s in cs})

    nw = min(4, os.cpu_count() or 1)
    if nw > 1 and len(uniq_smis) >= 128:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            feats = list(ex.map(_feat_worker, uniq_smis, chunksize=32))
    else:
        feats = [_feat_worker(s) for s in uniq_smis]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _sx.load_speccrossranker_v1(ckpt_path, dev)
    mol_z: dict[str, torch.Tensor] = {}
    mol_s: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        bm, ba, bn, bp, bs = [], [], [], [], []
        for smi, (mf, gf) in zip(uniq_smis, feats):
            if mf is None or gf is None:
                continue
            bm.append(mf); ba.append(gf[0]); bn.append(gf[1]); bp.append(gf[2]); bs.append(smi)
            if len(bs) >= 512:
                zm, cs = net.encode_molecules(
                    torch.from_numpy(np.stack(bm)).to(dev),
                    torch.from_numpy(np.stack(ba)).to(dev),
                    torch.tensor(bn, dtype=torch.int32, device=dev),
                    torch.from_numpy(np.stack(bp)).to(dev),
                )
                for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                    mol_z[si] = zi; mol_s[si] = ci
                bm, ba, bn, bp, bs = [], [], [], [], []
        if bs:
            zm, cs = net.encode_molecules(
                torch.from_numpy(np.stack(bm)).to(dev),
                torch.from_numpy(np.stack(ba)).to(dev),
                torch.tensor(bn, dtype=torch.int32, device=dev),
                torch.from_numpy(np.stack(bp)).to(dev),
            )
            for si, zi, ci in zip(bs, zm.cpu(), cs.cpu()):
                mol_z[si] = zi; mol_s[si] = ci

        new_smiles = sub_df["smiles"].astype(str).tolist()
        n_scored = n_changed = n_c1 = n_c23 = 0
        for i in work_indices:
            mid = str(sub_df.iloc[i]["molecule_id"])
            cands = row_cands[i]
            recs = spec_by_mol.get(mid)
            if not recs or len(cands) <= lock_k + 1:
                continue
            valid_pos = [j for j, smi in enumerate(cands) if smi in mol_z]
            if len(valid_pos) < 2:
                continue
            tpk, t_mt, t_ad, t_pl, t_sv = _build_spec3_tensors(recs[:12], dev)
            zs, qs = net.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)
            cz_b = torch.stack([mol_z[cands[j]] for j in valid_pos]).to(dev)
            cs_b = torch.stack([mol_s[cands[j]] for j in valid_pos]).to(dev)
            sc_v = net.pair_head.score_query_candidates(qs[0], cs_b, zs[0], cz_b, chunk_size=256).cpu().numpy().astype(np.float64)
            scores = np.full(len(cands), np.nan, dtype=np.float64)
            for j, val in zip(valid_pos, sc_v):
                scores[j] = val

            is_c1 = float(mol_lib.get(mid, 0.0)) >= lib_gate
            if is_c1:
                n_c1 += 1
            else:
                n_c23 += 1
            reranked = _rerank_rrf_locked(cands, scores, w_x=(w_x_c1 if is_c1 else w_x_c23), k=rrf_k, lock_k=lock_k)
            assert len(reranked) == len(cands) and sorted(reranked) == sorted(cands), f"Integrity mismatch on {mid}"
            assert reranked[:lock_k] == cands[:lock_k], f"Top-{lock_k} lock violated on {mid}"
            n_scored += 1
            if reranked != cands:
                n_changed += 1
            new_smiles[i] = ";".join(reranked)

    del net, mol_z, mol_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if max_mols == 0:
        out_df = pd.DataFrame({"molecule_id": sub_df["molecule_id"], "smiles": new_smiles})
        assert len(out_df) == len(sub_df) and (out_df["molecule_id"].values == sub_df["molecule_id"].values).all()
        tmp_out = sub_out + ".tmp"
        out_df.to_csv(tmp_out, index=False)
        os.replace(tmp_out, sub_out)

    print(
        f"[stage5-f3] DONE ckpt={os.path.basename(ckpt_path)} dry={max_mols>0} dev={dev} lock_k={lock_k} | "
        f"scored={n_scored}/{len(work_indices)} changed={n_changed} c1={n_c1} c23={n_c23} | {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
