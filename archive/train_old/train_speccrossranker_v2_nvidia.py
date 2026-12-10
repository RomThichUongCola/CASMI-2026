"""NVIDIA Ampere/Ada (RTX 3060 / 3090 / 4090 / L4) Trainer for SpecCrossRanker-v2.

Addresses BOTH domain-shift gaps identified for Class 2 & Class 3:
  1. Chemistry & Supervision Expansion:
       - Trains on 100% NIST-clean `train.parquet` + `35,420` new experimental GNPS/MoNA mols (`fraghub_pure_exp_v3.parquet`),
         with `true_zero_leak_c3_val` (4,435 external mols) & `np_class3_strict` strictly excluded.
       - Deprioritizes synthetic [2M+...] dimers from `enveda-180` and caps `e180` (`--max-e180-mols 110000`) while
         upweighting Natural Products / GNPS / RIKEN / MoNA during Hard-Isomer Group batching!
  2. Instrument Domain Bridging (`Orbitrap/QTOF` <-> `timsTOF`):
       - Applies `augment_peaks_timstof_np`: injects realistic low-intensity timsTOF grass peaks (0.05%..1.2%),
         m/z ±12 ppm jitter, intensity scaling, and 20% CE dropout onto clean Natural Product spectra.
  3. NVIDIA FlashAttention-2 Varlen Peak Encoding:
       - Uses `SpecCrossRankerV1._encode_peak_bucket` with automatic FlashAttention-2 Varlen unpadding when `flash_attn`
         is available (up to `MAX_PEAKS = 127`, extensible cleanly to `255` without weight changes!).
       - 100% weight-compatible with `speccrossranker_infer.py` (drop-in Kaggle Stage 4/5 checkpoint).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn

from casmi.nvidia_kernels import adduct_priority, augment_peaks_timstof_np, detect_nvidia_caps
from casmi.specgraphnet_v3 import (
    ADDUCT_ALIASES,
    ELEM_BIN_DIM,
    ELEM_DIM,
    FP_AP_DIM,
    FP_R2_DIM,
    FP_R3_DIM,
    MACCS_DESC_DIM,
    MAX_SPECTRA,
    META_DIM,
    adduct_to_id,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
)
from casmi.specmolgnn import (
    MAX_ATOMS,
    PAIR_TRIU_LEN,
    expand_atom_feat_v1_torch,
    featurize_graph_v1,
)
from casmi.specgraphnet_v3 import featurize_molecule_v3
from casmi.speccrossranker import SpecCrossRankerV1

ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": 0.000548580,
}


def _parse_ce(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float, np.floating, np.integer)):
        fv = float(v)
        return fv if np.isfinite(fv) and fv > 0.0 else None
    arr = np.asarray(v, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(arr.mean()) if len(arr) > 0 else None


def _mol_worker(item: tuple[str, str]):
    ik14, smi = item
    mf = featurize_molecule_v3(smi, canonicalize_tautomer=False)
    gf = featurize_graph_v1(smi, canonicalize_tautomer=False)
    if mf is None or gf is None:
        return None
    fhash = zlib.crc32(mf["formula"].encode("utf-8"))
    return (
        ik14,
        mf["fp_r2_u8"],
        mf["fp_r3_pack"],
        mf["fp_ap_pack"],
        mf["maccs_desc_fp16"],
        mf["elem_target"],
        mf["elem_bin"],
        gf["atom_u8"],
        np.uint8(gf["n_atoms"]),
        gf["pair_triu_u8"],
        np.float32(mf["exact_mass"]),
        np.uint32(fhash),
    )


def _featurize_peaks_flat(recs: list[tuple], max_peaks: int) -> list[tuple]:
    out = []
    for mzs, its, prec, nm, add, ce, pol, _ in recs:
        mz_a = np.asarray(mzs, dtype=np.float32).ravel()
        it_a = np.asarray(its, dtype=np.float32).ravel()
        valid = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
        mz_a, it_a = mz_a[valid], it_a[valid]
        if len(mz_a) == 0:
            continue
        it_max = float(it_a.max())
        if it_max > 0.0:
            it_a = it_a / it_max
        if len(mz_a) > max_peaks:
            keep = np.argpartition(it_a, -max_peaks)[-max_peaks:]
            mz_a, it_a = mz_a[keep], it_a[keep]
        ord_i = np.argsort(mz_a)
        mz_a, it_a = mz_a[ord_i], it_a[ord_i]
        pk = len(mz_a)
        pmz = np.zeros(max_peaks, dtype=np.float32)
        pit = np.zeros(max_peaks, dtype=np.uint16)
        pmz[:pk] = mz_a
        pit[:pk] = np.clip(np.rint(it_a * 65535.0), 0.0, 65535.0).astype(np.uint16)
        pol_sign = 1.0 if "pos" in pol.lower() else -1.0
        ce_val = float(ce) if (ce is not None and np.isfinite(ce) and ce > 0.0) else 0.0
        meta = np.array(
            [
                prec / 1000.0,
                nm / 1000.0,
                math.log1p(max(0.0, ce_val)) / 5.0,
                1.0 if ce_val > 0.0 else 0.0,
                pol_sign,
                math.log1p(pk) / 5.0,
            ],
            dtype=np.float32,
        )
        out.append((pmz, pit, meta, adduct_to_id(add), min(pk, max_peaks), 1 if pol_sign > 0 else 0, 1 if ce_val > 0 else 0))
    return out


def _scan_to_dict(
    pq_path: Path,
    exclude_keys: set[str],
    np_mols: dict[str, tuple[str, list]],
    e180_mols: dict[str, tuple[str, list]],
    max_e180: int,
    force_np: bool = False,
) -> None:
    pf = pq.ParquetFile(pq_path)
    cols = [
        "ingest_lib", "inchikey14", "normalized_smiles", "ms2_mzs",
        "ms2_normalized_intensities", "precursor_mz", "precursor_error_ppm",
        "num_peaks", "adduct", "ionization_mode", "collision_energy_ev",
    ]
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ok = (
            df["precursor_mz"].between(100.0, 1000.0)
            & (df["precursor_error_ppm"].abs() <= 20.0)
            & (df["num_peaks"] >= 3)
            & df["inchikey14"].notna()
            & df["normalized_smiles"].notna()
        )
        df = df.loc[ok]
        for r in df.itertuples(index=False):
            ik = str(r.inchikey14)
            if ik in exclude_keys:
                continue
            is_e180 = (not force_np) and (str(r.ingest_lib) == "enveda-180")
            target = e180_mols if is_e180 else np_mols
            if ik not in target:
                if is_e180 and len(e180_mols) >= max_e180:
                    continue
                target[ik] = (str(r.normalized_smiles), [])
            lst = target[ik][1]
            add = str(r.adduct)
            prio = adduct_priority(add)
            if len(lst) < 6 or prio <= 2:
                pol = str(r.ionization_mode)
                delta = ADDUCT_DELTAS.get(ADDUCT_ALIASES.get(add, add), 1.007276 if pol.lower().startswith("p") else -1.007276)
                nm = float(r.precursor_mz) - delta
                if nm > 50.0:
                    lst.append((r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), nm, add, _parse_ce(r.collision_energy_ev), pol, prio))
                    if len(lst) > 6:
                        lst.sort(key=lambda x: x[7])
                        del lst[6:]


def build_or_load_ranker_v2_cache(
    cache_dir: Path,
    train_parquet: Path,
    extra_parquet: Path | None,
    true_val_dir: Path,
    np_bench_dir: Path | None,
    max_e180_mols: int = 110000,
    max_peaks: int = 127,
) -> dict[str, Any]:
    meta_p = cache_dir / "ranker_v2_meta.json"
    if meta_p.is_file():
        print(f"[xrank-v2-cache] Loading {cache_dir}", flush=True)
        return _load_ranker_v2_cache(cache_dir)

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    nw = min(12, os.cpu_count() or 4)

    val_mols = pd.read_parquet(true_val_dir / "true_c3_val_mols.parquet")
    val_specs = pd.read_parquet(true_val_dir / "true_c3_val_spectra.parquet")
    exclude_keys = set(val_mols["inchikey14"].dropna().astype(str))
    if np_bench_dir is not None and (np_bench_dir / "np_class3_strict_mols.parquet").is_file():
        exclude_keys |= set(pd.read_parquet(np_bench_dir / "np_class3_strict_mols.parquet", columns=["inchikey14"])["inchikey14"].dropna().astype(str))

    np_mols: dict[str, tuple[str, list]] = {}
    e180_mols: dict[str, tuple[str, list]] = {}
    _scan_to_dict(train_parquet, exclude_keys, np_mols, e180_mols, max_e180=max_e180_mols, force_np=False)
    if extra_parquet is not None and extra_parquet.is_file():
        _scan_to_dict(extra_parquet, exclude_keys, np_mols, e180_mols, max_e180=0, force_np=True)
    merged: dict[str, tuple[str, list, int]] = {k: (v[0], v[1], 1) for k, v in np_mols.items() if v[1]}
    for ik, val in e180_mols.items():
        if ik not in merged and val[1]:
            merged[ik] = (val[0], val[1], 0)
    keys = list(merged.keys())
    print(f"[xrank-v2-cache] Featurizing {len(keys)} train mols (NP={len(np_mols)}, e180={len(merged)-len(np_mols)}) + 2D graphs...", flush=True)

    with ProcessPoolExecutor(max_workers=nw) as ex:
        parsed = list(ex.map(_mol_worker, [(k, merged[k][0]) for k in keys], chunksize=256))

    r2_l, r3_l, ap_l, md_l, el_l, eb_l, at_l, na_l, pt_l, mm_l, fh_l, np_l, hce_l = ([] for _ in range(13))
    ss_l, sc_l = [], []
    pmz_l, pit_l, pmt_l, pad_l, ppl_l, ppo_l = ([] for _ in range(6))
    cur_spec = 0
    for ik, res in zip(keys, parsed):
        if res is None:
            continue
        fspecs = _featurize_peaks_flat(merged[ik][1], max_peaks=max_peaks)
        if not fspecs:
            continue
        _, r2, r3, ap, md, elt, elb, atom_u8, nat, ptriu, mass, fh = res
        r2_l.append(r2); r3_l.append(r3); ap_l.append(ap); md_l.append(md)
        el_l.append(elt); eb_l.append(elb); at_l.append(atom_u8); na_l.append(nat); pt_l.append(ptriu)
        mm_l.append(mass); fh_l.append(fh); np_l.append(merged[ik][2])
        hce_l.append(1 if any(fs[6] == 1 for fs in fspecs) else 0)
        ss_l.append(cur_spec); sc_l.append(len(fspecs))
        for pmz, pit, pmt, pad, ppl, ppo, _ in fspecs:
            pmz_l.append(pmz); pit_l.append(pit); pmt_l.append(pmt)
            pad_l.append(pad); ppl_l.append(ppl); ppo_l.append(ppo)
        cur_spec += len(fspecs)

    np.save(cache_dir / "tr_r2.npy", np.stack(r2_l))
    np.save(cache_dir / "tr_r3.npy", np.stack(r3_l))
    np.save(cache_dir / "tr_ap.npy", np.stack(ap_l))
    np.save(cache_dir / "tr_md.npy", np.stack(md_l))
    np.save(cache_dir / "tr_el.npy", np.stack(el_l))
    np.save(cache_dir / "tr_eb.npy", np.stack(eb_l))
    np.save(cache_dir / "tr_atom.npy", np.stack(at_l))
    np.save(cache_dir / "tr_nat.npy", np.asarray(na_l, dtype=np.uint8))
    np.save(cache_dir / "tr_ptriu.npy", np.stack(pt_l))
    np.save(cache_dir / "tr_mass.npy", np.asarray(mm_l, dtype=np.float32))
    np.save(cache_dir / "tr_fhash.npy", np.asarray(fh_l, dtype=np.uint32))
    np.save(cache_dir / "tr_isnp.npy", np.asarray(np_l, dtype=np.uint8))
    np.save(cache_dir / "tr_hasce.npy", np.asarray(hce_l, dtype=np.uint8))
    np.save(cache_dir / "tr_sstart.npy", np.asarray(ss_l, dtype=np.int64))
    np.save(cache_dir / "tr_scount.npy", np.asarray(sc_l, dtype=np.int32))
    np.save(cache_dir / "tr_pmz.npy", np.stack(pmz_l))
    np.save(cache_dir / "tr_pit.npy", np.stack(pit_l))
    np.save(cache_dir / "tr_pmt.npy", np.stack(pmt_l))
    np.save(cache_dir / "tr_pad.npy", np.asarray(pad_l, dtype=np.int64))
    np.save(cache_dir / "tr_ppl.npy", np.asarray(ppl_l, dtype=np.int32))
    np.save(cache_dir / "tr_ppo.npy", np.asarray(ppo_l, dtype=np.uint8))

    # Build 3-tier zero-leak validation set (prioritize msnlib & massbank_open_nov physiological NP adducts)
    src_prio = {"msnlib": 0, "massbank_open_nov": 1, "enveda180_novel": 2}
    val_mols["prio"] = val_mols["source"].map(src_prio).fillna(9)
    v_sub = pd.concat(
        [g.sort_values(["prio", "n_spectra", "inchikey14"], ascending=[True, False, True]).head(64) for _, g in val_mols.groupby("tier", sort=True)],
        ignore_index=True,
    )
    vs_grp = {k: g for k, g in val_specs.groupby("inchikey14")}
    with ProcessPoolExecutor(max_workers=nw) as ex:
        v_parsed = list(ex.map(_mol_worker, [(str(r.inchikey14), str(r.smiles)) for r in v_sub.itertuples(index=False)], chunksize=32))
    vr2, vr3, vap, vmd, vat, vna, vpt = ([] for _ in range(7))
    vmz = []; vit = []; vmt = []; vad = []; vpl = []; vsv = []; vtiers = []
    for row, vres in zip(v_sub.itertuples(index=False), v_parsed):
        if vres is None or str(row.inchikey14) not in vs_grp:
            continue
        grp = vs_grp[str(row.inchikey14)].head(MAX_SPECTRA)
        recs = [(sr.ms2_mzs, sr.ms2_normalized_intensities, float(sr.precursor_mz), float(row.exact_mass), str(sr.adduct), None, str(sr.ionization_mode), 0) for sr in grp.itertuples(index=False)]
        fs = _featurize_peaks_flat(recs, max_peaks=max_peaks)
        if not fs:
            continue
        vr2.append(vres[1]); vr3.append(vres[2]); vap.append(vres[3]); vmd.append(vres[4])
        vat.append(vres[7]); vna.append(vres[8]); vpt.append(vres[9])
        vtiers.append(str(row.tier))
        mz_i = np.zeros((MAX_SPECTRA, max_peaks), dtype=np.float32)
        it_i = np.zeros((MAX_SPECTRA, max_peaks), dtype=np.uint16)
        mt_i = np.zeros((MAX_SPECTRA, META_DIM), dtype=np.float32)
        ad_i = np.zeros(MAX_SPECTRA, dtype=np.int64)
        pl_i = np.ones(MAX_SPECTRA, dtype=np.int32)
        sv_i = np.zeros(MAX_SPECTRA, dtype=bool)
        for si, (pmz, pit, pmt, pad, ppl, _, _) in enumerate(fs[:MAX_SPECTRA]):
            mz_i[si], it_i[si], mt_i[si], ad_i[si], pl_i[si], sv_i[si] = pmz, pit, pmt, pad, ppl, True
        vmz.append(mz_i); vit.append(it_i); vmt.append(mt_i); vad.append(ad_i); vpl.append(pl_i); vsv.append(sv_i)

    np.save(cache_dir / "va_r2.npy", np.stack(vr2)); np.save(cache_dir / "va_r3.npy", np.stack(vr3))
    np.save(cache_dir / "va_ap.npy", np.stack(vap)); np.save(cache_dir / "va_md.npy", np.stack(vmd))
    np.save(cache_dir / "va_atom.npy", np.stack(vat)); np.save(cache_dir / "va_nat.npy", np.asarray(vna, dtype=np.uint8))
    np.save(cache_dir / "va_ptriu.npy", np.stack(vpt))
    np.save(cache_dir / "va_pmz.npy", np.stack(vmz)); np.save(cache_dir / "va_pit.npy", np.stack(vit))
    np.save(cache_dir / "va_pmt.npy", np.stack(vmt)); np.save(cache_dir / "va_pad.npy", np.stack(vad))
    np.save(cache_dir / "va_ppl.npy", np.stack(vpl)); np.save(cache_dir / "va_psv.npy", np.stack(vsv))
    (cache_dir / "va_tiers.json").write_text(json.dumps(vtiers))

    meta = {"n_mols": len(r2_l), "n_np": int(sum(np_l)), "n_specs": cur_spec, "n_val": len(vr2), "max_peaks": max_peaks, "elapsed_sec": round(time.time() - t0, 1)}
    meta_p.write_text(json.dumps(meta, indent=2))
    print(f"[xrank-v2-cache] DONE: {meta}", flush=True)
    return _load_ranker_v2_cache(cache_dir)


def _load_ranker_v2_cache(cache_dir: Path) -> dict[str, Any]:
    out = {k.replace(".npy", ""): np.load(cache_dir / k) for k in os.listdir(cache_dir) if k.endswith(".npy")}
    out["va_tiers"] = json.loads((cache_dir / "va_tiers.json").read_text())
    return out


def _make_unique_groups(idx: np.ndarray, fhash: np.ndarray, mass: np.ndarray, group_size: int, formula_frac: float, rng: np.random.Generator) -> list[np.ndarray]:
    if len(idx) < group_size:
        return []
    perm = idx[rng.permutation(len(idx))]
    n_g = len(perm) // group_size
    n_fg = int(round(n_g * formula_frac))
    nf = n_fg * group_size
    groups = []
    if n_fg > 0:
        fp = perm[:nf]
        sf = fp[np.lexsort((rng.random(len(fp)), mass[fp], fhash[fp]))]
        groups.extend(sf[i * group_size : (i + 1) * group_size] for i in range(n_fg))
    if n_g - n_fg > 0:
        mp = perm[nf : n_g * group_size]
        sm = mp[np.argsort(mass[mp] + rng.normal(0.0, 0.05, size=len(mp)))]
        groups.extend(sm[i * group_size : (i + 1) * group_size] for i in range(n_g - n_fg))
    return groups


def make_isomer_batches(data: dict[str, Any], epoch_mols: int, batch_size: int, group_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    n_mol = len(data["tr_r2"])
    is_np = data["tr_isnp"] == 1
    np_idx = np.flatnonzero(is_np)
    e_idx = np.flatnonzero(~is_np)
    # 70% NP / 30% e180 per epoch via repeated disjoint passes so every group has zero duplicate mols!
    n_np_target = int(epoch_mols * 0.70)
    groups: list[np.ndarray] = []
    while sum(len(g) for g in groups) < n_np_target and len(np_idx) >= group_size:
        groups.extend(_make_unique_groups(np_idx, data["tr_fhash"], data["tr_mass"], group_size, 0.70, rng))
    if len(e_idx) >= group_size:
        groups.extend(_make_unique_groups(e_idx, data["tr_fhash"], data["tr_mass"], group_size, 0.70, rng))
    rng.shuffle(groups)
    gpb = batch_size // group_size
    batches = [np.concatenate(groups[i : i + gpb]) for i in range(0, len(groups) - gpb + 1, gpb)]
    return batches[: epoch_mols // batch_size]


def gather_dense_batch(data: dict[str, Any], mol_ids: np.ndarray, max_peaks: int, rng: np.random.Generator, device: torch.device):
    b = len(mol_ids)
    mz = np.zeros((b, MAX_SPECTRA, max_peaks), dtype=np.float32)
    it = np.zeros((b, MAX_SPECTRA, max_peaks), dtype=np.int32)
    mt = np.zeros((b, MAX_SPECTRA, META_DIM), dtype=np.float32)
    ad = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    pl = np.ones((b, MAX_SPECTRA), dtype=np.int64)
    sv = np.zeros((b, MAX_SPECTRA), dtype=bool)
    sstart, scount = data["tr_sstart"], data["tr_scount"]
    for bi, mid in enumerate(mol_ids):
        st, cnt = int(sstart[mid]), int(scount[mid])
        k = 1 if cnt == 1 else (1 if rng.random() < 0.30 else min(cnt, int(rng.integers(2, MAX_SPECTRA + 1))))
        chosen = [st] if cnt == 1 else rng.choice(np.arange(st, st + cnt), size=k, replace=False)
        for si, sidx in enumerate(chosen[:MAX_SPECTRA]):
            mz[bi, si] = data["tr_pmz"][sidx]
            it[bi, si] = data["tr_pit"][sidx].astype(np.int32)
            mt[bi, si] = data["tr_pmt"][sidx]
            ad[bi, si] = data["tr_pad"][sidx]
            pl[bi, si] = max(1, int(data["tr_ppl"][sidx]))
            sv[bi, si] = True
    return (
        torch.from_numpy(mz).to(device, non_blocking=True),
        torch.from_numpy(it).to(device, non_blocking=True),
        torch.from_numpy(mt).to(device, non_blocking=True),
        torch.from_numpy(ad).to(device, non_blocking=True),
        torch.from_numpy(pl).to(device, non_blocking=True),
        torch.from_numpy(sv).to(device, non_blocking=True),
        torch.from_numpy(mol_ids).to(device, non_blocking=True),
        torch.from_numpy(data["tr_isnp"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_r2"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_r3"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_ap"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_md"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_atom"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(np.maximum(data["tr_nat"][mol_ids], 1)).to(device, non_blocking=True),
        torch.from_numpy(data["tr_ptriu"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_el"][mol_ids]).to(device, non_blocking=True),
        torch.from_numpy(data["tr_eb"][mol_ids]).to(device, non_blocking=True),
    )


@torch.no_grad()
def eval_zero_leak_ranker(model: SpecCrossRankerV1, data: dict[str, Any], device: torch.device, autocast_ctx) -> dict[str, Any]:
    model.eval()
    n = len(data["va_r2"])
    zs_l, qs_l, zm_l, cs_l, fp_cos_l = [], [], [], [], []
    with autocast_ctx():
        for st in range(0, n, 64):
            ed = min(st + 64, n)
            tpk = expand_peaks_v3_torch(
                torch.from_numpy(data["va_pmz"][st:ed]).to(device),
                torch.from_numpy(data["va_pit"][st:ed].astype(np.int32)).to(device),
                torch.from_numpy(data["va_pmt"][st:ed]).to(device),
                torch.from_numpy(data["va_ppl"][st:ed]).to(device),
            )
            sout = model.encode_spectra(
                tpk, torch.from_numpy(data["va_pmt"][st:ed]).to(device),
                torch.from_numpy(data["va_pad"][st:ed]).to(device),
                torch.from_numpy(data["va_ppl"][st:ed]).to(device),
                torch.from_numpy(data["va_psv"][st:ed]).to(device),
            )
            mfeat, r2_bin, _ = expand_mol_feat_v3_torch(
                torch.from_numpy(data["va_r2"][st:ed]).to(device),
                torch.from_numpy(data["va_r3"][st:ed]).to(device),
                torch.from_numpy(data["va_ap"][st:ed]).to(device),
                torch.from_numpy(data["va_md"][st:ed]).to(device),
            )
            afeat = expand_atom_feat_v1_torch(torch.from_numpy(data["va_atom"][st:ed]).to(device), torch.from_numpy(data["va_nat"][st:ed]).to(device))
            mout = model.encode_molecules(mfeat, afeat, torch.from_numpy(data["va_nat"][st:ed]).to(device), torch.from_numpy(data["va_ptriu"][st:ed]).to(device))
            fp_p = torch.sigmoid(sout["fp_r2_logits"].float())
            cos_fp = (fp_p * r2_bin.float()).sum(dim=-1) / (fp_p.norm(dim=-1) * r2_bin.float().norm(dim=-1) + 1e-8)
            zs_l.append(sout["z_spec"].float()); qs_l.append(sout["q_slots"].float())
            zm_l.append(mout["z_mol"].float()); cs_l.append(mout["c_slots"].float())
            fp_cos_l.append(cos_fp.cpu())

    zs, qs = torch.cat(zs_l, dim=0), torch.cat(qs_l, dim=0)
    zm, cs = torch.cat(zm_l, dim=0), torch.cat(cs_l, dim=0)
    fp_cos = torch.cat(fp_cos_l, dim=0).numpy()

    mrr_cos, mrr_xrank = [], []
    for i in range(n):
        sc_cos = (zm @ zs[i]).cpu().numpy()
        sc_xr = model.pair_head.score_query_candidates(qs[i], cs, zs[i], zm).cpu().numpy()
        r_c = int((sc_cos > sc_cos[i]).sum())
        r_x = int((sc_xr > sc_xr[i]).sum())
        mrr_cos.append(1.0 / (r_c + 1) if r_c < 25 else 0.0)
        mrr_xrank.append(1.0 / (r_x + 1) if r_x < 25 else 0.0)
    tiers = data["va_tiers"]
    by_tier = {}
    for t in sorted(set(tiers)):
        idx = [i for i, x in enumerate(tiers) if x == t]
        by_tier[t] = {
            "cos_mrr25": round(float(np.mean([mrr_cos[i] for i in idx])), 4),
            "xrank_mrr25": round(float(np.mean([mrr_xrank[i] for i in idx])), 4),
            "fp_cos": round(float(np.mean([fp_cos[i] for i in idx])), 4),
        }
    return {
        "overall_cos_mrr25": round(float(np.mean(mrr_cos)), 5),
        "overall_xrank_mrr25": round(float(np.mean(mrr_xrank)), 5),
        "overall_fp_cos": round(float(np.mean(fp_cos)), 5),
        "by_tier": by_tier,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--extra-parquet", default="")
    ap.add_argument("--true-val-dir", required=True)
    ap.add_argument("--np-bench-dir", default="")
    ap.add_argument("--warm-xrank-ckpt", required=True, help="Warm-start from converged speccrossranker_v1_full.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-name", default="speccrossranker_v2_np.pt")
    ap.add_argument("--max-e180-mols", type=int, default=110000)
    ap.add_argument("--max-peaks", type=int, default=127)
    ap.add_argument("--epoch-mols", type=int, default=280000)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--backbone-lr", type=float, default=8e-5)
    ap.add_argument("--head-lr", type=float, default=2.5e-4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--timstof-noise-p", type=float, default=0.55)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--kaggle-backup-ds", default="")
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    caps = detect_nvidia_caps(device)
    if args.batch_size <= 0:
        args.batch_size = caps["rec_rank_batch"]
    assert args.batch_size % args.group_size == 0

    if caps["cuda"]:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if caps["bf16"] else torch.float16
        autocast_ctx = lambda: torch.autocast("cuda", dtype=amp_dtype)
        scaler = None if caps["bf16"] else torch.amp.GradScaler("cuda")
    else:
        autocast_ctx, scaler = nullcontext, None

    print(f"[xrank-v2-nv] caps={caps} B={args.batch_size} K={args.group_size}", flush=True)
    data = build_or_load_ranker_v2_cache(
        Path(args.cache_dir), Path(args.train_parquet),
        Path(args.extra_parquet) if args.extra_parquet else None,
        Path(args.true_val_dir),
        Path(args.np_bench_dir) if args.np_bench_dir else None,
        max_e180_mols=args.max_e180_mols, max_peaks=args.max_peaks,
    )

    model = SpecCrossRankerV1().to(device)
    ck = torch.load(args.warm_xrank_ckpt, map_location=device, weights_only=True)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
    ema_params = [p.detach().clone().float() for p in model.parameters()]

    opt = torch.optim.AdamW(model.get_param_groups(backbone_lr=args.backbone_lr, head_lr=args.head_lr), fused=caps["cuda"])
    steps_ep = max(1, args.epoch_mols // args.batch_size)
    total_steps = args.epochs * steps_ep
    warmup = max(1, min(steps_ep, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))))

    ev0 = eval_zero_leak_ranker(model, data, device, autocast_ctx)
    print(f"[xrank-v2-nv] Ep 00 baseline (zero-leak 192-way): {ev0}", flush=True)
    best_mrr = ev0["overall_xrank_mrr25"]
    rng = np.random.default_rng(args.seed)
    history = [{"epoch": 0, "eval": ev0}]

    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = make_isomer_batches(data, args.epoch_mols, args.batch_size, args.group_size, rng)
        if args.bench_steps > 0:
            batches = batches[: args.bench_steps + 4]
        t_ep = time.time()
        bench_t0 = None
        acc_loss = acc_top1 = 0.0

        for step, mol_ids in enumerate(batches, start=1):
            p_mz, p_it, p_mt, p_ad, p_pl, p_sv, t_mid, t_isnp, t_r2, t_r3, t_ap, t_md, t_at, t_na, t_pt, t_el, t_eb = gather_dense_batch(
                data, mol_ids, args.max_peaks, rng, device
            )
            p_mz, p_it, p_mt, p_pl = augment_peaks_timstof_np(p_mz, p_it, p_mt, p_pl, is_clean_non_e180=t_isnp, noise_prob=args.timstof_noise_p)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                tpk = expand_peaks_v3_torch(p_mz, p_it, p_mt, p_pl)
                sout = model.encode_spectra(tpk, p_mt, p_ad, p_pl, p_sv)
                mfeat, r2_bin, _ = expand_mol_feat_v3_torch(t_r2, t_r3, t_ap, t_md)
                afeat = expand_atom_feat_v1_torch(t_at, t_na)
                mout = model.encode_molecules(mfeat, afeat, t_na, t_pt)
                losses = model.compute_losses(sout, mout, t_mid, r2_bin, t_el, t_eb, group_size=args.group_size)
                loss = losses["total"]
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                opt.step()
            sched.step()
            if step % 4 == 0:
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, [p.detach().float() for p in model.parameters()], 1.0 - (0.999 ** 4))
            acc_loss += float(loss.detach().item())
            acc_top1 += float(losses["g_top1"].detach().item())
            if args.bench_steps > 0 and step == 4:
                if caps["cuda"]:
                    torch.cuda.synchronize()
                bench_t0 = time.time()

        if args.bench_steps > 0:
            if caps["cuda"]:
                torch.cuda.synchronize()
            dt = max(1e-3, time.time() - (bench_t0 or t_ep))
            sps = max(1, len(batches) - 4) / dt
            avg_l = acc_loss / max(1, len(batches))
            avg_t1 = acc_top1 / max(1, len(batches))
            assert math.isfinite(avg_l), f"Non-finite bench loss: {avg_l}"
            print(f"[XRANK-V2-BENCH] flash_attn_2={caps['flash_attn_2']} B={args.batch_size} | loss={avg_l:.4f} g_top1={avg_t1:.4f} | {sps:.2f} step/s | {sps*args.batch_size:.0f} mol/s | est_ep={steps_ep/sps:.1f}s", flush=True)
            return

        ep_dt = time.time() - t_ep
        rec: dict[str, Any] = {"epoch": epoch, "loss": round(acc_loss / len(batches), 4), "g_top1": round(acc_top1 / len(batches), 4), "sec": round(ep_dt, 1)}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = eval_zero_leak_ranker(model, data, device, autocast_ctx)
            rec["eval"] = ev
            print(f"[xrank-v2-nv] Ep {epoch:02d}/{args.epochs} | loss={rec['loss']} g_top1={rec['g_top1']} | eval={ev} | {ep_dt:.1f}s", flush=True)
            if ev["overall_xrank_mrr25"] >= best_mrr or epoch == args.epochs:
                best_mrr = max(best_mrr, ev["overall_xrank_mrr25"])
                sd = {k: v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"state_dict": sd, "epoch": epoch, "eval": ev}, out_dir / args.ckpt_name)
                sd_ema = {k: p.detach().cpu().to(torch.float16) if p.is_floating_point() else p.detach().cpu() for (k, _), p in zip(model.named_parameters(), ema_params)}
                state_keys = set(model.state_dict().keys())
                for bk, bv in model.named_buffers():
                    if bk in state_keys:
                        sd_ema[bk] = bv.detach().cpu()
                torch.save({"state_dict": sd_ema, "epoch": epoch, "eval": ev}, out_dir / args.ckpt_name.replace(".pt", "_ema.pt"))
        else:
            print(f"[xrank-v2-nv] Ep {epoch:02d}/{args.epochs} | loss={rec['loss']} g_top1={rec['g_top1']} | {ep_dt:.1f}s", flush=True)
        history.append(rec)
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if args.kaggle_backup_ds and (epoch % args.eval_every == 0 or epoch == args.epochs) and (out_dir / args.ckpt_name).exists():
            stage = out_dir / "_kb_stage"
            shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir(parents=True)
            shutil.copy2(out_dir / args.ckpt_name, stage / args.ckpt_name)
            ema_p = out_dir / args.ckpt_name.replace(".pt", "_ema.pt")
            if ema_p.exists():
                shutil.copy2(ema_p, stage / ema_p.name)
            shutil.copy2(out_dir / "progress.json", stage / "progress.json")
            (stage / "dataset-metadata.json").write_text(
                json.dumps({"title": args.kaggle_backup_ds.split("/")[-1].replace("-", " ").title(), "id": args.kaggle_backup_ds, "licenses": [{"name": "CC0-1.0"}]}, indent=2)
            )
            rc = subprocess.run(["kaggle", "datasets", "status", args.kaggle_backup_ds], capture_output=True).returncode
            cmd = ["kaggle", "datasets", "version" if rc == 0 else "create", "-p", str(stage), "--dir-mode", "zip"] + (["-m", f"v2-nv ep{epoch} mrr={best_mrr:.5f}"] if rc == 0 else [])
            r2 = subprocess.run(cmd, capture_output=True, text=True)
            print(f"[backup] rc={r2.returncode} -> {args.kaggle_backup_ds}", flush=True)
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
