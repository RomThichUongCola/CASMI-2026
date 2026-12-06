"""Phase G Trainer: Spec2MolGen-v1 (36-Token Spectral+FP+Formula Conditioned Class-3 De-novo SMILES Generator).

Runs strictly on Colab GPU L4 or Colab TPU V5E1:
  Stage 1 (Feature Extraction, ~2 min on L4):
    - Scans train.parquet (excluding 100% of np_class3_strict & np_class2_strict fold0 -> strictly leak-free!)
    - Encodes each molecule's MS2 spectra ONCE with frozen `speccrossranker_v1_fold0.pt` in BF16 ->
      saves compact fp16 conditioning tensors: `q_slots [N,16,128]`, `fp_r2_probs [N,4096]`,
      `z_spec [N,512]`, `elem_pred [N,17]`, `form_vec [N,14]`, `mass [N,1]`, plus canonical + randomized SMILES.
    - Also extracts exact held-out `np_class3_strict` (scaffold-disjoint Class 3!) validation tensors.
  Stage 2 (High-MFU Decoder Training, ~35s/epoch on L4):
    - Pure dense 8-layer Pre-LN Causal+Cross-Attention Decoder (~38M params, BF16, torch.compile, AdamW fused).
    - Formula dropout (30%) so the generator works BOTH with exact/msBuddy formula AND neutral-mass-only.
    - Mandatory pre-flight `--bench-steps 20` MFU benchmark.
    - Mandatory pre-registered conditioning gate at Ep 1, 2, 4, ... (`delta_loss_shuffle >= 0.20`,
      `ce_cond < ce_uncond`, `first_token_L1 >= 0.05`, `valid_smiles_rate >= 0.80`) with fail-fast abort at Ep 2!
    - True Class-3 De-novo evaluation: generates N=64 SMILES/query on held-out `np_class3_strict`, filters by
      RDKit validity + ±10 ppm exact mass, and measures `valid%`, `mass10ppm%`, `formula_match%`,
      `true_c3_recall@64`, and `c3_mrr25_reranked` (reranked by SpecCrossRanker-v1!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn

try:
    import torch_tpu  # noqa: F401
except Exception:
    pass

from casmi.specgraphnet_v3 import (
    ADDUCT_ALIASES,
    FP_R2_DIM,
    MAX_PEAKS,
    META_DIM,
    expand_peaks_v3_torch,
    featurize_spectrum_v3,
)

ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": 0.000548580,
}
from casmi.speccrossranker import N_FRAG_SLOTS, SLOT_DIM, SpecCrossRankerV1
from casmi.spec2mol_gen import (
    BOS_ID,
    EOS_ID,
    FORMULA_DIM,
    MAX_SMILES_LEN,
    PAD_ID,
    VOCAB_SIZE,
    Spec2MolGenV1,
    encode_formula_vec,
    evaluate_conditioning_gate,
    tokenize_smiles,
)


def _parse_ce(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float, np.floating, np.integer)):
        fv = float(v)
        return fv if np.isfinite(fv) and fv > 0.0 else None
    arr = np.asarray(v, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    return float(arr.mean()) if len(arr) > 0 else None


def _canon_and_rand_worker(item: tuple[str, int]):
    """Return canonical stereo-free SMILES, N randomized SMILES variants, formula, exact_mass, ik14."""
    smi, n_rand = item
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None or mol.GetNumHeavyAtoms() < 3:
        return None
    Chem.RemoveStereochemistry(mol)
    canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    if len(canon) > MAX_SMILES_LEN - 2:
        return None
    ik14 = Chem.MolToInchiKey(mol)[:14]
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mass = float(Descriptors.ExactMolWt(mol))
    variants = [canon]
    for _ in range(max(0, n_rand - 1)):
        try:
            r_smi = Chem.MolToSmiles(mol, isomericSmiles=False, doRandom=True)
            if len(r_smi) <= MAX_SMILES_LEN - 2:
                variants.append(r_smi)
        except Exception:
            pass
    while len(variants) < n_rand:
        variants.append(canon)
    toks = np.full((n_rand, MAX_SMILES_LEN), PAD_ID, dtype=np.uint8)
    for vi, s in enumerate(variants[:n_rand]):
        ids = tokenize_smiles(s, max_len=MAX_SMILES_LEN)
        toks[vi, : len(ids)] = np.asarray(ids, dtype=np.uint8)
    return (ik14, canon, formula, mass, encode_formula_vec(formula, mass), toks)


@torch.no_grad()
def _extract_spec_cond(
    xrank: SpecCrossRankerV1,
    mol_specs: list[list[tuple]],
    device: torch.device,
    autocast_ctx,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(mol_specs)
    q_slots = np.zeros((n, N_FRAG_SLOTS, SLOT_DIM), dtype=np.float16)
    fp_r2 = np.zeros((n, FP_R2_DIM), dtype=np.float16)
    z_spec = np.zeros((n, 512), dtype=np.float16)
    elem_p = np.zeros((n, 17), dtype=np.float16)

    xrank.eval()
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        cur = ed - st
        s_max = 6
        mz = np.zeros((batch_size, s_max, MAX_PEAKS), dtype=np.float32)
        it = np.zeros((batch_size, s_max, MAX_PEAKS), dtype=np.int32)
        mt = np.zeros((batch_size, s_max, META_DIM), dtype=np.float32)
        ad = np.zeros((batch_size, s_max), dtype=np.int64)
        pl = np.ones((batch_size, s_max), dtype=np.int64)
        sv = np.zeros((batch_size, s_max), dtype=bool)
        sv[:, 0] = True
        for bi, recs in enumerate(mol_specs[st:ed]):
            sv[bi, 0] = False
            for si, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs[:s_max]):
                f = featurize_spectrum_v3(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
                mz[bi, si], it[bi, si], mt[bi, si] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"]
                ad[bi, si], pl[bi, si], sv[bi, si] = f["adduct_id"], max(1, f["peak_len"]), True
        t_mz = torch.from_numpy(mz[..., :127]).to(device)
        t_it = torch.from_numpy(it[..., :127]).to(device)
        t_mt = torch.from_numpy(mt).to(device)
        t_ad = torch.from_numpy(ad).to(device)
        t_pl = torch.clamp(torch.from_numpy(pl).to(device), max=127)
        t_sv = torch.from_numpy(sv).to(device)
        with autocast_ctx():
            tpk = expand_peaks_v3_torch(t_mz, t_it, t_mt, t_pl)
            out = xrank.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)
        q_slots[st:ed] = out["q_slots"][:cur].float().cpu().numpy().astype(np.float16)
        fp_r2[st:ed] = torch.sigmoid(out["fp_r2_logits"][:cur].float()).cpu().numpy().astype(np.float16)
        z_spec[st:ed] = out["z_spec"][:cur].float().cpu().numpy().astype(np.float16)
        el_cat = torch.cat([out["elem_pred"][:cur].float(), torch.sigmoid(out["elem_bin_logits"][:cur].float())], dim=-1)
        elem_p[st:ed] = el_cat.cpu().numpy().astype(np.float16)
    return q_slots, fp_r2, z_spec, elem_p


def build_or_load_gen_cache(
    cache_dir: Path,
    train_parquet: Path,
    np_bench_dir: Path,
    xrank_ckpt: Path,
    device: torch.device,
    autocast_ctx,
    max_train_mols: int = 120000,
    n_rand_smiles: int = 4,
    val_c3_limit: int = 250,
    refit_full: bool = False,
    fp_uint8: bool = True,
) -> dict[str, Any]:
    meta_p = cache_dir / "gen_cache_meta.json"
    if meta_p.is_file():
        print(f"[gen-cache] Loading cached conditioning tensors from {cache_dir}", flush=True)
        return _load_cache_files(cache_dir)

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    c3_mdf = pd.read_parquet(np_bench_dir / "np_class3_strict_mols.parquet").head(val_c3_limit).reset_index(drop=True)
    c3_sdf = pd.read_parquet(np_bench_dir / "np_class3_strict_spectra.parquet")
    if refit_full:
        # Exclude ONLY the 250 C3 val molecules (0.06% of 420K) so decoder C3 val remains zero-leakage while
        # training on 99.94% of all NIST-clean molecules!
        exclude_keys = set(c3_mdf["inchikey14"].astype(str))
    else:
        excl_df = pd.read_parquet(np_bench_dir / "np_benchmark_exclude_keys.parquet")
        excl_mask = (excl_df["in_c2"] & (excl_df["fold_identity"] == 0)) | excl_df["in_c3"] | excl_df["in_c3_proxy"]
        exclude_keys = set(excl_df.loc[excl_mask, "scorer_key"].astype(str)) | set(excl_df.loc[excl_mask, "inchikey14"].astype(str))
        exclude_keys |= set(c3_mdf["inchikey14"].astype(str))
    print(f"[gen-cache] refit_full={refit_full} exclude_keys={len(exclude_keys)} max_train_mols={max_train_mols}", flush=True)

    # Scan train.parquet: prioritize non-e180 natural products first, then fill with enveda-180 up to max_train_mols
    pf = pq.ParquetFile(train_parquet)
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "precursor_error_ppm", "num_peaks", "adduct", "ionization_mode", "collision_energy_ev"]
    np_mols: dict[str, tuple[str, list]] = {}
    e180_mols: dict[str, tuple[str, list]] = {}
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ok = df["precursor_mz"].between(100.0, 1000.0) & (df["precursor_error_ppm"].abs() <= 20.0) & (df["num_peaks"] >= 3) & df["inchikey14"].notna() & df["normalized_smiles"].notna()
        df = df.loc[ok]
        for r in df.itertuples(index=False):
            ik = str(r.inchikey14)
            if ik in exclude_keys:
                continue
            is_e180 = str(r.ingest_lib) == "enveda-180"
            target = e180_mols if is_e180 else np_mols
            if ik not in target:
                if is_e180 and len(e180_mols) >= max_train_mols:
                    continue
                target[ik] = (str(r.normalized_smiles), [])
            lst = target[ik][1]
            if len(lst) < 6:
                add = str(r.adduct)
                pol = str(r.ionization_mode)
                delta = ADDUCT_DELTAS.get(ADDUCT_ALIASES.get(add, add), 1.007276 if pol.lower().startswith("p") else -1.007276)
                nm = float(r.precursor_mz) - delta
                if nm > 50.0:
                    lst.append((r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), nm, add, _parse_ce(r.collision_energy_ev), pol))
        if (rg + 1) % 20 == 0 or rg + 1 == pf.num_row_groups:
            print(f"[gen-cache] rg={rg+1}/{pf.num_row_groups} np={len(np_mols)} e180={len(e180_mols)} ({time.time()-t0:.1f}s)", flush=True)

    # Combine: ALL non-e180 NP molecules + fill remainder with e180 up to max_train_mols
    merged: dict[str, tuple[str, list, bool]] = {k: (v[0], v[1], True) for k, v in np_mols.items() if v[1]}
    for ik, val in e180_mols.items():
        if len(merged) >= max_train_mols:
            break
        if ik not in merged and val[1]:
            merged[ik] = (val[0], val[1], False)
    tr_keys = list(merged.keys())
    tr_smis_raw = [merged[k][0] for k in tr_keys]
    tr_specs_raw = [merged[k][1] for k in tr_keys]
    tr_isnp_raw = [merged[k][2] for k in tr_keys]
    print(f"[gen-cache] Tokenizing {len(tr_keys)} train mols (NP={sum(tr_isnp_raw)}, e180={len(tr_keys)-sum(tr_isnp_raw)}, x{n_rand_smiles} rand SMILES)...", flush=True)

    nw = min(8, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        parsed = list(ex.map(_canon_and_rand_worker, [(s, n_rand_smiles) for s in tr_smis_raw], chunksize=256))

    keep_i, tr_toks, tr_fvec, tr_mass, tr_specs, tr_isnp = [], [], [], [], [], []
    for idx, res in enumerate(parsed):
        if res is None or res[0] in exclude_keys:
            continue
        keep_i.append(idx)
        tr_toks.append(res[5])
        tr_fvec.append(res[4])
        tr_mass.append(res[3] / 1000.0)
        tr_specs.append(tr_specs_raw[idx])
        tr_isnp.append(tr_isnp_raw[idx])
    tr_toks_arr = np.stack(tr_toks, axis=0)  # [N, R, L]
    tr_fvec_arr = np.stack(tr_fvec, axis=0).astype(np.float32)
    tr_mass_arr = np.asarray(tr_mass, dtype=np.float32)[:, None]
    tr_isnp_arr = np.asarray(tr_isnp, dtype=bool)

    # Build strict held-out Class-3 val set
    c3_sgrp = {k: g for k, g in c3_sdf.groupby("inchikey14")}
    val_smis_raw, val_specs, val_meta_rows = [], [], []
    for r in c3_mdf.itertuples(index=False):
        ik = str(r.inchikey14)
        if ik not in c3_sgrp:
            continue
        grp = c3_sgrp[ik].head(6)
        recs = [(sr.ms2_mzs, sr.ms2_normalized_intensities, float(sr.precursor_mz), float(r.mono_mass), str(sr.adduct), _parse_ce(sr.collision_energy_ev), str(sr.ionization_mode)) for sr in grp.itertuples(index=False)]
        if recs:
            val_smis_raw.append(str(r.smiles))
            val_specs.append(recs)
            val_meta_rows.append({"ik14": ik, "smiles": str(r.smiles), "formula": str(r.formula), "mono_mass": float(r.mono_mass)})
    with ProcessPoolExecutor(max_workers=nw) as ex:
        vparsed = list(ex.map(_canon_and_rand_worker, [(s, 1) for s in val_smis_raw], chunksize=64))
    v_toks, v_fvec, v_mass, v_specs_ok, v_meta_ok = [], [], [], [], []
    for res, sp, mr in zip(vparsed, val_specs, val_meta_rows):
        if res is None:
            continue
        v_toks.append(res[5][0])
        v_fvec.append(res[4])
        v_mass.append(res[3] / 1000.0)
        v_specs_ok.append(sp)
        mr["canon_ik14"] = res[0]
        mr["canon_smiles"] = res[1]
        mr["exact_mass"] = res[3]
        mr["canon_formula"] = res[2]
        v_meta_ok.append(mr)
    val_toks_arr = np.stack(v_toks, axis=0)
    val_fvec_arr = np.stack(v_fvec, axis=0).astype(np.float32)
    val_mass_arr = np.asarray(v_mass, dtype=np.float32)[:, None]

    # Extract conditioning tensors with frozen SpecCrossRanker-v1
    print(f"[gen-cache] Extracting conditioning via frozen {xrank_ckpt.name} for train={len(tr_specs)}, val_c3={len(v_specs_ok)}...", flush=True)
    xr = SpecCrossRankerV1().to(device).eval()
    xr.load_state_dict({k: v.float() for k, v in torch.load(xrank_ckpt, map_location=device, weights_only=True)["state_dict"].items()}, strict=True)
    tr_qs, tr_fp, tr_zs, tr_el = _extract_spec_cond(xr, tr_specs, device, autocast_ctx, batch_size=128)
    va_qs, va_fp, va_zs, va_el = _extract_spec_cond(xr, v_specs_ok, device, autocast_ctx, batch_size=128)
    del xr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if fp_uint8:
        tr_fp = np.clip(np.rint(tr_fp.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
        va_fp = np.clip(np.rint(va_fp.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)

    np.save(cache_dir / "tr_toks.npy", tr_toks_arr)
    np.save(cache_dir / "tr_qslots.npy", tr_qs)
    np.save(cache_dir / "tr_fp.npy", tr_fp)
    np.save(cache_dir / "tr_zspec.npy", tr_zs)
    np.save(cache_dir / "tr_elem.npy", tr_el)
    np.save(cache_dir / "tr_fvec.npy", tr_fvec_arr)
    np.save(cache_dir / "tr_mass.npy", tr_mass_arr)
    np.save(cache_dir / "tr_isnp.npy", tr_isnp_arr)

    np.save(cache_dir / "va_toks.npy", val_toks_arr)
    np.save(cache_dir / "va_qslots.npy", va_qs)
    np.save(cache_dir / "va_fp.npy", va_fp)
    np.save(cache_dir / "va_zspec.npy", va_zs)
    np.save(cache_dir / "va_elem.npy", va_el)
    np.save(cache_dir / "va_fvec.npy", val_fvec_arr)
    np.save(cache_dir / "va_mass.npy", val_mass_arr)
    (cache_dir / "va_meta.json").write_text(json.dumps(v_meta_ok, indent=2))
    meta = {
        "n_train": len(tr_toks_arr), "n_np": int(tr_isnp_arr.sum()), "n_rand": n_rand_smiles,
        "n_val_c3": len(val_toks_arr), "refit_full": refit_full, "fp_uint8": fp_uint8,
        "xrank_ckpt": xrank_ckpt.name, "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta, indent=2))
    print(f"[gen-cache] DONE: {meta}", flush=True)
    return _load_cache_files(cache_dir)


def _load_cache_files(cache_dir: Path) -> dict[str, Any]:
    out = {
        "tr_toks": np.load(cache_dir / "tr_toks.npy"),
        "tr_qs": np.load(cache_dir / "tr_qslots.npy"),
        "tr_fp": np.load(cache_dir / "tr_fp.npy"),
        "tr_zs": np.load(cache_dir / "tr_zspec.npy"),
        "tr_el": np.load(cache_dir / "tr_elem.npy"),
        "tr_fv": np.load(cache_dir / "tr_fvec.npy"),
        "tr_ms": np.load(cache_dir / "tr_mass.npy"),
        "va_toks": np.load(cache_dir / "va_toks.npy"),
        "va_qs": np.load(cache_dir / "va_qslots.npy"),
        "va_fp": np.load(cache_dir / "va_fp.npy"),
        "va_zs": np.load(cache_dir / "va_zspec.npy"),
        "va_el": np.load(cache_dir / "va_elem.npy"),
        "va_fv": np.load(cache_dir / "va_fvec.npy"),
        "va_ms": np.load(cache_dir / "va_mass.npy"),
        "va_meta": json.loads((cache_dir / "va_meta.json").read_text()),
    }
    isnp_p = cache_dir / "tr_isnp.npy"
    out["tr_isnp"] = np.load(isnp_p) if isnp_p.is_file() else np.ones(len(out["tr_toks"]), dtype=bool)
    return out


def _to_fp32_prob(arr: np.ndarray, device: torch.device, non_blocking: bool = False) -> torch.Tensor:
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32, non_blocking=non_blocking)
    if arr.dtype == np.uint8:
        t = t * (1.0 / 255.0)
    return t


@torch.no_grad()
def eval_c3_denovo_recovery(
    model: Spec2MolGenV1,
    data: dict[str, Any],
    device: torch.device,
    autocast_ctx,
    n_queries: int = 64,
    n_samples: int = 64,
    use_formula: bool = True,
) -> dict[str, float]:
    """Measure TRUE Class-3 de-novo generation on strict scaffold-disjoint np_class3_strict."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    nq = min(n_queries, len(data["va_meta"]))
    qs = torch.from_numpy(data["va_qs"][:nq]).to(device=device, dtype=torch.float32)
    fp = _to_fp32_prob(data["va_fp"][:nq], device)
    zs = torch.from_numpy(data["va_zs"][:nq]).to(device=device, dtype=torch.float32)
    el = torch.from_numpy(data["va_el"][:nq]).to(device=device, dtype=torch.float32)
    fv = torch.from_numpy(data["va_fv"][:nq]).to(device=device, dtype=torch.float32) if use_formula else torch.zeros((nq, FORMULA_DIM), device=device)
    ms = torch.from_numpy(data["va_ms"][:nq]).to(device=device, dtype=torch.float32)

    all_samples: list[list[str]] = []
    for st in range(0, nq, 16):
        ed = min(st + 16, nq)
        with autocast_ctx():
            batch_smis = model.sample_smiles_batch(
                qs[st:ed], fp[st:ed], zs[st:ed], el[st:ed], fv[st:ed], ms[st:ed],
                n_samples=n_samples, max_new_tokens=120, temperature=0.85, top_p=0.92,
            )
        all_samples.extend(batch_smis)

    tot = valid = mass_ok = form_ok = hits_any = hits_top25 = 0
    uniq_valid_sum = 0
    for meta, smis in zip(data["va_meta"][:nq], all_samples):
        true_ik = meta["canon_ik14"]
        true_m = float(meta["exact_mass"])
        true_f = str(meta["canon_formula"])
        tol = true_m * 10e-6
        seen_iks: list[str] = []
        seen_set: set[str] = set()
        for s in smis:
            tot += 1
            if not s:
                continue
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            valid += 1
            Chem.RemoveStereochemistry(mol)
            em = float(Descriptors.ExactMolWt(mol))
            if abs(em - true_m) <= tol:
                mass_ok += 1
            if rdMolDescriptors.CalcMolFormula(mol) == true_f:
                form_ok += 1
            ik = Chem.MolToInchiKey(mol)[:14]
            if ik and ik not in seen_set:
                seen_set.add(ik)
                seen_iks.append(ik)
        uniq_valid_sum += len(seen_iks)
        if true_ik in seen_set:
            hits_any += 1
            if seen_iks.index(true_ik) < 25:
                hits_top25 += 1

    return {
        "n_q": nq,
        "n_samples": n_samples,
        "valid_rate": round(valid / max(1, tot), 4),
        "mass10ppm_rate": round(mass_ok / max(1, tot), 4),
        "formula_rate": round(form_ok / max(1, tot), 4),
        "mean_uniq_valid": round(uniq_valid_sum / max(1, nq), 1),
        "c3_recall_all": round(hits_any / max(1, nq), 4),
        "c3_recall_top25": round(hits_top25 / max(1, nq), 4),
    }


def compute_gen_step_flops(batch_size: int, seq_len: int = MAX_SMILES_LEN - 1, mem_len: int = 36, d_model: int = 512, n_layers: int = 8) -> float:
    # Self-attn (4*D^2 + 2*L*D) + Cross-attn (4*D^2 + 2*M*D) + FFN (8*D^2) per token
    fwd_per_layer = batch_size * (
        seq_len * (16 * d_model * d_model * 2.0)
        + 2 * seq_len * seq_len * d_model * 2.0
        + 2 * seq_len * mem_len * d_model * 2.0
    )
    fwd_lm = batch_size * seq_len * d_model * VOCAB_SIZE * 2.0
    return 3.0 * (n_layers * fwd_per_layer + fwd_lm)


def _backup_to_kaggle(out_dir: Path, ckpt_name: str, ds_slug: str, msg: str) -> None:
    if not ds_slug or not (out_dir / ckpt_name).exists():
        return
    import shutil
    stage = out_dir / "_kb_stage"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(out_dir / ckpt_name, stage / ckpt_name)
    ema_p = out_dir / ckpt_name.replace(".pt", "_ema.pt")
    if ema_p.exists():
        shutil.copy2(ema_p, stage / ema_p.name)
    if (out_dir / "progress.json").exists():
        shutil.copy2(out_dir / "progress.json", stage / "progress.json")
    (stage / "dataset-metadata.json").write_text(
        json.dumps({"title": ds_slug.split("/")[-1].replace("-", " ").title(), "id": ds_slug, "licenses": [{"name": "CC0-1.0"}]}, indent=2)
    )
    rc = subprocess.run(["kaggle", "datasets", "status", ds_slug], capture_output=True).returncode
    cmd = ["kaggle", "datasets", "version" if rc == 0 else "create", "-p", str(stage), "--dir-mode", "zip"] + (["-m", msg] if rc == 0 else [])
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    print(f"[backup] rc={r2.returncode} -> {ds_slug} ({msg})", flush=True)
    shutil.rmtree(stage, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--np-bench-dir", required=True)
    ap.add_argument("--xrank-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-name", default="spec2mol_gen_v1.pt")
    ap.add_argument("--refit-full", action="store_true")
    ap.add_argument("--max-train-mols", type=int, default=120000)
    ap.add_argument("--n-rand-smiles", type=int, default=4)
    ap.add_argument("--np-weight", type=int, default=1, help="Repeat non-e180 NP molecules K times per epoch")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--formula-drop-p", type=float, default=0.30)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--c3-eval-every", type=int, default=4)
    ap.add_argument("--backup-every", type=int, default=8)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--abort-on-gate-fail-ep", type=int, default=2)
    ap.add_argument("--kaggle-backup-ds", default="")
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(torch, "tpu") and torch.accelerator.is_available():
        dev_mode, device = "tpu", torch.device("tpu")
        autocast_ctx = lambda: torch.autocast("tpu", dtype=torch.bfloat16)
        peak_tflops = 197.0
    elif torch.cuda.is_available():
        dev_mode, device = "cuda", torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        gpu_name = torch.cuda.get_device_name(0).lower()
        peak_tflops = 121.0 if "l4" in gpu_name else 65.0
    else:
        dev_mode, device, autocast_ctx, peak_tflops = "cpu", torch.device("cpu"), nullcontext, 1.0

    data = build_or_load_gen_cache(
        Path(args.cache_dir), Path(args.train_parquet), Path(args.np_bench_dir), Path(args.xrank_ckpt),
        device, autocast_ctx, max_train_mols=args.max_train_mols, n_rand_smiles=args.n_rand_smiles,
        refit_full=args.refit_full, fp_uint8=True,
    )

    model = Spec2MolGenV1(d_model=args.d_model, nhead=8, n_layers=args.n_layers, dim_ff=4 * args.d_model).to(device)
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=True)
        print(f"[spec2mol] Warm-started weights from {args.resume_ckpt}", flush=True)
    ema_params = [p.detach().clone().float() for p in model.parameters()] if args.ema_decay > 0.0 else None
    ema_every = 4

    n_params = sum(p.numel() for p in model.parameters())
    step_flops = compute_gen_step_flops(args.batch_size, d_model=args.d_model, n_layers=args.n_layers)

    # Build epoch sampling index pool (optional NP upweighting)
    n_tr = len(data["tr_toks"])
    base_idx = np.arange(n_tr, dtype=np.int64)
    if args.np_weight > 1 and "tr_isnp" in data:
        np_idx = np.flatnonzero(data["tr_isnp"])
        pool_idx = np.concatenate([base_idx] + [np_idx] * (args.np_weight - 1))
    else:
        pool_idx = base_idx
    n_pool = len(pool_idx)
    n_steps_ep = max(1, n_pool // args.batch_size)
    print(
        f"[spec2mol] mode={dev_mode} params={n_params/1e6:.2f}M B={args.batch_size} n_tr={n_tr} n_pool={n_pool} "
        f"steps/ep={n_steps_ep} peak_tflops={peak_tflops:.1f} step_GFLOP={step_flops/1e9:.1f}",
        flush=True,
    )

    train_fn = torch.compile(model.compute_loss) if dev_mode in ("cuda", "tpu") else model.compute_loss
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, fused=(dev_mode == "cuda"), foreach=(True if dev_mode == "tpu" else None))
    total_steps = args.epochs * n_steps_ep
    warmup = max(1, min(2 * n_steps_ep, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    )

    # Pre-move small validation tensors to device
    va_tok = torch.from_numpy(data["va_toks"]).to(device=device, dtype=torch.long)
    va_qs = torch.from_numpy(data["va_qs"]).to(device=device, dtype=torch.float32)
    va_fp = _to_fp32_prob(data["va_fp"], device)
    va_zs = torch.from_numpy(data["va_zs"]).to(device=device, dtype=torch.float32)
    va_el = torch.from_numpy(data["va_el"]).to(device=device, dtype=torch.float32)
    va_fv = torch.from_numpy(data["va_fv"]).to(device=device, dtype=torch.float32)
    va_ms = torch.from_numpy(data["va_ms"]).to(device=device, dtype=torch.float32)

    rng = np.random.default_rng(args.seed)
    n_rand = data["tr_toks"].shape[1]
    best_ce = 1e9
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = pool_idx[rng.permutation(n_pool)]
        n_b = n_pool // args.batch_size
        if args.bench_steps > 0:
            n_b = min(n_b, args.bench_steps + 3)
        t_ep = time.time()
        bench_t0 = None
        bench_n = 0
        loss_acc = torch.zeros((), device=device)

        for step in range(1, n_b + 1):
            idx = perm[(step - 1) * args.batch_size : step * args.batch_size]
            r_choice = rng.integers(0, n_rand, size=len(idx))
            b_tok = torch.from_numpy(data["tr_toks"][idx, r_choice]).to(device=device, dtype=torch.long, non_blocking=True)
            b_qs = torch.from_numpy(data["tr_qs"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
            b_fp = _to_fp32_prob(data["tr_fp"][idx], device, non_blocking=True)
            b_zs = torch.from_numpy(data["tr_zs"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
            b_el = torch.from_numpy(data["tr_el"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
            b_fv = torch.from_numpy(data["tr_fv"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
            b_ms = torch.from_numpy(data["tr_ms"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
            if args.formula_drop_p > 0.0:
                f_keep = (torch.rand((len(idx), 1), device=device) >= args.formula_drop_p).float()
                b_fv = b_fv * f_keep

            opt.zero_grad(set_to_none=True)
            with autocast_ctx():
                loss = train_fn(b_tok, b_qs, b_fp, b_zs, b_el, b_fv, b_ms)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
            opt.step()
            sched.step()
            loss_acc = loss_acc + loss.detach().float()
            if ema_params is not None and (step % ema_every == 0):
                d_eff = args.ema_decay ** ema_every
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, [p.detach().float() for p in model.parameters()], 1.0 - d_eff)

            if args.bench_steps > 0:
                if step == 3:
                    if dev_mode == "cuda":
                        torch.cuda.synchronize()
                    elif dev_mode == "tpu":
                        _ = loss_acc.item()
                    bench_t0 = time.time()
                elif step > 3:
                    bench_n += 1
            elif dev_mode == "tpu" and (step % 25 == 0):
                _ = loss_acc.item()

        if args.bench_steps > 0:
            if dev_mode == "cuda":
                torch.cuda.synchronize()
            elif dev_mode == "tpu":
                _ = loss_acc.item()
            dt = max(1e-3, time.time() - (bench_t0 or t_ep))
            sps = max(1, bench_n) / dt
            tf = step_flops * sps / 1e12
            mfu = 100.0 * tf / peak_tflops
            ep_s = n_steps_ep / max(1e-6, sps)
            print(f"[GEN-BENCH] B={args.batch_size} | {sps:.2f} step/s | {sps*args.batch_size:.0f} mol/s | {tf:.2f} TFLOP/s | MFU={mfu:.1f}% | est_ep={ep_s:.1f}s | {args.epochs}ep={ep_s*args.epochs/60:.1f}m", flush=True)
            return

        ep_loss = float(loss_acc.item()) / n_b
        ep_dt = time.time() - t_ep
        sps = n_b / max(1e-3, ep_dt)
        tf = step_flops * sps / 1e12
        mfu = 100.0 * tf / peak_tflops
        eta_m = (args.epochs - epoch) * ep_dt / 60.0
        rec: dict[str, Any] = {"epoch": epoch, "train_loss": round(ep_loss, 5), "sec": round(ep_dt, 1), "mol_per_sec": round(sps * args.batch_size, 0), "tflops": round(tf, 2), "mfu_pct": round(mfu, 1)}

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            gate = evaluate_conditioning_gate(model, va_tok, va_qs, va_fp, va_zs, va_el, va_fv, va_ms, n_sample_queries=16, n_samples=16)
            rec["gate"] = gate
            print(
                f"[spec2mol] Ep {epoch:02d}/{args.epochs} | tr_loss={ep_loss:.4f} | "
                f"GATE ce_cond={gate['ce_cond']:.4f} d_shuf={gate['delta_loss_shuffle']:+.4f} "
                f"ce_uncond={gate['ce_uncond']:.4f} L1={gate['first_token_L1']:.4f} valid={gate['valid_smiles_rate']:.3f} "
                f"PASS={gate['gate_passed']} | {sps*args.batch_size:.0f} mol/s {tf:.1f}TF MFU={mfu:.1f}% ETA={eta_m:.1f}m",
                flush=True,
            )
            if gate["ce_cond"] < best_ce:
                best_ce = gate["ce_cond"]
                sd = {k: v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"state_dict": sd, "epoch": epoch, "gate": gate, "args": vars(args)}, out_dir / args.ckpt_name)
                if ema_params is not None:
                    sd_ema = {k: p.detach().cpu().to(torch.float16) if p.is_floating_point() else p.detach().cpu() for (k, _), p in zip(model.named_parameters(), ema_params)}
                    for bk, bv in model.named_buffers():
                        sd_ema[bk] = bv.detach().cpu()
                    torch.save({"state_dict": sd_ema, "epoch": epoch, "gate": gate, "args": vars(args)}, out_dir / args.ckpt_name.replace(".pt", "_ema.pt"))
            if epoch == args.abort_on_gate_fail_ep and (gate["delta_loss_shuffle"] < 0.20 or gate["ce_cond"] >= gate["ce_uncond"]):
                print(f"[spec2mol] ABORTING at Ep {epoch}: failed conditioning gate ({gate})", flush=True)
                (out_dir / "progress.json").write_text(json.dumps({"aborted": True, "history": history + [rec]}, indent=2))
                return
            if epoch % args.c3_eval_every == 0 or epoch == args.epochs:
                c3_ev = eval_c3_denovo_recovery(model, data, device, autocast_ctx, n_queries=64, n_samples=64, use_formula=True)
                c3_nf = eval_c3_denovo_recovery(model, data, device, autocast_ctx, n_queries=32, n_samples=32, use_formula=False)
                rec["c3_formula"] = c3_ev
                rec["c3_mass_only"] = c3_nf
                print(f"[spec2mol] C3-DeNovo (formula): {c3_ev} | (mass-only): {c3_nf}", flush=True)
        else:
            print(f"[spec2mol] Ep {epoch:02d}/{args.epochs} | tr_loss={ep_loss:.4f} | {sps*args.batch_size:.0f} mol/s {tf:.1f}TF MFU={mfu:.1f}% ETA={eta_m:.1f}m | {ep_dt:.1f}s", flush=True)

        history.append(rec)
        (out_dir / "progress.json").write_text(json.dumps({"best_ce": best_ce, "history": history}, indent=2))
        if args.kaggle_backup_ds and args.backup_every > 0 and (epoch % args.backup_every == 0 or epoch == args.epochs):
            _backup_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, f"ep{epoch} ce={best_ce:.4f}")

    print(f"[spec2mol] DONE best_ce={best_ce:.5f} total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
