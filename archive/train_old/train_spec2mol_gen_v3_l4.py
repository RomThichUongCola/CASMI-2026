"""Phase G-v3 Trainer: Spec2MolGen-v3 Hybrid Paired-MS2 + Calibrated-FP Unpaired NP-Scaffold De-novo Generator.

Runs strictly on Colab GPU L4 or Colab TPU V5E1:
  1. Paired Experimental MS2 (~308K unique 100% NIST-clean experimental molecules):
       - `train.parquet` (~272.5K mols) + `--extra-parquet fraghub_pure_exp_v3.parquet` (+~36K brand-new GNPS/MoNA/MassBank)
       - Strictly excludes 100% of `true_c3_val_mols.parquet` (4,435 zero-leak external mols) AND `np_class3_strict_mols.parquet`.
       - Encoded ONCE with frozen `speccrossranker_v1_full.pt` -> 36-token spectral conditioning (`q_slots, fp_r2, z_spec, elem, form, mass`).
       - Applies `--spec-drop-p` (default 0.25) spectral-slot dropout (`q_slots=0, z_spec=0`) during training to bridge seamlessly to FP-only scaffolds.
  2. Unpaired Natural Product Scaffold Bank (`--unpaired-parquet np_unpaired_scaffolds_v3.parquet`, 250K novel COCONUT/LOTUS/ChEBI):
       - Compact packed RDKit Morgan-r2 4096-bit (`512 B/mol`!) + exact 17-d elem vector + formula + mass + 4x randomized SMILES.
       - On-the-fly GPU calibrated FP noise matching `SpecCrossRanker-v1`'s exact empirical `tier_a_hard_unseen_scaffold`
         distribution (`P(bit=1) mean~0.29`, `P(bit=0) mean~0.004`), with randomized per-molecule recall strength!
  3. Live 100% Zero-Leak 3-Tier Evaluation on `true_c3_val_mols.parquet` (`tier_a_hard_unseen_scaffold`, `tier_a2`, `tier_b`)
     using fast KV-cached decoding (`Spec2MolGenV1` weight-compatible with `src/casmi/spec2mol_gen_infer.py`)!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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
    _ELEM_LIST,
    _ELEM_SCALES,
    expand_peaks_v3_torch,
    featurize_spectrum_v3,
)
from casmi.speccrossranker import N_FRAG_SLOTS, SLOT_DIM, SpecCrossRankerV1
from casmi.spec2mol_gen import (
    FORMULA_DIM,
    MAX_SMILES_LEN,
    PAD_ID,
    VOCAB_SIZE,
    Spec2MolGenV1,
    encode_formula_vec,
    evaluate_conditioning_gate,
    tokenize_smiles,
)
from casmi.spec2mol_gen_infer import Spec2MolGenInfer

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


def _canon_and_rand_worker(item: tuple[str, int]):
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


def _unpaired_featurize_worker(item: tuple[str, int]):
    """Compute canonical+rand SMILES tokens, packed Morgan-r2 4096-bit FP, 17-d elem vec, formula vec, mass."""
    smi, n_rand = item
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None or mol.GetNumHeavyAtoms() < 4:
        return None
    Chem.RemoveStereochemistry(mol)
    canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    if len(canon) > MAX_SMILES_LEN - 2:
        return None
    ik14 = Chem.MolToInchiKey(mol)[:14]
    formula = rdMolDescriptors.CalcMolFormula(mol)
    mass = float(Descriptors.ExactMolWt(mol))
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_R2_DIM)
    fp_bin = fpg.GetFingerprintAsNumPy(mol).astype(np.uint8)
    fp_pack = np.packbits(fp_bin)  # [512] uint8

    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        counts["H"] += atom.GetTotalNumHs()
    nC, nH, nN = counts["C"], counts["H"], counts["N"]
    dbe = nC - (nH + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0 + nN / 2.0 + 1.0
    elem17 = np.empty(17, dtype=np.float16)
    elem17[:10] = (np.array([counts[el] for el in _ELEM_LIST], dtype=np.float32) / _ELEM_SCALES).astype(np.float16)
    elem17[10] = np.float16(dbe / 20.0)
    elem17[11:] = np.array([
        1.0 if nN > 0 else 0.0,
        1.0 if counts["S"] > 0 else 0.0,
        1.0 if counts["P"] > 0 else 0.0,
        1.0 if counts["F"] > 0 else 0.0,
        1.0 if counts["Cl"] > 0 else 0.0,
        1.0 if counts["Br"] > 0 else 0.0,
    ], dtype=np.float16)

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
    return (ik14, toks, fp_pack, elem17, encode_formula_vec(formula, mass), np.float32(mass / 1000.0))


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
    fp_r2 = np.zeros((n, FP_R2_DIM), dtype=np.uint8)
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
        fp_prob = torch.sigmoid(out["fp_r2_logits"][:cur].float()).cpu().numpy()
        fp_r2[st:ed] = np.clip(np.rint(fp_prob * 255.0), 0, 255).astype(np.uint8)
        z_spec[st:ed] = out["z_spec"][:cur].float().cpu().numpy().astype(np.float16)
        el_cat = torch.cat([out["elem_pred"][:cur].float(), torch.sigmoid(out["elem_bin_logits"][:cur].float())], dim=-1)
        elem_p[st:ed] = el_cat.cpu().numpy().astype(np.float16)
    return q_slots, fp_r2, z_spec, elem_p


def _scan_parquet_into_mols(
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
            if len(lst) < 6:
                add = str(r.adduct)
                pol = str(r.ionization_mode)
                delta = ADDUCT_DELTAS.get(ADDUCT_ALIASES.get(add, add), 1.007276 if pol.lower().startswith("p") else -1.007276)
                nm = float(r.precursor_mz) - delta
                if nm > 50.0:
                    lst.append((r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), nm, add, _parse_ce(r.collision_energy_ev), pol))


def build_or_load_v3_cache(
    cache_dir: Path,
    train_parquet: Path,
    extra_parquet: Path | None,
    unpaired_parquet: Path | None,
    true_val_dir: Path,
    np_bench_dir: Path | None,
    xrank_ckpt: Path,
    device: torch.device,
    autocast_ctx,
    max_train_mols: int = 350000,
    max_unpaired_mols: int = 250000,
    n_rand_smiles: int = 4,
    val_per_tier: int = 40,
) -> dict[str, Any]:
    meta_p = cache_dir / "v3_cache_meta.json"
    if meta_p.is_file():
        print(f"[v3-cache] Loading cached tensors from {cache_dir}", flush=True)
        return _load_v3_cache(cache_dir)

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    nw = min(8, os.cpu_count() or 2)

    # 1. Zero-leak validation set (3 tiers from true_zero_leak_c3_val)
    val_mols_all = pd.read_parquet(true_val_dir / "true_c3_val_mols.parquet")
    val_specs_all = pd.read_parquet(true_val_dir / "true_c3_val_spectra.parquet")
    exclude_keys = set(val_mols_all["inchikey14"].dropna().astype(str))
    if np_bench_dir is not None and (np_bench_dir / "np_class3_strict_mols.parquet").is_file():
        exclude_keys |= set(pd.read_parquet(np_bench_dir / "np_class3_strict_mols.parquet", columns=["inchikey14"])["inchikey14"].dropna().astype(str))
    print(f"[v3-cache] Zero-leak exclude_keys={len(exclude_keys)}", flush=True)

    # 2. Scan train.parquet + extra_parquet (FragHub pure experimental)
    np_mols: dict[str, tuple[str, list]] = {}
    e180_mols: dict[str, tuple[str, list]] = {}
    _scan_parquet_into_mols(train_parquet, exclude_keys, np_mols, e180_mols, max_e180=max_train_mols, force_np=False)
    print(f"[v3-cache] After train.parquet: np={len(np_mols)} e180={len(e180_mols)} ({time.time()-t0:.1f}s)", flush=True)
    if extra_parquet is not None and extra_parquet.is_file():
        _scan_parquet_into_mols(extra_parquet, exclude_keys, np_mols, e180_mols, max_e180=0, force_np=True)
        print(f"[v3-cache] After {extra_parquet.name}: np={len(np_mols)} e180={len(e180_mols)} ({time.time()-t0:.1f}s)", flush=True)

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
    print(f"[v3-cache] Tokenizing {len(tr_keys)} paired MS2 mols (NP/exp={sum(tr_isnp_raw)}, e180={len(tr_keys)-sum(tr_isnp_raw)}, x{n_rand_smiles})...", flush=True)

    with ProcessPoolExecutor(max_workers=nw) as ex:
        parsed = list(ex.map(_canon_and_rand_worker, [(s, n_rand_smiles) for s in tr_smis_raw], chunksize=256))
    tr_toks, tr_fvec, tr_mass, tr_specs, tr_isnp, paired_iks = [], [], [], [], [], set()
    for idx, res in enumerate(parsed):
        if res is None or res[0] in exclude_keys:
            continue
        paired_iks.add(res[0])
        tr_toks.append(res[5])
        tr_fvec.append(res[4])
        tr_mass.append(res[3] / 1000.0)
        tr_specs.append(tr_specs_raw[idx])
        tr_isnp.append(tr_isnp_raw[idx])
    tr_toks_arr = np.stack(tr_toks, axis=0)
    tr_fvec_arr = np.stack(tr_fvec, axis=0).astype(np.float32)
    tr_mass_arr = np.asarray(tr_mass, dtype=np.float32)[:, None]
    tr_isnp_arr = np.asarray(tr_isnp, dtype=bool)

    # 3. Build 3-tier zero-leak validation tensors (val_per_tier per tier -> 120 mols!)
    val_sub = pd.concat([g.head(val_per_tier) for _, g in val_mols_all.groupby("tier", sort=True)], ignore_index=True)
    v_sgrp = {k: g for k, g in val_specs_all.groupby("inchikey14")}
    val_smis_raw, val_specs, val_meta_rows = [], [], []
    for r in val_sub.itertuples(index=False):
        ik = str(r.inchikey14)
        grp = v_sgrp.get(ik)
        if grp is None or len(grp) == 0:
            continue
        recs = [
            (sr.ms2_mzs, sr.ms2_normalized_intensities, float(sr.precursor_mz), float(r.exact_mass), str(sr.adduct), None, str(sr.ionization_mode))
            for sr in grp.head(6).itertuples(index=False)
        ]
        if recs:
            val_smis_raw.append(str(r.smiles))
            val_specs.append(recs)
            val_meta_rows.append({"ik14": ik, "smiles": str(r.smiles), "formula": str(r.formula), "exact_mass": float(r.exact_mass), "tier": str(r.tier), "source": str(r.source)})
    with ProcessPoolExecutor(max_workers=nw) as ex:
        vparsed = list(ex.map(_canon_and_rand_worker, [(s, 1) for s in val_smis_raw], chunksize=32))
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

    # 4. Extract spectral conditioning via frozen SpecCrossRanker-v1
    print(f"[v3-cache] Encoding paired={len(tr_specs)} & zero_leak_val={len(v_specs_ok)} with {xrank_ckpt.name}...", flush=True)
    xr = SpecCrossRankerV1().to(device).eval()
    xr.load_state_dict({k: v.float() for k, v in torch.load(xrank_ckpt, map_location=device, weights_only=True)["state_dict"].items()}, strict=True)
    tr_qs, tr_fp, tr_zs, tr_el = _extract_spec_cond(xr, tr_specs, device, autocast_ctx, batch_size=128)
    va_qs, va_fp, va_zs, va_el = _extract_spec_cond(xr, v_specs_ok, device, autocast_ctx, batch_size=128)
    del xr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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

    # 5. Unpaired NP scaffold bank (compact packed Morgan-r2 FP + 17-d elem + 4x rand SMILES)
    n_unp = 0
    if unpaired_parquet is not None and unpaired_parquet.is_file() and max_unpaired_mols > 0:
        udf = pd.read_parquet(unpaired_parquet).head(max_unpaired_mols)
        u_smis = udf["smiles"].astype(str).tolist()
        print(f"[v3-cache] Featurizing {len(u_smis)} unpaired NP scaffolds (packed Morgan-r2 + x{n_rand_smiles} rand SMILES)...", flush=True)
        with ProcessPoolExecutor(max_workers=nw) as ex:
            uparsed = list(ex.map(_unpaired_featurize_worker, [(s, n_rand_smiles) for s in u_smis], chunksize=512))
        u_toks, u_fp, u_el, u_fv, u_ms = [], [], [], [], []
        for res in uparsed:
            if res is None or res[0] in exclude_keys or res[0] in paired_iks:
                continue
            u_toks.append(res[1])
            u_fp.append(res[2])
            u_el.append(res[3])
            u_fv.append(res[4])
            u_ms.append(res[5])
        n_unp = len(u_toks)
        np.save(cache_dir / "unp_toks.npy", np.stack(u_toks, axis=0))
        np.save(cache_dir / "unp_fp_pack.npy", np.stack(u_fp, axis=0))
        np.save(cache_dir / "unp_elem.npy", np.stack(u_el, axis=0))
        np.save(cache_dir / "unp_fvec.npy", np.stack(u_fv, axis=0).astype(np.float32))
        np.save(cache_dir / "unp_mass.npy", np.asarray(u_ms, dtype=np.float32)[:, None])
        print(f"[v3-cache] Unpaired NP bank ready: n_unp={n_unp} ({time.time()-t0:.1f}s)", flush=True)

    meta = {
        "n_paired": len(tr_toks_arr),
        "n_paired_np": int(tr_isnp_arr.sum()),
        "n_unpaired_np": n_unp,
        "n_rand": n_rand_smiles,
        "n_val_zero_leak": len(val_toks_arr),
        "xrank_ckpt": xrank_ckpt.name,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_p.write_text(json.dumps(meta, indent=2))
    print(f"[v3-cache] DONE: {meta}", flush=True)
    return _load_v3_cache(cache_dir)


def _load_v3_cache(cache_dir: Path) -> dict[str, Any]:
    out = {
        "tr_toks": np.load(cache_dir / "tr_toks.npy"),
        "tr_qs": np.load(cache_dir / "tr_qslots.npy"),
        "tr_fp": np.load(cache_dir / "tr_fp.npy"),
        "tr_zs": np.load(cache_dir / "tr_zspec.npy"),
        "tr_el": np.load(cache_dir / "tr_elem.npy"),
        "tr_fv": np.load(cache_dir / "tr_fvec.npy"),
        "tr_ms": np.load(cache_dir / "tr_mass.npy"),
        "tr_isnp": np.load(cache_dir / "tr_isnp.npy"),
        "va_toks": np.load(cache_dir / "va_toks.npy"),
        "va_qs": np.load(cache_dir / "va_qslots.npy"),
        "va_fp": np.load(cache_dir / "va_fp.npy"),
        "va_zs": np.load(cache_dir / "va_zspec.npy"),
        "va_el": np.load(cache_dir / "va_elem.npy"),
        "va_fv": np.load(cache_dir / "va_fvec.npy"),
        "va_ms": np.load(cache_dir / "va_mass.npy"),
        "va_meta": json.loads((cache_dir / "va_meta.json").read_text()),
    }
    if (cache_dir / "unp_toks.npy").is_file():
        out["unp_toks"] = np.load(cache_dir / "unp_toks.npy")
        out["unp_fp_pack"] = np.load(cache_dir / "unp_fp_pack.npy")
        out["unp_el"] = np.load(cache_dir / "unp_elem.npy")
        out["unp_fv"] = np.load(cache_dir / "unp_fvec.npy")
        out["unp_ms"] = np.load(cache_dir / "unp_mass.npy")
    return out


_BIT_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}


def _unpack_and_corrupt_fp_gpu(fp_pack_u8: torch.Tensor) -> torch.Tensor:
    """Unpack [B, 512] uint8 -> [B, 4096] float32 with calibrated SpecCrossRanker-v1 tier_a_hard noise!

    Empirical SpecCrossRanker-v1 distribution on zero-leak tier_a_hard_unseen_scaffold:
      - bit == 1: mean ~0.29, q75 ~0.86 (bimodal: ~35% confident [0.55..0.99], ~20% mid [0.05..0.55], ~45% missed [0..0.03])
      - bit == 0: mean ~0.004, q99 ~0.030 (~99.0% [0..0.004], ~0.8% [0.005..0.06], ~0.2% [0.06..0.65])
    Randomized per-molecule recall_scale U(0.65, 1.45) covers both hard & clean spectra!
    """
    dev = fp_pack_u8.device
    shifts = _BIT_SHIFTS_CACHE.get(dev)
    if shifts is None:
        shifts = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], device=dev, dtype=torch.int32)
        _BIT_SHIFTS_CACHE[dev] = shifts
    bits = ((fp_pack_u8.to(torch.int32).unsqueeze(-1) >> shifts) & 1).reshape(fp_pack_u8.shape[0], FP_R2_DIM).bool()
    b = bits.shape[0]

    # Per-molecule recall modulation calibrated to real SpecCrossRanker-v1 on tier_a_hard (cos~0.40-0.55)
    p_hi = torch.empty((b, 1), device=dev).uniform_(0.18, 0.40)
    p_mid = torch.empty((b, 1), device=dev).uniform_(0.05, 0.14)
    u = torch.rand((b, FP_R2_DIM), device=dev)
    v = torch.rand((b, FP_R2_DIM), device=dev)

    # Bimodal distribution for true bit == 1 (matches real mean~0.29, q50~0.002, q75~0.85)
    p1 = torch.where(
        u < p_hi,
        0.65 + 0.34 * v,
        torch.where(u < (p_hi + p_mid), 0.03 + 0.55 * v, 0.002 * v),
    )
    # Distribution for true bit == 0 (matches real mean~0.0041, q99~0.032, realistic sparse FPs)
    u0 = torch.rand((b, FP_R2_DIM), device=dev)
    v0 = torch.rand((b, FP_R2_DIM), device=dev)
    p0 = torch.where(
        u0 < 0.0045,
        0.10 + 0.78 * v0,
        torch.where(u0 < 0.025, 0.008 + 0.060 * v0, 0.002 * v0),
    )
    return torch.where(bits, p1, p0)


def _to_fp32_prob(arr: np.ndarray, device: torch.device, non_blocking: bool = False) -> torch.Tensor:
    t = torch.from_numpy(arr).to(device=device, dtype=torch.float32, non_blocking=non_blocking)
    if arr.dtype == np.uint8:
        t = t * (1.0 / 255.0)
    return t


@torch.no_grad()
def eval_zero_leak_3tier_kv(
    model: Spec2MolGenV1,
    data: dict[str, Any],
    device: torch.device,
    n_per_tier: int = 20,
    n_samples: int = 64,
    use_formula: bool = True,
    temperature: float = 0.70,
) -> dict[str, Any]:
    """Fast KV-cached 100% zero-leak 3-tier de-novo evaluation."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    # Build lightweight KV-cached wrapper sharing exact live weights (run on CPU when training on TPU to avoid dynamic-slice XLA recompiles!)
    eval_dev = device if device.type == "cuda" else torch.device("cpu")
    sd = {k: v.detach().to(eval_dev, dtype=torch.float32) for k, v in model.state_dict().items()}
    if "lm_head.weight" not in sd and "tok_emb.weight" in sd:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    inf = Spec2MolGenInfer(d_model=model.d_model, nhead=8, n_layers=len(model.blocks), dim_ff=4 * model.d_model).to(eval_dev).eval()
    inf.load_state_dict(sd, strict=True)

    meta = data["va_meta"]
    tiers = sorted({m["tier"] for m in meta})
    sel_idx = []
    for t in tiers:
        t_idx = [i for i, m in enumerate(meta) if m["tier"] == t][:n_per_tier]
        sel_idx.extend(t_idx)

    by_tier = {t: {"n": 0, "valid": 0, "m10": 0, "tot": 0, "hits": 0, "mrr": 0.0} for t in tiers}
    q_bs = 6 if eval_dev.type == "cuda" else 10
    for st in range(0, len(sel_idx), q_bs):
        batch_idx = sel_idx[st : st + q_bs]
        qs = torch.from_numpy(data["va_qs"][batch_idx]).to(device=eval_dev, dtype=torch.float32)
        fp = _to_fp32_prob(data["va_fp"][batch_idx], eval_dev)
        zs = torch.from_numpy(data["va_zs"][batch_idx]).to(device=eval_dev, dtype=torch.float32)
        el = torch.from_numpy(data["va_el"][batch_idx]).to(device=eval_dev, dtype=torch.float32)
        fv = torch.from_numpy(data["va_fv"][batch_idx]).to(device=eval_dev, dtype=torch.float32) if use_formula else torch.zeros((len(batch_idx), FORMULA_DIM), device=eval_dev)
        ms = torch.from_numpy(data["va_ms"][batch_idx]).to(device=eval_dev, dtype=torch.float32)
        batch_smis = inf.sample_smiles_batch_kv(qs, fp, zs, el, fv, ms, n_samples=n_samples, max_new_tokens=120, temperature=temperature, top_p=0.90)

        for i, smis in zip(batch_idx, batch_smis):
            m = meta[i]
            t = m["tier"]
            true_ik = m["canon_ik14"]
            true_m = float(m["exact_mass"])
            tol = true_m * 10e-6
            counts: dict[str, int] = {}
            d = by_tier[t]
            d["n"] += 1
            for s in smis:
                d["tot"] += 1
                mol = Chem.MolFromSmiles(s) if s else None
                if mol is None:
                    continue
                d["valid"] += 1
                Chem.RemoveStereochemistry(mol)
                em = float(Descriptors.ExactMolWt(mol))
                if abs(em - true_m) <= tol:
                    d["m10"] += 1
                    ik = Chem.MolToInchiKey(mol)[:14]
                    counts[ik] = counts.get(ik, 0) + 1
            ranked = [ik for ik, _ in sorted(counts.items(), key=lambda kv: -kv[1])][:25]
            if true_ik in ranked:
                d["hits"] += 1
                d["mrr"] += 1.0 / (ranked.index(true_ik) + 1)

    del inf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res: dict[str, Any] = {}
    tot_n = tot_hits = 0
    tot_mrr = 0.0
    for t, d in by_tier.items():
        n = max(1, d["n"])
        res[t] = {
            "n": d["n"],
            "valid": round(d["valid"] / max(1, d["tot"]), 3),
            "m10": round(d["m10"] / max(1, d["tot"]), 3),
            "rec": round(d["hits"] / n, 4),
            "hits": d["hits"],
            "mrr25": round(d["mrr"] / n, 5),
        }
        tot_n += d["n"]
        tot_hits += d["hits"]
        tot_mrr += d["mrr"]
    res["overall"] = {"n": tot_n, "hits": tot_hits, "rec": round(tot_hits / max(1, tot_n), 4), "mrr25": round(tot_mrr / max(1, tot_n), 5)}
    return res


def compute_gen_step_flops(batch_size: int, seq_len: int = MAX_SMILES_LEN - 1, mem_len: int = 36, d_model: int = 512, n_layers: int = 8) -> float:
    fwd_per_layer = batch_size * (
        seq_len * (16 * d_model * d_model * 2.0)
        + 2 * seq_len * seq_len * d_model * 2.0
        + 2 * seq_len * mem_len * d_model * 2.0
    )
    fwd_lm = batch_size * seq_len * d_model * VOCAB_SIZE * 2.0
    return 3.0 * (n_layers * fwd_per_layer + fwd_lm)


def _save_ckpts(model: Spec2MolGenV1, ema_params: list[torch.Tensor] | None, out_dir: Path, ckpt_name: str, epoch: int, gate: dict, args_dict: dict) -> None:
    sd = {k: v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "epoch": epoch, "gate": gate, "args": args_dict}, out_dir / ckpt_name)
    if ema_params is not None:
        sd_ema = {k: p.detach().cpu().to(torch.float16) if p.is_floating_point() else p.detach().cpu() for (k, _), p in zip(model.named_parameters(), ema_params)}
        if "lm_head.weight" not in sd_ema and "tok_emb.weight" in sd_ema:
            sd_ema["lm_head.weight"] = sd_ema["tok_emb.weight"]
        for bk, bv in model.named_buffers():
            sd_ema[bk] = bv.detach().cpu()
        torch.save({"state_dict": sd_ema, "epoch": epoch, "gate": gate, "args": args_dict}, out_dir / ckpt_name.replace(".pt", "_ema.pt"))


def _backup_to_kaggle(out_dir: Path, ckpt_name: str, ds_slug: str, msg: str) -> None:
    if not ds_slug or not (out_dir / ckpt_name).exists():
        return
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
    ap.add_argument("--extra-parquet", default="")
    ap.add_argument("--unpaired-parquet", default="")
    ap.add_argument("--true-val-dir", required=True)
    ap.add_argument("--np-bench-dir", default="")
    ap.add_argument("--xrank-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt-name", default="spec2mol_gen_v3.pt")
    ap.add_argument("--max-train-mols", type=int, default=350000)
    ap.add_argument("--max-unpaired-mols", type=int, default=250000)
    ap.add_argument("--unpaired-per-epoch", type=int, default=125000)
    ap.add_argument("--n-rand-smiles", type=int, default=4)
    ap.add_argument("--np-weight", type=int, default=2)
    ap.add_argument("--spec-drop-p", type=float, default=0.25, help="Drop q_slots & z_spec on paired MS2 to bridge to FP-only NP scaffolds")
    ap.add_argument("--formula-drop-p", type=float, default=0.30)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--c3-eval-every", type=int, default=4)
    ap.add_argument("--backup-every", type=int, default=4)
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--kaggle-backup-ds", default="")
    ap.add_argument("--seed", type=int, default=20261128)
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

    data = build_or_load_v3_cache(
        Path(args.cache_dir),
        Path(args.train_parquet),
        Path(args.extra_parquet) if args.extra_parquet else None,
        Path(args.unpaired_parquet) if args.unpaired_parquet else None,
        Path(args.true_val_dir),
        Path(args.np_bench_dir) if args.np_bench_dir else None,
        Path(args.xrank_ckpt),
        device,
        autocast_ctx,
        max_train_mols=args.max_train_mols,
        max_unpaired_mols=args.max_unpaired_mols,
        n_rand_smiles=args.n_rand_smiles,
    )

    model = Spec2MolGenV1(d_model=args.d_model, nhead=8, n_layers=args.n_layers, dim_ff=4 * args.d_model).to(device)
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=True)
        sd = {k: v.float() for k, v in ck["state_dict"].items()}
        if "lm_head.weight" not in sd and "tok_emb.weight" in sd:
            sd["lm_head.weight"] = sd["tok_emb.weight"]
        model.load_state_dict(sd, strict=True)
        print(f"[spec2mol-v3] Warm-started weights from {args.resume_ckpt}", flush=True)
    ema_params = [p.detach().clone().float() for p in model.parameters()] if args.ema_decay > 0.0 else None
    ema_every = 4

    n_params = sum(p.numel() for p in model.parameters())
    step_flops = compute_gen_step_flops(args.batch_size, d_model=args.d_model, n_layers=args.n_layers)

    # Paired pool (NP/experimental upweighted np_weight times)
    n_tr = len(data["tr_toks"])
    base_idx = np.arange(n_tr, dtype=np.int64)
    if args.np_weight > 1:
        np_idx = np.flatnonzero(data["tr_isnp"])
        paired_pool = np.concatenate([base_idx] + [np_idx] * (args.np_weight - 1))
    else:
        paired_pool = base_idx
    n_unp_total = len(data["unp_toks"]) if "unp_toks" in data else 0
    n_unp_ep = min(n_unp_total, args.unpaired_per_epoch) if n_unp_total > 0 else 0
    n_steps_paired = len(paired_pool) // args.batch_size
    n_steps_unp = n_unp_ep // args.batch_size
    n_steps_ep = n_steps_paired + n_steps_unp
    print(
        f"[spec2mol-v3] mode={dev_mode} params={n_params/1e6:.2f}M B={args.batch_size} "
        f"paired_mols={n_tr} (pool={len(paired_pool)}, steps={n_steps_paired}) "
        f"unpaired_NP={n_unp_total} (ep={n_unp_ep}, steps={n_steps_unp}) "
        f"total_steps/ep={n_steps_ep} peak_tflops={peak_tflops:.1f} step_GFLOP={step_flops/1e9:.1f}",
        flush=True,
    )

    train_fn = torch.compile(model.compute_loss) if dev_mode in ("cuda", "tpu") else model.compute_loss
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, fused=(dev_mode == "cuda"), foreach=(True if dev_mode == "tpu" else None))
    total_steps = args.epochs * n_steps_ep
    warmup = max(1, min(n_steps_ep, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: float(s + 1) / float(warmup) if s < warmup else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    )

    va_tok = torch.from_numpy(data["va_toks"]).to(device=device, dtype=torch.long)
    va_qs = torch.from_numpy(data["va_qs"]).to(device=device, dtype=torch.float32)
    va_fp = _to_fp32_prob(data["va_fp"], device)
    va_zs = torch.from_numpy(data["va_zs"]).to(device=device, dtype=torch.float32)
    va_el = torch.from_numpy(data["va_el"]).to(device=device, dtype=torch.float32)
    va_fv = torch.from_numpy(data["va_fv"]).to(device=device, dtype=torch.float32)
    va_ms = torch.from_numpy(data["va_ms"]).to(device=device, dtype=torch.float32)

    zero_qs = torch.zeros((args.batch_size, N_FRAG_SLOTS, SLOT_DIM), device=device, dtype=torch.float32)
    zero_zs = torch.zeros((args.batch_size, 512), device=device, dtype=torch.float32)

    rng = np.random.default_rng(args.seed)
    n_rand = data["tr_toks"].shape[1]
    best_ce = 1e9
    history = []

    # Baseline zero-leak eval at Epoch 0 if warm-starting!
    if args.bench_steps == 0 and args.resume_ckpt:
        g0 = evaluate_conditioning_gate(model, va_tok, va_qs, va_fp, va_zs, va_el, va_fv, va_ms, n_sample_queries=16, n_samples=16)
        best_ce = g0["ce_cond"]
        print(f"[spec2mol-v3] Ep 00 (warm-start baseline) | zero-leak ce_cond={g0['ce_cond']:.4f} d_shuf={g0['delta_loss_shuffle']:+.4f} valid={g0['valid_smiles_rate']:.3f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        p_perm = paired_pool[rng.permutation(len(paired_pool))]
        u_perm = rng.choice(n_unp_total, size=n_unp_ep, replace=False) if n_steps_unp > 0 else np.empty(0, dtype=np.int64)
        # Interleave paired & unpaired steps uniformly across the epoch
        schedule_types = np.concatenate([np.zeros(n_steps_paired, dtype=np.int8), np.ones(n_steps_unp, dtype=np.int8)])
        rng.shuffle(schedule_types)
        if args.bench_steps > 0:
            schedule_types = schedule_types[: args.bench_steps + 3]

        t_ep = time.time()
        bench_t0 = None
        bench_n = 0
        loss_acc = torch.zeros((), device=device)
        p_cur = u_cur = 0

        for step, is_unp in enumerate(schedule_types, start=1):
            if is_unp == 0:
                idx = p_perm[p_cur * args.batch_size : (p_cur + 1) * args.batch_size]
                p_cur += 1
                rc = rng.integers(0, n_rand, size=len(idx))
                b_tok = torch.from_numpy(data["tr_toks"][idx, rc]).to(device=device, dtype=torch.long, non_blocking=True)
                b_qs = torch.from_numpy(data["tr_qs"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                b_fp = _to_fp32_prob(data["tr_fp"][idx], device, non_blocking=True)
                b_zs = torch.from_numpy(data["tr_zs"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                b_el = torch.from_numpy(data["tr_el"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                b_fv = torch.from_numpy(data["tr_fv"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                b_ms = torch.from_numpy(data["tr_ms"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                if args.spec_drop_p > 0.0:
                    s_keep = (torch.rand((len(idx), 1), device=device) >= args.spec_drop_p).float()
                    b_qs = b_qs * s_keep.unsqueeze(-1)
                    b_zs = b_zs * s_keep
            else:
                idx = u_perm[u_cur * args.batch_size : (u_cur + 1) * args.batch_size]
                u_cur += 1
                rc = rng.integers(0, n_rand, size=len(idx))
                b_tok = torch.from_numpy(data["unp_toks"][idx, rc]).to(device=device, dtype=torch.long, non_blocking=True)
                b_fp_pack = torch.from_numpy(data["unp_fp_pack"][idx]).to(device=device, dtype=torch.uint8, non_blocking=True)
                b_fp = _unpack_and_corrupt_fp_gpu(b_fp_pack)
                b_qs = zero_qs
                b_zs = zero_zs
                b_el = torch.from_numpy(data["unp_el"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                b_el = b_el + torch.randn_like(b_el) * 0.04
                b_el[:, 11:] = torch.clamp(b_el[:, 11:], 0.0, 1.0)
                b_fv = torch.from_numpy(data["unp_fv"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
                b_ms = torch.from_numpy(data["unp_ms"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)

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
            print(f"[GEN-V3-BENCH] B={args.batch_size} | {sps:.2f} step/s | {sps*args.batch_size:.0f} mol/s | {tf:.2f} TFLOP/s | MFU={mfu:.1f}% | est_ep={ep_s:.1f}s | {args.epochs}ep={ep_s*args.epochs/60:.1f}m", flush=True)
            return

        ep_loss = float(loss_acc.item()) / max(1, len(schedule_types))
        ep_dt = time.time() - t_ep
        sps = len(schedule_types) / max(1e-3, ep_dt)
        tf = step_flops * sps / 1e12
        mfu = 100.0 * tf / peak_tflops
        eta_m = (args.epochs - epoch) * ep_dt / 60.0
        rec: dict[str, Any] = {"epoch": epoch, "train_loss": round(ep_loss, 5), "sec": round(ep_dt, 1), "mol_per_sec": round(sps * args.batch_size, 0), "tflops": round(tf, 2), "mfu_pct": round(mfu, 1)}

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            gate = evaluate_conditioning_gate(model, va_tok, va_qs, va_fp, va_zs, va_el, va_fv, va_ms, n_sample_queries=16, n_samples=16)
            rec["gate"] = gate
            print(
                f"[spec2mol-v3] Ep {epoch:02d}/{args.epochs} | tr_loss={ep_loss:.4f} | "
                f"ZERO-LEAK ce_cond={gate['ce_cond']:.4f} d_shuf={gate['delta_loss_shuffle']:+.4f} "
                f"valid={gate['valid_smiles_rate']:.3f} PASS={gate['gate_passed']} | "
                f"{sps*args.batch_size:.0f} mol/s {tf:.1f}TF MFU={mfu:.1f}% ETA={eta_m:.1f}m",
                flush=True,
            )
            if gate["ce_cond"] < best_ce or epoch == args.epochs:
                if gate["ce_cond"] < best_ce:
                    best_ce = gate["ce_cond"]
                _save_ckpts(model, ema_params, out_dir, args.ckpt_name, epoch, gate, vars(args))
            if epoch % args.c3_eval_every == 0 or epoch == args.epochs:
                # Evaluate LIVE EMA weights on 100% zero-leak 3-tier val (20/tier = 60 mols, N=64, fast KV cache!)
                orig_sd = None
                if ema_params is not None:
                    orig_sd = [p.detach().clone() for p in model.parameters()]
                    with torch.no_grad():
                        for p, ep in zip(model.parameters(), ema_params):
                            p.copy_(ep.to(p.dtype))
                zl_f = eval_zero_leak_3tier_kv(model, data, device, n_per_tier=20, n_samples=64, use_formula=True)
                zl_m = eval_zero_leak_3tier_kv(model, data, device, n_per_tier=20, n_samples=64, use_formula=False)
                if orig_sd is not None:
                    with torch.no_grad():
                        for p, op in zip(model.parameters(), orig_sd):
                            p.copy_(op)
                rec["zero_leak_formula"] = zl_f
                rec["zero_leak_mass_only"] = zl_m
                print(f"[spec2mol-v3] ZERO-LEAK 3-TIER (EMA, N=64) formula={zl_f}", flush=True)
                print(f"[spec2mol-v3] ZERO-LEAK 3-TIER (EMA, N=64) mass_only={zl_m}", flush=True)
        else:
            print(f"[spec2mol-v3] Ep {epoch:02d}/{args.epochs} | tr_loss={ep_loss:.4f} | {sps*args.batch_size:.0f} mol/s {tf:.1f}TF MFU={mfu:.1f}% ETA={eta_m:.1f}m | {ep_dt:.1f}s", flush=True)

        history.append(rec)
        (out_dir / "progress.json").write_text(json.dumps({"best_ce": best_ce, "history": history}, indent=2))
        if args.kaggle_backup_ds and args.backup_every > 0 and (epoch % args.backup_every == 0 or epoch == args.epochs):
            _backup_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, f"v3 ep{epoch} ce={best_ce:.4f}")

    print(f"[spec2mol-v3] DONE best_ce={best_ce:.5f} total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
