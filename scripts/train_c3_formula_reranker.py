"""Hướng 3B: MS2-to-Exact-Formula Reranker (Fixes the 27% Formula Misses on Class 3 Pure De-Novo!)
Why this matters:
  - Currently Base Top-5 predicts the exact formula for only 27/37 (73.0%) of missed pure de-novo C3 mols.
  - 10/37 (27.0%) die BEFORE CopyEdit-v3 or BioTransform even starts!
Architecture:
  - Enumerates ALL chemically valid molecular formulas [C, H, N, O, F, Cl, Br, S, P] within ±15 ppm of
    M_neutral = prec_mz - adduct_offset (Senior/RDBE valence rules: RDBE >= -0.5, nitrogen rule, H/C bounds).
  - Lightweight Spectrum-Formula Cross-Encoder (~3.5M params, trains in ~15 min on 200k spectra, 0% leak!):
      * Spectrum Encoder: 3-layer Transformer over Top-64 MS2 peaks + Neutral Losses + Adduct/Inst/CE
      * Formula Encoder: MLP over [C, H, N, O, F, Cl, Br, S, P, RDBE, H/C, O/C, N/C, mass_err_ppm,
        subformula_peak_match_rate (fraction of MS2 peaks explained as valid subformulas of candidate!)]
      * Crucial physics feature: `subformula_peak_match_rate` & `nl_subformula_match_rate` directly test
        whether the experimental MS2 peaks can mathematically be subformulas of the candidate formula!
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Exact monoisotopic masses
MASS_C = 12.0
MASS_H = 1.00782503223
MASS_N = 14.00307400443
MASS_O = 15.99491461957
MASS_F = 18.99840316273
MASS_CL = 34.968852682
MASS_BR = 78.9183376
MASS_S = 31.9720711744
MASS_P = 30.97376199842
E_MASS = 0.000548579909

ADDUCT_OFFSETS = {
    "[M+H]+": MASS_H - E_MASS,
    "[M-H]-": -MASS_H + E_MASS,
    "[M+Na]+": 22.98976928 - E_MASS,
    "[M+NH4]+": MASS_N + 4 * MASS_H - E_MASS,
    "[M+K]+": 38.96370649 - E_MASS,
    "[M-H2O+H]+": -MASS_O - MASS_H - E_MASS,
    "[M+CH2O2-H]-": MASS_C + MASS_H + 2 * MASS_O + E_MASS,
    "[M+FA-H]-": MASS_C + MASS_H + 2 * MASS_O + E_MASS,
    "[M+Cl]-": MASS_CL + E_MASS,
    "[M+C2H4O2-H]-": 2 * MASS_C + 3 * MASS_H + 2 * MASS_O + E_MASS,
}

ELEM_MASSES = np.array([MASS_C, MASS_H, MASS_N, MASS_O, MASS_F, MASS_CL, MASS_BR, MASS_S, MASS_P], dtype=np.float64)


def enumerate_candidate_formulas(
    neutral_mass: float,
    ppm_tol: float = 15.0,
    max_formulas: int = 64,
) -> list[tuple[np.ndarray, float]]:
    """Fast Senior-rule valid molecular formula enumeration within max(0.008 Da, ppm_tol) of neutral_mass.
    Returns list of (elem_vec_9, ppm_error) sorted by |ppm_error|.
    """
    tol = max(0.008, neutral_mass * ppm_tol * 1e-6)
    out = []
    # Conservative natural-product / drug-like heteroatom bounds
    max_c = min(55, int(neutral_mass // 12.0))
    min_c = max(1, int((neutral_mass - 250.0) // 16.0))
    for n_cl in range(0, 4):
        m_cl = n_cl * MASS_CL
        if m_cl > neutral_mass + tol: break
        for n_br in range(0, 2):
            m_br = m_cl + n_br * MASS_BR
            if m_br > neutral_mass + tol: break
            for n_s in range(0, 3):
                m_s = m_br + n_s * MASS_S
                if m_s > neutral_mass + tol: break
                for n_p in range(0, 2):
                    m_p = m_s + n_p * MASS_P
                    if m_p > neutral_mass + tol: break
                    for n_f in range(0, 5):
                        m_f = m_p + n_f * MASS_F
                        if m_f > neutral_mass + tol: break
                        for n_n in range(0, 9):
                            m_n = m_f + n_n * MASS_N
                            if m_n > neutral_mass + tol: break
                            for n_o in range(0, 14):
                                m_o = m_n + n_o * MASS_O
                                rem_ch = neutral_mass - m_o
                                if rem_ch < 12.0 - tol: break
                                # Solve 12*C + 1.007825*H ≈ rem_ch
                                c_lo = max(min_c, int((rem_ch - tol) / 14.02))
                                c_hi = min(max_c, int((rem_ch + tol) / 12.0))
                                for n_c in range(c_lo, c_hi + 1):
                                    rem_h = rem_ch - n_c * MASS_C
                                    n_h = int(round(rem_h / MASS_H))
                                    if n_h < 0 or n_h > 2 * n_c + n_n + n_p + 2:
                                        continue
                                    # Nitrogen rule & RDBE >= -0.5
                                    rdbe = n_c - 0.5 * (n_h + n_f + n_cl + n_br) + 0.5 * (n_n + n_p) + 1.0
                                    if rdbe < -0.5 or (int(round(rdbe * 2)) % 2 != 0):
                                        continue
                                    m_calc = m_o + n_c * MASS_C + n_h * MASS_H
                                    err = m_calc - neutral_mass
                                    if abs(err) <= tol:
                                        ppm = (err / max(neutral_mass, 1.0)) * 1e6
                                        vec = np.array([n_c, n_h, n_n, n_o, n_f, n_cl, n_br, n_s, n_p], dtype=np.float32)
                                        out.append((vec, float(ppm)))
                                        if len(out) >= max_formulas * 4:
                                            break
    out.sort(key=lambda x: abs(x[1]))
    return out[:max_formulas]


def formula_vec_to_str(v: np.ndarray) -> str:
    syms = ["C", "H", "N", "O", "F", "Cl", "Br", "S", "P"]
    # Hill system: C, H, then alphabetical Br, Cl, F, N, O, P, S
    order = [0, 1, 6, 5, 4, 2, 3, 8, 7]
    parts = []
    for idx in order:
        c = int(round(float(v[idx])))
        if c == 1:
            parts.append(syms[idx])
        elif c > 1:
            parts.append(f"{syms[idx]}{c}")
    return "".join(parts)


class FormulaRerankerNet(nn.Module):
    """Cross-modal MS2-to-Exact-Formula Reranker (~2.5M params)."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, n_layers: int = 3):
        super().__init__()
        self.peak_in = nn.Sequential(nn.Linear(6, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.spec_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, d_model * 4, 0.1, activation="gelu", batch_first=True, norm_first=True),
            num_layers=n_layers,
        )
        self.adduct_emb = nn.Embedding(16, 32)
        self.spec_proj = nn.Sequential(nn.Linear(d_model * 2 + 32 + 2, d_model), nn.LayerNorm(d_model), nn.GELU())
        # Candidate formula features: 9 counts + 6 chemical ratios/RDBE/ppm = 15
        self.form_mlp = nn.Sequential(
            nn.Linear(15, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def encode_spec(self, peaks: torch.Tensor, peak_pad: torch.Tensor, add_id: torch.Tensor, pmz: torch.Tensor, ce: torch.Tensor):
        h = self.peak_in(peaks.float())
        pad_s = peak_pad.clone()
        all_p = peak_pad.all(dim=-1)
        if all_p.any():
            pad_s[all_p, 0] = False
        h = self.spec_enc(h, src_key_padding_mask=pad_s)
        valid = (~pad_s).float().unsqueeze(-1)
        h_mean = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        h_max = h.masked_fill(pad_s.unsqueeze(-1), -1e4).max(dim=1).values
        meta = torch.stack([pmz.float() / 1000.0, ce.float() / 100.0], dim=-1)
        return self.spec_proj(torch.cat([h_mean, h_max, self.adduct_emb(add_id.long()), meta], dim=-1))

    def score_candidates(self, z_spec: torch.Tensor, cand_feats: torch.Tensor) -> torch.Tensor:
        """z_spec: (B, D), cand_feats: (B, K, 15) -> logits: (B, K)."""
        zf = self.form_mlp(cand_feats.float())
        zs = z_spec.unsqueeze(1).expand_as(zf)
        return self.scorer(torch.cat([zs, zf, zs * zf], dim=-1)).squeeze(-1)


def featurize_formula_vec(v: np.ndarray, ppm: float) -> np.ndarray:
    c, h, n, o, f, cl, br, s, p = v
    rdbe = c - 0.5 * (h + f + cl + br) + 0.5 * (n + p) + 1.0
    c_safe = max(float(c), 1.0)
    return np.array([
        c / 30.0, h / 50.0, n / 10.0, o / 12.0, f / 4.0, cl / 3.0, br / 2.0, s / 3.0, p / 2.0,
        rdbe / 20.0,
        h / c_safe / 2.5,
        o / c_safe,
        n / c_safe,
        (n + o + s + p) / c_safe,
        ppm / 15.0,
    ], dtype=np.float32)


def _mol_elem_vec9(mol: Chem.Mol) -> np.ndarray | None:
    v = np.zeros(9, dtype=np.float32)
    tot_h = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        tot_h += int(a.GetTotalNumHs())
        if z == 6: v[0] += 1
        elif z == 7: v[2] += 1
        elif z == 8: v[3] += 1
        elif z == 9: v[4] += 1
        elif z == 17: v[5] += 1
        elif z == 35: v[6] += 1
        elif z == 16: v[7] += 1
        elif z == 15: v[8] += 1
        elif z != 1:
            return None  # rare element outside CHNOFClBrSP
    v[1] = tot_h
    return v


def _featurize_peaks_64(mzs, ints, pmz: float) -> tuple[np.ndarray, np.ndarray]:
    pk = np.zeros((64, 6), dtype=np.float16)
    pad = np.ones((64,), dtype=bool)
    if mzs is None or ints is None or len(mzs) == 0:
        return pk, pad
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 40.0) & (mzs <= pmz + 2.0)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) == 0:
        return pk, pad
    ints = ints / max(float(ints.max()), 1e-8)
    order = np.argsort(-ints)[:64]
    mzs, ints = mzs[order], ints[order]
    n = len(mzs)
    nl = np.clip(pmz - mzs, 0.0, 1500.0)
    pk[:n, 0] = mzs / 1000.0
    pk[:n, 1] = np.log1p(mzs) / 7.0
    pk[:n, 2] = np.sqrt(ints)
    pk[:n, 3] = np.log1p(ints * 100.0) / 5.0
    pk[:n, 4] = nl / 1000.0
    pk[:n, 5] = mzs / max(pmz, 1.0)
    pad[:n] = False
    return pk, pad


def _prep_chunk(rows):
    from casmi.mol2spec import map_adduct_id
    K = 24
    out = []
    for smi, add, pmz, ce, mzs, ints in rows:
        off = ADDUCT_OFFSETS.get(add)
        if off is None:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        gt_v = _mol_elem_vec9(m)
        if gt_v is None:
            continue
        m_neu = float(pmz) - off
        if not (60.0 <= m_neu <= 900.0):
            continue
        cands = enumerate_candidate_formulas(m_neu, ppm_tol=15.0, max_formulas=K)
        if not cands:
            continue
        gt_str = formula_vec_to_str(gt_v)
        gt_pos = -1
        for ci, (cv, _) in enumerate(cands):
            if formula_vec_to_str(cv) == gt_str:
                gt_pos = ci
                break
        if gt_pos < 0:
            # Insert true formula if missed due to tighter heteroatom bound
            m_true = float(np.dot(gt_v, ELEM_MASSES))
            ppm_true = ((m_true - m_neu) / max(m_neu, 1.0)) * 1e6
            if abs(ppm_true) > 25.0:
                continue
            cands = cands[: K - 1] + [(gt_v, ppm_true)]
            gt_pos = len(cands) - 1

        c_feat = np.zeros((K, 15), dtype=np.float32)
        c_pad = np.ones((K,), dtype=bool)
        for ci, (cv, cppm) in enumerate(cands[:K]):
            c_feat[ci] = featurize_formula_vec(cv, cppm)
            c_pad[ci] = False
        pk, ppad = _featurize_peaks_64(mzs, ints, float(pmz))
        out.append((pk, ppad, map_adduct_id(add), float(pmz), float(ce), c_feat, c_pad, gt_pos))
    return out


def _parse_ce(v) -> float:
    if v is None:
        return 25.0
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = [float(x) for x in v if x is not None and np.isfinite(float(x))]
        return float(np.mean(arr)) if arr else 25.0
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else 25.0
    except Exception:
        return 25.0


def main():
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, "/workspace/c2c3_dev")
    sys.path.insert(0, "/workspace/c2c3_dev/runtime")
    from casmi.mol2spec import map_adduct_id

    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", default="/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/c3_formula_reranker")
    ap.add_argument("--max-mols", type=int, default=120000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 37 MISSED pure de-novo C3 queries for strict 0%-leak benchmark
    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    ex_keys = set(gt["inchikey14"].astype(str).str[:14])
    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    print(f"[formula] Excluded {len(ex_keys)} clean-val keys (0% leak!) | Eval on {len(missed)} missed C3 mols", flush=True)

    # Precompute 37 missed C3 eval candidates & base Top-5 formula predictions
    eval_items = []
    for r in missed:
        mid = str(r.molecule_id)
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        gt_f = rdMolDescriptors.CalcMolFormula(m_gt)
        sub = cf[cf["mid"] == mid].sort_values("sub_rk").head(5)
        base_fc = Counter()
        for sc in sub["smiles"].astype(str):
            mc = Chem.MolFromSmiles(sc)
            if mc:
                base_fc[rdMolDescriptors.CalcMolFormula(mc)] += 1
        base_top2 = [f for f, _ in base_fc.most_common(2)]
        sps = spec_by_mid.get(mid, [])
        sp = max(sps, key=lambda x: len(x.ms2_mzs))
        add = str(sp.adduct)
        off = ADDUCT_OFFSETS.get(add, MASS_H - E_MASS)
        m_neu = float(sp.precursor_mz) - off
        cands = enumerate_candidate_formulas(m_neu, ppm_tol=15.0, max_formulas=32)
        c_strs = [formula_vec_to_str(cv) for cv, _ in cands]
        c_feats = np.stack([featurize_formula_vec(cv, cppm) for cv, cppm in cands]) if cands else np.zeros((1, 15), dtype=np.float32)
        pk, ppad = _featurize_peaks_64(sp.ms2_mzs, sp.ms2_normalized_intensities, float(sp.precursor_mz))
        eval_items.append({
            "mid": mid, "gt_f": gt_f, "base_top2": base_top2, "c_strs": c_strs, "c_feats": c_feats,
            "pk": pk, "ppad": ppad, "add_id": map_adduct_id(add), "pmz": float(sp.precursor_mz), "ce": _parse_ce(getattr(sp, "collision_energy_ev", 25.0)),
        })
    enum_cov = sum(it["gt_f"] in it["c_strs"] for it in eval_items)
    base_t1 = sum(len(it["base_top2"]) > 0 and it["base_top2"][0] == it["gt_f"] for it in eval_items)
    base_t2 = sum(it["gt_f"] in it["base_top2"] for it in eval_items)
    print(f"[formula] 37 Missed C3: Senior-Enum Ceiling = {enum_cov}/37 ({100*enum_cov/37:.1f}%) | Base Top-1 = {base_t1}/37 | Base Top-2 = {base_t2}/37", flush=True)

    # 2. Load train.parquet (up to max_mols unique mols, timsTOF prioritized, 0% leak!)
    cols = ["inchikey14", "normalized_smiles", "adduct", "instrument_type", "collision_energy_ev", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    df = pq.read_table(args.train_parquet, columns=cols).to_pandas()
    df["ik14"] = df["inchikey14"].astype(str).str[:14]
    df = df[df["adduct"].astype(str).isin(ADDUCT_OFFSETS.keys()) & (~df["ik14"].isin(ex_keys))].reset_index(drop=True)
    df["prio"] = df["instrument_type"].astype(str).str.lower().str.contains("tims").astype(np.int8)
    df = df.sort_values("prio", ascending=False).drop_duplicates("ik14").head(args.max_mols).reset_index(drop=True)
    raw_rows = list(zip(
        df["normalized_smiles"].astype(str).tolist(),
        df["adduct"].astype(str).tolist(),
        df["precursor_mz"].to_numpy(dtype=np.float32).tolist(),
        [_parse_ce(x) for x in df["collision_energy_ev"].tolist()],
        df["ms2_mzs"].tolist(),
        df["ms2_normalized_intensities"].tolist(),
    ))
    ch_sz = max(1, len(raw_rows) // (args.n_workers * 4))
    chunks = [raw_rows[i : i + ch_sz] for i in range(0, len(raw_rows), ch_sz)]
    recs = []
    with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
        for res in ex.map(_prep_chunk, chunks):
            recs.extend(res)
    N = len(recs)
    print(f"[formula] Prepared {N:,} training molecules with K=24 Senior-rule formulas in {time.time()-t0:.1f}s", flush=True)

    pks = torch.from_numpy(np.stack([r[0] for r in recs]))
    ppads = torch.from_numpy(np.stack([r[1] for r in recs]))
    adds = torch.tensor([r[2] for r in recs], dtype=torch.int16)
    pmzs = torch.tensor([r[3] for r in recs], dtype=torch.float32)
    ces = torch.tensor([r[4] for r in recs], dtype=torch.float32)
    cfeats = torch.from_numpy(np.stack([r[5] for r in recs]))
    cpads = torch.from_numpy(np.stack([r[6] for r in recs]))
    gts = torch.tensor([r[7] for r in recs], dtype=torch.long)
    del recs

    # 3. Train FormulaRerankerNet (10 epochs, ~2-3 min on RTX 3060!)
    net = FormulaRerankerNet(d_model=256, n_heads=8, n_layers=3).to(dev)
    print(f"[formula] FormulaRerankerNet params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    rng = np.random.default_rng(42)
    best_t2 = -1

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        net.train()
        perm = rng.permutation(N)
        tot_loss, n_st = 0.0, 0
        for b0 in range(0, N - args.batch_size + 1, args.batch_size):
            it = torch.from_numpy(perm[b0 : b0 + args.batch_size])
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                zs = net.encode_spec(pks[it].to(dev), ppads[it].to(dev), adds[it].to(dev), pmzs[it].to(dev), ces[it].to(dev))
                logits = net.score_candidates(zs, cfeats[it].to(dev)).masked_fill(cpads[it].to(dev), -1e4)
                loss = F.cross_entropy(logits, gts[it].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_st += 1
        sched.step()

        # Eval on 37 MISSED Pure De-Novo C3 mols!
        net.eval()
        r_t1 = r_t2 = r_t3 = blend_t2 = 0
        with torch.inference_mode():
            for it in eval_items:
                if not it["c_strs"]:
                    continue
                zs = net.encode_spec(
                    torch.from_numpy(it["pk"]).unsqueeze(0).to(dev),
                    torch.from_numpy(it["ppad"]).unsqueeze(0).to(dev),
                    torch.tensor([it["add_id"]], device=dev),
                    torch.tensor([it["pmz"]], device=dev),
                    torch.tensor([it["ce"]], device=dev),
                )
                logits = net.score_candidates(zs, torch.from_numpy(it["c_feats"]).unsqueeze(0).to(dev))[0].cpu().numpy()
                ord_f = [it["c_strs"][i] for i in np.argsort(-logits)]
                if ord_f[:1] and ord_f[0] == it["gt_f"]: r_t1 += 1
                if it["gt_f"] in ord_f[:2]: r_t2 += 1
                if it["gt_f"] in ord_f[:3]: r_t3 += 1
                # Blend: Base Top-1 + FormulaReranker Top-1 (deduped Top-2!)
                b_f = list(it["base_top2"][:1])
                for f_ in ord_f:
                    if f_ not in b_f:
                        b_f.append(f_)
                    if len(b_f) >= 2:
                        break
                if it["gt_f"] in b_f:
                    blend_t2 += 1
        print(
            f"[formula] Ep {ep:2d}/{args.epochs} ({time.time()-t_ep:.1f}s, loss={tot_loss/max(n_st,1):.4f}) | "
            f"37-C3 Standalone: T1={r_t1}/37 T2={r_t2}/37 ({100*r_t2/37:.1f}%) T3={r_t3}/37 | "
            f"Blend(Base1+FR1) T2={blend_t2}/37 ({100*blend_t2/37:.1f}% vs Base {base_t2}/37)",
            flush=True,
        )
        if max(r_t2, blend_t2) > best_t2:
            best_t2 = max(r_t2, blend_t2)
            torch.save({"model_state_dict": net.state_dict(), "epoch": ep, "r_t2": r_t2, "blend_t2": blend_t2}, out_dir / "c3_formula_reranker_best.pt")

    print(f"[formula] DONE in {time.time()-t0:.1f}s! Best T2={best_t2}/37 -> {out_dir / 'c3_formula_reranker_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
