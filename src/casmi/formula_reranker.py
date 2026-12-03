"""FormulaRerankerNet: MS2-to-Exact-Formula Cross-Encoder (~2.78M params).

Shared inference module so the runtime dataset ships both the training script's
classes and the enumerator without duplicating code (see
scripts/train_c3_formula_reranker.py — the training script imports this module).

Measured on the 37 missed pure de-novo Class-3 molecules (0% leak):
  - Standalone: formula Top-1 27/37 (73.0%), Top-2 29/37 (78.4%)
  - Blend(Base Top-1 + FormulaReranker Top-1): Top-2 31/37 (83.8%, +10.8% vs Base)
Checkpoint: nguynhucng/casmi26-c3-formula-reranker-ckpt (c3_formula_reranker_best.pt,
keys {model_state_dict, epoch, r_t2, blend_t2}, d_model=256, n_heads=8, n_layers=3).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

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

ELEM_MASSES = np.array(
    [MASS_C, MASS_H, MASS_N, MASS_O, MASS_F, MASS_CL, MASS_BR, MASS_S, MASS_P],
    dtype=np.float64,
)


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
        if m_cl > neutral_mass + tol:
            break
        for n_br in range(0, 2):
            m_br = m_cl + n_br * MASS_BR
            if m_br > neutral_mass + tol:
                break
            for n_s in range(0, 3):
                m_s = m_br + n_s * MASS_S
                if m_s > neutral_mass + tol:
                    break
                for n_p in range(0, 2):
                    m_p = m_s + n_p * MASS_P
                    if m_p > neutral_mass + tol:
                        break
                    for n_f in range(0, 5):
                        m_f = m_p + n_f * MASS_F
                        if m_f > neutral_mass + tol:
                            break
                        for n_n in range(0, 9):
                            m_n = m_f + n_n * MASS_N
                            if m_n > neutral_mass + tol:
                                break
                            for n_o in range(0, 14):
                                m_o = m_n + n_o * MASS_O
                                rem_ch = neutral_mass - m_o
                                if rem_ch < 12.0 - tol:
                                    break
                                # Solve 12*C + 1.007825*H ≈ rem_ch
                                c_lo = max(min_c, int((rem_ch - tol) / 14.02))
                                c_hi = min(max_c, int((rem_ch + tol) / 12.0))
                                for n_c in range(c_lo, c_hi + 1):
                                    rem_h = rem_ch - n_c * MASS_C
                                    n_h = int(round(rem_h / MASS_H))
                                    if n_h < 0 or n_h > 2 * n_c + n_n + n_p + 2:
                                        continue
                                    # Nitrogen rule & RDBE >= -0.5
                                    rdbe = (
                                        n_c
                                        - 0.5 * (n_h + n_f + n_cl + n_br)
                                        + 0.5 * (n_n + n_p)
                                        + 1.0
                                    )
                                    if rdbe < -0.5 or (int(round(rdbe * 2)) % 2 != 0):
                                        continue
                                    m_calc = m_o + n_c * MASS_C + n_h * MASS_H
                                    err = m_calc - neutral_mass
                                    if abs(err) <= tol:
                                        ppm = (err / max(neutral_mass, 1.0)) * 1e6
                                        vec = np.array(
                                            [
                                                n_c,
                                                n_h,
                                                n_n,
                                                n_o,
                                                n_f,
                                                n_cl,
                                                n_br,
                                                n_s,
                                                n_p,
                                            ],
                                            dtype=np.float32,
                                        )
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
    """Cross-modal MS2-to-Exact-Formula Reranker (~2.78M params)."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, n_layers: int = 3):
        super().__init__()
        self.peak_in = nn.Sequential(
            nn.Linear(6, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.spec_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model,
                n_heads,
                d_model * 4,
                0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=n_layers,
        )
        self.adduct_emb = nn.Embedding(16, 32)
        self.spec_proj = nn.Sequential(
            nn.Linear(d_model * 2 + 32 + 2, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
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

    def encode_spec(
        self,
        peaks: torch.Tensor,
        peak_pad: torch.Tensor,
        add_id: torch.Tensor,
        pmz: torch.Tensor,
        ce: torch.Tensor,
    ):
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
        return self.spec_proj(
            torch.cat([h_mean, h_max, self.adduct_emb(add_id.long()), meta], dim=-1)
        )

    def score_candidates(
        self, z_spec: torch.Tensor, cand_feats: torch.Tensor
    ) -> torch.Tensor:
        """z_spec: (B, D), cand_feats: (B, K, 15) -> logits: (B, K)."""
        zf = self.form_mlp(cand_feats.float())
        zs = z_spec.unsqueeze(1).expand_as(zf)
        return self.scorer(torch.cat([zs, zf, zs * zf], dim=-1)).squeeze(-1)


def featurize_formula_vec(v: np.ndarray, ppm: float) -> np.ndarray:
    c, h, n, o, f, cl, br, s, p = v
    rdbe = c - 0.5 * (h + f + cl + br) + 0.5 * (n + p) + 1.0
    c_safe = max(float(c), 1.0)
    return np.array(
        [
            c / 30.0,
            h / 50.0,
            n / 10.0,
            o / 12.0,
            f / 4.0,
            cl / 3.0,
            br / 2.0,
            s / 3.0,
            p / 2.0,
            rdbe / 20.0,
            h / c_safe / 2.5,
            o / c_safe,
            n / c_safe,
            (n + o + s + p) / c_safe,
            ppm / 15.0,
        ],
        dtype=np.float32,
    )


def mol_elem_vec9(mol: Chem.Mol) -> np.ndarray | None:
    v = np.zeros(9, dtype=np.float32)
    tot_h = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        tot_h += int(a.GetTotalNumHs())
        if z == 6:
            v[0] += 1
        elif z == 7:
            v[2] += 1
        elif z == 8:
            v[3] += 1
        elif z == 9:
            v[4] += 1
        elif z == 17:
            v[5] += 1
        elif z == 35:
            v[6] += 1
        elif z == 16:
            v[7] += 1
        elif z == 15:
            v[8] += 1
        elif z != 1:
            return None  # rare element outside CHNOFClBrSP
    v[1] = tot_h
    return v


def featurize_peaks_64(mzs, ints, pmz: float) -> tuple[np.ndarray, np.ndarray]:
    pk = np.zeros((64, 6), dtype=np.float16)
    pad = np.ones((64,), dtype=bool)
    if mzs is None or ints is None or len(mzs) == 0:
        return pk, pad
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = (
        np.isfinite(mzs)
        & np.isfinite(ints)
        & (ints > 0.0)
        & (mzs >= 40.0)
        & (mzs <= pmz + 2.0)
    )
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


def load_formula_reranker(ckpt_path, dev):
    """Load FormulaRerankerNet checkpoint (d_model=256, n_heads=8, n_layers=3)."""
    # Our own checkpoint contains only tensors + plain scalars, but the training script
    # saved it with weights_only=False; verify its contents stay flat data before loading.
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    net = FormulaRerankerNet(d_model=256, n_heads=8, n_layers=3).to(dev)
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net.eval()
    return net


def formula_top2_for_query(
    net: FormulaRerankerNet,
    mzs: np.ndarray,
    ints: np.ndarray,
    pmz: float,
    adduct: str,
    ce: float,
    dev,
    k_out: int = 2,
    ppm_tol: float = 15.0,
    max_formulas: int = 32,
) -> list[str]:
    """Non-oracle formula selection: enumerate Senior-rule candidates within ppm_tol of the
    neutral mass implied by precursor+adduct, score them with the trained cross-encoder,
    and return the top-k formula strings (empty list when no candidate enumerates).
    """
    off = ADDUCT_OFFSETS.get(adduct)
    if off is None:
        return []
    m_neu = float(pmz) - off
    if not (60.0 <= m_neu <= 900.0):
        return []
    cands = enumerate_candidate_formulas(
        m_neu, ppm_tol=ppm_tol, max_formulas=max_formulas
    )
    if not cands:
        return []
    c_feat = np.stack([featurize_formula_vec(cv, cppm) for cv, cppm in cands])
    pk, ppad = featurize_peaks_64(mzs, ints, float(pmz))
    add_id = int(
        __import__("casmi.mol2spec", fromlist=["map_adduct_id"]).map_adduct_id(adduct)
    )
    pk_t = torch.from_numpy(pk).unsqueeze(0).to(dev)
    pad_t = torch.from_numpy(ppad).unsqueeze(0).to(dev)
    add_t = torch.tensor([add_id], dtype=torch.long, device=dev)
    pmz_t = torch.tensor([float(pmz)], dtype=torch.float32, device=dev)
    ce_t = torch.tensor([float(ce)], dtype=torch.float32, device=dev)
    cf_t = torch.from_numpy(c_feat).unsqueeze(0).to(dev)
    with torch.no_grad():
        z_spec = net.encode_spec(pk_t, pad_t, add_t, pmz_t, ce_t)
        logits = net.score_candidates(z_spec, cf_t)[0]
    order = torch.argsort(-logits).tolist()
    return [formula_vec_to_str(cands[i][0]) for i in order[:k_out]]


__all__ = [
    "ADDUCT_OFFSETS",
    "ELEM_MASSES",
    "FormulaRerankerNet",
    "enumerate_candidate_formulas",
    "featurize_formula_vec",
    "featurize_peaks_64",
    "formula_top2_for_query",
    "formula_vec_to_str",
    "load_formula_reranker",
    "mol_elem_vec9",
]
