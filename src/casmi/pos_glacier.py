"""Pos-GLACIER: Exact-Mass (0.01 Da / 20 ppm) Bond-Breaking Subgraph-Fragmentation Neural Simulator
for Positive Mode MS2 ([M+H]+, [M+NH4]+, [M+Na]+, [M+K]+, [M-H2O+H]+, [M-2H2O+H]+)
using ONLY PyTorch + RDKit + NumPy (100% Python 3.13 compatible, zero DGL/ice_site wheel deps!).

Reuses NegGLACIERNet & featurize_neg_glacier (neutral bond-breaking subgraph graph) with
Positive-Mode Ionization Physics:
  - [M+H]+ / [M+NH4]+ / [M-H2O+H]+ / [M]+ : subgraph shifts ΔH in {-1, 0, +1, +2, +3} - e
  - [M+Na]+ : BOTH protonated AND sodiated subgraph shifts {-H, +H, +2H, +Na-H, +Na}
  - [M+K]+  : BOTH protonated AND potassiated subgraph shifts {-H, +H, +2H, +K-H, +K}
  - Adduct-aware Neutral Losses from BOTH [M+H]+ and precursor_mz (handling [M+NH4 - NH3]+ = [M+H]+!)
"""
from __future__ import annotations

import numpy as np

from casmi.neg_glacier import (
    E_MASS,
    H_MASS,
    MAX_ATOMS_NG,
    MAX_FRAGS_NG,
    N_NL_CHANNELS,
    N_SUB_CHANNELS,
    N_TOTAL_CHANNELS,
    NegGLACIERNet,
    featurize_neg_glacier,
    spectral_entropy_sim,
)

NA_ION_MASS = 22.98976928 - E_MASS
K_ION_MASS = 38.96370649 - E_MASS

POS_DH_SHIFTS = np.array([-1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32) * H_MASS - E_MASS
POS_NA_SHIFTS = np.array([
    -H_MASS - E_MASS,
    H_MASS - E_MASS,
    2.0 * H_MASS - E_MASS,
    NA_ION_MASS - H_MASS,
    NA_ION_MASS,
], dtype=np.float32)
POS_K_SHIFTS = np.array([
    -H_MASS - E_MASS,
    H_MASS - E_MASS,
    2.0 * H_MASS - E_MASS,
    K_ION_MASS - H_MASS,
    K_ION_MASS,
], dtype=np.float32)

# 8 core Positive NLs from [M+H]+
POS_MH_NLS = np.array([
    18.010565,   # H2O
    17.026549,   # NH3
    27.994915,   # CO
    43.989829,   # CO2
    36.021129,   # 2*H2O
    42.010565,   # C2H2O (ketene / acetyl)
    32.026215,   # CH3OH
    162.052823,  # C6H10O5 (hexose)
], dtype=np.float32)

# 7 core Positive NLs directly from prec_mz (critical for [M+NH4]+, [M+Na]+, [M+K]+)
POS_PREC_NLS = np.array([
    18.010565,   # H2O
    17.026549,   # NH3 ([M+NH4 - NH3]+ = [M+H]+)
    27.994915,   # CO
    43.989829,   # CO2
    35.037114,   # H2O + NH3
    162.052823,  # C6H10O5 (hexose)
    176.032088,  # C6H8O6 (glucuronide)
], dtype=np.float32)


def _pos_shifts_for_adduct(adduct: str) -> np.ndarray:
    a = str(adduct or "").strip()
    if "Na" in a:
        return POS_NA_SHIFTS
    if "+K" in a:
        return POS_K_SHIFTS
    return POS_DH_SHIFTS


def channel_mzs_pos_from_frag_mass(
    frag_mass: np.ndarray,
    prec_mass: float,
    prec_mz: float,
    n_frags: int,
    adduct: str = "[M+H]+",
) -> np.ndarray:
    """Compute exact m/z for all 497 Positive-Mode channels (invalid frags -> -1.0)."""
    mzs = np.full(N_TOTAL_CHANNELS, -1.0, dtype=np.float32)
    if n_frags > 0:
        shifts = _pos_shifts_for_adduct(adduct)
        sub_mzs = (frag_mass[:n_frags, None] + shifts[None, :]).ravel()
        mzs[: n_frags * 5] = sub_mzs
    mh_plus = float(prec_mass) + H_MASS - E_MASS
    # 8 core NLs from [M+H]+
    mzs[N_SUB_CHANNELS : N_SUB_CHANNELS + 8] = mh_plus - POS_MH_NLS
    # Intact [M+H]+ (critical #1 peak for [M+NH4]+!)
    mzs[N_SUB_CHANNELS + 8] = mh_plus
    # 7 exact NLs directly from prec_mz
    mzs[N_SUB_CHANNELS + 9 : N_SUB_CHANNELS + 16] = float(prec_mz) - POS_PREC_NLS
    # Intact precursor m/z
    mzs[N_SUB_CHANNELS + 16] = float(prec_mz)
    return mzs


__all__ = [
    "NegGLACIERNet",
    "featurize_neg_glacier",
    "spectral_entropy_sim",
    "channel_mzs_pos_from_frag_mass",
    "MAX_ATOMS_NG",
    "MAX_FRAGS_NG",
    "N_TOTAL_CHANNELS",
    "N_SUB_CHANNELS",
    "N_NL_CHANNELS",
]
