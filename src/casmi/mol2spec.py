"""Mol2Spec-DualMode-timsTOF: Fast High-Resolution (0.1 Da) Forward-MS2 Spectrum Predictor
for BOTH Positive (timsTOF + Orbitrap/QTOF) AND Negative Mode ([M-H]-, [M+CH2O2-H]-, [M+Cl]-).

Architecture:
  - Input: `featurize_molecule_v3` (Morgan r=2 2048d + Morgan r=3 2048d + AtomPair 2048d + MACCS/Desc 200d = 6344d)
  - Conditioning: Adduct + Polarity + Instrument + Collision Energy + Precursor Mass -> FiLM (gamma, beta)
  - Trunk: 4-block FiLM-conditioned SwiGLU ResNet (d=1024)
  - Dual Forward-MS2 Heads (0.1 Da resolution, sqrt-intensity L2-normalized):
      * frag_head: 10,000 bins covering m/z in [0, 1000) Da (with physical mask m/z <= prec_mz + 2.0)
      * nl_head:    6,000 bins covering Neutral Loss (prec_mz - m/z) in [0, 600) Da
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

FRAG_BINS = 10000   # 0.1 Da resolution up to 1000.0 Da
NL_BINS = 6000      # 0.1 Da resolution up to 600.0 Da
BIN_SCALE = 10.0    # 10 bins per Da = 0.1 Da

MOL2SPEC_ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M-H2O-H]-",
    "[M-2H2O+H]+",
    "[2M+H]+",
    "[2M-H]-",
    "[2M+Na]+",
    "[M]+",
    "[M]-",
    "OTHER",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(MOL2SPEC_ADDUCTS)}
ADDUCT_ALIASES_M2S = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
}

INST_TO_ID = {"timstof": 0, "orbitrap": 1, "qtof": 2, "other": 3}


def map_adduct_id(adduct: str) -> int:
    a = ADDUCT_ALIASES_M2S.get(str(adduct).strip(), str(adduct).strip())
    return ADDUCT_TO_ID.get(a, len(MOL2SPEC_ADDUCTS) - 1)


def map_inst_id(inst: str) -> int:
    s = str(inst).lower()
    if "timstof" in s:
        return 0
    if "orbitrap" in s or "ft" in s:
        return 1
    if "qtof" in s or "tof" in s:
        return 2
    return 3


class FiLMSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, d_cond: int, d_ff: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_cond, 2 * d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_val = nn.Linear(d_model, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gb = self.film(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        h = self.w_out(self.drop(F.silu(self.w_gate(h)) * self.w_val(h)))
        return x + self.drop(h)


class Mol2SpecDualMode(nn.Module):
    def __init__(
        self,
        mol_in_dim: int = 8378,
        d_model: int = 1024,
        d_ff: int = 2048,
        d_cond: int = 128,
        n_layers: int = 4,
        dropout: float = 0.10,
        frag_bins: int = FRAG_BINS,
        nl_bins: int = NL_BINS,
        bin_scale: float = BIN_SCALE,
    ):
        super().__init__()
        self.frag_bins = int(frag_bins)
        self.nl_bins = int(nl_bins)
        self.bin_scale = float(bin_scale)
        self.adduct_emb = nn.Embedding(len(MOL2SPEC_ADDUCTS), 32)
        self.pol_emb = nn.Embedding(2, 16)
        self.inst_emb = nn.Embedding(4, 16)
        self.cont_mlp = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(32 + 16 + 16 + 64, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

        self.mol_in = nn.Sequential(
            nn.Linear(mol_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([
            FiLMSwiGLUBlock(d_model, d_cond, d_ff, dropout=dropout) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.frag_head = nn.Linear(d_model, self.frag_bins)
        self.nl_head = nn.Linear(d_model, self.nl_bins)

        # Pre-register bin centers for physical mass masking
        self.register_buffer("frag_grid", torch.arange(self.frag_bins, dtype=torch.float32) / self.bin_scale, persistent=False)
        self.register_buffer("nl_grid", torch.arange(self.nl_bins, dtype=torch.float32) / self.bin_scale, persistent=False)

    def encode_condition(
        self,
        adduct_id: torch.Tensor,
        pol_id: torch.Tensor,
        inst_id: torch.Tensor,
        ce_ev: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        cont = torch.stack([
            ce_ev / 100.0,
            torch.log1p(ce_ev.clamp(min=0.0)) / 5.0,
            prec_mz / 1000.0,
            torch.log1p(prec_mz.clamp(min=0.0)) / 7.0,
        ], dim=-1)
        c = torch.cat([
            self.adduct_emb(adduct_id),
            self.pol_emb(pol_id),
            self.inst_emb(inst_id),
            self.cont_mlp(cont),
        ], dim=-1)
        return self.cond_proj(c)

    def forward(
        self,
        mol_feat: torch.Tensor,
        adduct_id: torch.Tensor,
        pol_id: torch.Tensor,
        inst_id: torch.Tensor,
        ce_ev: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond = self.encode_condition(adduct_id, pol_id, inst_id, ce_ev, prec_mz)
        h = self.mol_in(mol_feat)
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.final_norm(h)

        # Non-negative sqrt-intensity predictions with physical mass masks
        frag = F.softplus(self.frag_head(h).float())
        nl = F.softplus(self.nl_head(h).float())

        f_mask = (self.frag_grid.unsqueeze(0) <= (prec_mz.float().unsqueeze(1) + 2.5)).to(frag.dtype)
        n_mask = (self.nl_grid.unsqueeze(0) <= (prec_mz.float().unsqueeze(1) - 10.0).clamp(min=20.0)).to(nl.dtype)
        frag = frag * f_mask
        nl = nl * n_mask

        frag = F.normalize(frag, p=2, dim=-1, eps=1e-6)
        nl = F.normalize(nl, p=2, dim=-1, eps=1e-6)
        return frag, nl


def build_sparse_target_vecs(
    bin_idx: torch.Tensor,
    sqrt_int: torch.Tensor,
    n_bins: int,
    smooth_neighbor: float = 0.25,
) -> torch.Tensor:
    """Scatter sparse (B, P) peak bins & sqrt-intensities into L2-normalized (B, n_bins) dense GPU targets
    with ±0.1 Da smoothing to handle bin-boundary jitter."""
    B = bin_idx.shape[0]
    tgt = torch.zeros((B, n_bins), dtype=torch.float32, device=bin_idx.device)
    valid = (bin_idx >= 0) & (bin_idx < n_bins) & (sqrt_int > 0)
    idx_safe = bin_idx.clamp(0, n_bins - 1)
    val_safe = torch.where(valid, sqrt_int.float(), torch.zeros_like(sqrt_int, dtype=torch.float32))
    tgt.scatter_add_(1, idx_safe, val_safe)
    if smooth_neighbor > 0.0:
        idx_l = (bin_idx - 1).clamp(0, n_bins - 1)
        idx_r = (bin_idx + 1).clamp(0, n_bins - 1)
        val_nb = val_safe * smooth_neighbor
        tgt.scatter_add_(1, idx_l, torch.where(valid & (bin_idx > 0), val_nb, torch.zeros_like(val_nb)))
        tgt.scatter_add_(1, idx_r, torch.where(valid & (bin_idx < n_bins - 1), val_nb, torch.zeros_like(val_nb)))
    return F.normalize(tgt, p=2, dim=-1, eps=1e-6)
