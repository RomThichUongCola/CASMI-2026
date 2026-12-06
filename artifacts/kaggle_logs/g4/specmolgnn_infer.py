"""Compact, self-contained SpecMolGNN-v1 inference module for Kaggle Stage 4."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
import sgn_v3_infer as _s3

MAX_ATOMS = 63
PAIR_TRIU_LEN = (MAX_ATOMS * (MAX_ATOMS - 1)) // 2  # 1953
ATOM_FEAT_EXP_DIM = 28
_ELEM_VOCAB = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I", "B")
_ELEM_TO_ID = {e: i for i, e in enumerate(_ELEM_VOCAB)}
_TRIU_I, _TRIU_J = np.triu_indices(MAX_ATOMS, k=1)
_PAIR_LUT_NP = np.full((MAX_ATOMS, MAX_ATOMS), PAIR_TRIU_LEN, dtype=np.int32)
_PAIR_LUT_NP[_TRIU_I, _TRIU_J] = np.arange(PAIR_TRIU_LEN, dtype=np.int32)
_PAIR_LUT_NP[_TRIU_J, _TRIU_I] = np.arange(PAIR_TRIU_LEN, dtype=np.int32)


def _hybrid_id(hyb):
    ht = Chem.HybridizationType
    if hyb == ht.SP: return 1
    if hyb == ht.SP2: return 2
    if hyb == ht.SP3: return 3
    if hyb in (ht.SP3D, ht.SP3D2): return 4
    return 0


def _bond_type_id(bond):
    bt = Chem.BondType
    t = bond.GetBondType()
    if t == bt.SINGLE: return 1
    if t == bt.DOUBLE: return 2
    if t == bt.TRIPLE: return 3
    if t == bt.AROMATIC: return 4
    return 1


def featurize_graph_v1(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        mol = None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = _s3._TAUT_ENUM.Canonicalize(mol)
    except Exception:
        pass
    n_raw = mol.GetNumAtoms()
    if n_raw == 0:
        return None
    n_atoms = min(n_raw, MAX_ATOMS)
    atom_u8 = np.zeros((MAX_ATOMS, 6), dtype=np.uint8)
    large_ring = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) >= 7:
            large_ring.update(ring)
    for idx in range(n_atoms):
        a = mol.GetAtomWithIdx(idx)
        atom_u8[idx, 0] = _ELEM_TO_ID.get(a.GetSymbol(), len(_ELEM_VOCAB))
        atom_u8[idx, 1] = min(7, max(0, int(a.GetDegree())))
        atom_u8[idx, 2] = min(4, max(0, int(a.GetFormalCharge()) + 2))
        atom_u8[idx, 3] = min(4, max(0, int(a.GetTotalNumHs())))
        atom_u8[idx, 4] = _hybrid_id(a.GetHybridization())
        mask = 0
        if a.GetIsAromatic(): mask |= 1
        if a.IsInRing(): mask |= 2
        if a.IsInRingSize(3): mask |= 4
        if a.IsInRingSize(4): mask |= 8
        if a.IsInRingSize(5): mask |= 16
        if a.IsInRingSize(6): mask |= 32
        if idx in large_ring: mask |= 64
        atom_u8[idx, 5] = mask
    dmat = Chem.GetDistanceMatrix(mol)
    spd = np.full((MAX_ATOMS, MAX_ATOMS), 15, dtype=np.uint8)
    sub = dmat[:n_atoms, :n_atoms]
    sub_d = np.where(np.isfinite(sub) & (sub < 1000.0), sub, 15.0)
    spd[:n_atoms, :n_atoms] = np.clip(np.rint(sub_d), 0, 15).astype(np.uint8)
    bond = np.zeros((MAX_ATOMS, MAX_ATOMS), dtype=np.uint8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i < n_atoms and j < n_atoms:
            bt = _bond_type_id(b)
            bond[i, j] = bt
            bond[j, i] = bt
    pair_triu = ((bond << 4) | spd)[_TRIU_I, _TRIU_J].astype(np.uint8)
    return atom_u8, int(n_atoms), pair_triu


def expand_atom_feat_torch(atom_u8, n_atoms):
    b = atom_u8.shape[0]
    dev = atom_u8.device
    a_i32 = atom_u8.to(torch.int32)
    elem_oh = (a_i32[..., 0:1].clamp(0, 11) == torch.arange(12, device=dev, dtype=torch.int32).view(1, 1, 12)).float()
    deg = a_i32[..., 1:2].float() * 0.25
    chg = (a_i32[..., 2:3].float() - 2.0) * 0.5
    num_h = a_i32[..., 3:4].float() * 0.25
    hyb_oh = (a_i32[..., 4:5].clamp(0, 4) == torch.arange(5, device=dev, dtype=torch.int32).view(1, 1, 5)).float()
    ring_f = ((a_i32[..., 5:6] >> torch.arange(7, device=dev, dtype=torch.int32).view(1, 1, 7)) & 1).float()
    nat_f = (n_atoms.float() * (1.0 / float(MAX_ATOMS))).view(b, 1, 1).expand(b, MAX_ATOMS, 1)
    return torch.cat([elem_oh, deg, chg, num_h, hyb_oh, ring_f, nat_f], dim=-1)


class GraphormerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_bias):
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_bias, dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))


class MolGraphormerEncoder(nn.Module):
    def __init__(self, d_model=384, out_dim=512, nhead=8, layers=6, dropout=0.1):
        super().__init__()
        self.d_model, self.nhead = d_model, nhead
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_EXP_DIM, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.spd_emb = nn.Embedding(16, nhead)
        self.bond_emb = nn.Embedding(5, nhead)
        self.cls_bias = nn.Parameter(torch.zeros(1, nhead, 1, 1))
        self.blocks = nn.ModuleList([GraphormerBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.mol_out = nn.Linear(d_model, out_dim)
        self.register_buffer("pair_lut", torch.from_numpy(_PAIR_LUT_NP.copy()), persistent=False)
        self.register_buffer("spd_lut80", torch.arange(80, dtype=torch.int32) & 0xF, persistent=False)
        self.register_buffer("bond_lut80", (torch.arange(80, dtype=torch.int32) >> 4).clamp(0, 4), persistent=False)
        self.register_buffer("c80", torch.arange(80, dtype=torch.int32).view(1, 1, 80), persistent=False)
        idx = torch.arange(MAX_ATOMS + 1, dtype=torch.int32)
        self.register_buffer("cls_mask", (idx.view(1, 1, MAX_ATOMS + 1, 1) == 0) | (idx.view(1, 1, 1, MAX_ATOMS + 1) == 0), persistent=False)
        self.register_buffer("pos63", torch.arange(MAX_ATOMS, dtype=torch.int32).unsqueeze(0), persistent=False)

    def forward_triu(self, atom_feat, n_atoms, pair_triu_u8):
        b = atom_feat.shape[0]
        x = torch.cat([self.cls_tok.expand(b, 1, self.d_model), self.atom_in(atom_feat)], dim=1)
        w80 = (self.spd_emb.weight[self.spd_lut80] + self.bond_emb.weight[self.bond_lut80]).to(dtype=x.dtype)
        p_bias_triu = (pair_triu_u8.to(torch.int32).clamp(0, 79).unsqueeze(-1) == self.c80).to(dtype=x.dtype) @ w80
        p_bias_pad = torch.cat([p_bias_triu, w80[0:1].unsqueeze(0).expand(b, 1, self.nhead)], dim=1)
        attn_bias = F.pad(p_bias_pad[:, self.pair_lut].permute(0, 3, 1, 2), (1, 0, 1, 0), value=0.0)
        attn_bias = torch.where(self.cls_mask, self.cls_bias.to(dtype=x.dtype), attn_bias)
        tok_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), self.pos63 < n_atoms.to(torch.int32).unsqueeze(1)], dim=1)
        attn_bias = attn_bias + torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(b, 1, 1, MAX_ATOMS + 1)
        for blk in self.blocks:
            x = blk(x, attn_bias)
        return F.normalize(self.mol_out(self.norm(x)[:, 0, :]).float(), dim=-1)


class SpecMolGNNV1(nn.Module):
    def __init__(self, spec_dim=512, nhead=8, peak_layers=6, fusion_layers=2, mol_dim=384, mol_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = spec_dim
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, _s3.N_FOURIER)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(_s3.PEAK_RAW_DIM + 4 * _s3.N_FOURIER, spec_dim)
        self.meta_proj = nn.Linear(_s3.META_DIM, spec_dim)
        self.adduct_emb = nn.Embedding(len(_s3.ADDUCT_VOCAB), spec_dim)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, spec_dim) * 0.02)
        self.peak_blocks = nn.ModuleList([_s3.PreLNBlock(spec_dim, nhead, spec_dim * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = nn.LayerNorm(spec_dim)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, spec_dim) * 0.02)
        self.fusion_blocks = nn.ModuleList([_s3.PreLNBlock(spec_dim, nhead, spec_dim * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = nn.LayerNorm(spec_dim)
        self.spec_proj = nn.Linear(spec_dim, spec_dim)
        self.fp_r2_head = nn.Sequential(nn.Linear(spec_dim, 1024), nn.GELU(), nn.Linear(1024, _s3.FP_R2_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(spec_dim, 256), nn.GELU())
        self.elem_head = nn.Linear(256, _s3.ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, _s3.ELEM_BIN_DIM)
        self.mol_encoder = MolGraphormerEncoder(d_model=mol_dim, out_dim=spec_dim, nhead=nhead, layers=mol_layers, dropout=dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        pk = peaks.view(bs, p, _s3.PEAK_RAW_DIM)
        ang_mz, ang_nl = pk[..., 0:1] * self.fourier_freqs, pk[..., 3:4] * self.fourier_freqs
        peak_emb = self.peak_in(torch.cat([pk, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, _s3.META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        tok_valid = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), pos < peak_len.view(bs).unsqueeze(1)], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        h_spec = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        return F.normalize(self.spec_proj(self.fusion_norm(y)[:, 0, :].float()), dim=-1)

    def encode_molecules_triu(self, atom_u8, n_atoms, pair_triu_u8):
        return self.mol_encoder.forward_triu(expand_atom_feat_torch(atom_u8, n_atoms), n_atoms, pair_triu_u8)


def load_specmolgnn_v1(ckpt_path, dev):
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    net = SpecMolGNNV1().to(dev)
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    net.eval()
    return net
