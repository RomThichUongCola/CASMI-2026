"""Compact, self-contained SpecGraphNet-v3 inference module for Kaggle Stage 4 & VT."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdFingerprintGenerator import GetAtomPairGenerator, GetMorganGenerator

_R2_GEN = GetMorganGenerator(radius=2, fpSize=4096)
_R3_GEN = GetMorganGenerator(radius=3, fpSize=2048)
_AP_GEN = GetAtomPairGenerator(fpSize=2048)
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(64)

MAX_PEAKS = 128
PEAK_RAW_DIM = 8
META_DIM = 6
FP_R2_DIM = 4096
FP_R3_DIM = 2048
FP_AP_DIM = 2048
MACCS_DIM = 167
DESC_DIM = 19
MOL_FEAT_DIM = FP_R2_DIM + FP_R3_DIM + FP_AP_DIM + MACCS_DIM + DESC_DIM  # 8378
N_FOURIER = 24
ELEM_DIM = 11
ELEM_BIN_DIM = 6

ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
ADDUCT_ALIASES = {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+H-H2O]+": "[M-H2O+H]+"}
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}
_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")


def adduct_to_id(adduct):
    if not adduct:
        return 0
    return ADDUCT_TO_ID.get(ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip()), 0)


def featurize_spectrum_v3(mzs, intensities, precursor_mz, neutral_mass, adduct, ce_ev=None, polarity=None):
    mz_arr = np.asarray(mzs, dtype=np.float32).ravel()
    it_arr = np.asarray(intensities, dtype=np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    p_mz = np.zeros(MAX_PEAKS, dtype=np.float32)
    p_it = np.zeros(MAX_PEAKS, dtype=np.uint16)
    plen = min(n_peaks, MAX_PEAKS)
    prec = float(precursor_mz) if precursor_mz is not None and np.isfinite(precursor_mz) else 0.0
    nm = float(neutral_mass) if neutral_mass is not None and np.isfinite(neutral_mass) else prec
    if plen > 0:
        if n_peaks > MAX_PEAKS:
            top_idx = np.argpartition(it_arr, -MAX_PEAKS)[-MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_idx], it_arr[top_idx]
        order = np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[order], it_arr[order]
        max_it = float(np.max(it_arr))
        it_norm = np.clip(it_arr / max_it, 0.0, 1.0) if max_it > 0.0 else np.zeros_like(it_arr)
        p_mz[:plen] = mz_arr
        p_it[:plen] = np.round(it_norm * 65535.0).astype(np.uint16)
    ce_known = 1.0 if (ce_ev is not None and np.isfinite(ce_ev) and float(ce_ev) > 0.0) else 0.0
    ce_val = float(np.clip(float(ce_ev), 0.0, 200.0) / 100.0) if ce_known > 0.0 else 0.0
    pol = 1.0
    if polarity is not None:
        if isinstance(polarity, str):
            if polarity.strip().lower() in ("n", "neg", "negative", "-", "-1"):
                pol = -1.0
        elif float(polarity) < 0:
            pol = -1.0
    elif adduct and str(adduct).strip().endswith("-"):
        pol = -1.0
    meta = np.array([nm / 1000.0, prec / 1000.0, ce_val, ce_known, pol, math.log1p(n_peaks) / 6.0], dtype=np.float32)
    return {"peaks_mz": p_mz, "peaks_it_u16": p_it, "meta": meta, "adduct_id": adduct_to_id(adduct), "peak_len": plen}


def featurize_molecule_v3(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        mol = None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = _TAUT_ENUM.Canonicalize(mol)
    except Exception:
        pass
    r2_log = np.log1p(_R2_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    r3_bin = _R3_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
    ap_bin = _AP_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[:MACCS_DIM]
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        counts["H"] += atom.GetTotalNumHs()
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    dbe = nC - (nH + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0 + nN / 2.0 + 1.0
    desc19 = np.array([
        Descriptors.ExactMolWt(mol) / 1000.0, Descriptors.MolLogP(mol) / 10.0, Descriptors.TPSA(mol) / 200.0,
        rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRings(mol) / 10.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0, rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
        rdMolDescriptors.CalcNumHBD(mol) / 10.0, rdMolDescriptors.CalcNumHBA(mol) / 15.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0, dbe / 20.0,
        nO / max(nC, 1), nN / max(nC, 1), 1.0 if nN > 0 else 0.0, 1.0 if counts["S"] > 0 else 0.0,
        1.0 if counts["P"] > 0 else 0.0, 1.0 if counts["F"] > 0 else 0.0, 1.0 if counts["Cl"] > 0 else 0.0,
    ], dtype=np.float32)
    md = np.concatenate([maccs, desc19]).astype(np.float32)
    np.nan_to_num(md, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    md = md.astype(np.float16).astype(np.float32)
    mf = np.concatenate([r2_log, r3_bin, ap_bin, md]).astype(np.float32)
    return mf


def expand_peaks_v3_torch(peaks_mz, peaks_it_u16, meta, peak_len):
    mz = peaks_mz.float()
    it = peaks_it_u16.float() / 65535.0
    prec = torch.clamp(meta[..., 1:2].float() * 1000.0, min=1.0)
    nl = prec - mz
    log101 = math.log(101.0)
    out = torch.stack([
        mz / 1000.0, torch.sqrt(torch.clamp(it, min=0.0)),
        torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101,
        nl / 1000.0, mz / prec, it, mz - torch.round(mz), nl - torch.round(nl),
    ], dim=-1)
    pos = torch.arange(MAX_PEAKS, device=out.device).view(1, 1, MAX_PEAKS)
    return torch.where((pos < peak_len.unsqueeze(-1)).unsqueeze(-1), out, torch.zeros_like(out))


class PreLNBlock(nn.Module):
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

    def forward(self, x, attn_mask=None):
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))


class ResMLPBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.norm(x))))))


class SpecGraphNetV3(nn.Module):
    def __init__(self, d_model=512, nhead=8, peak_layers=6, fusion_layers=2, mol_hidden=1024, mol_blocks=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, N_FOURIER)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 4 * N_FOURIER, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = nn.LayerNorm(d_model)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = nn.LayerNorm(d_model)
        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_r2_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_R2_DIM))
        self.fp_r3_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_R3_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(d_model, 256), nn.GELU())
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)
        self.mol_in = nn.Sequential(nn.Linear(MOL_FEAT_DIM, mol_hidden), nn.LayerNorm(mol_hidden), nn.GELU())
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        pk = peaks.view(bs, p, PEAK_RAW_DIM)
        ang_mz, ang_nl = pk[..., 0:1] * self.fourier_freqs, pk[..., 3:4] * self.fourier_freqs
        peak_emb = self.peak_in(torch.cat([pk, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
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
        h_mol = self.fusion_norm(y)[:, 0, :]
        return F.normalize(self.spec_proj(h_mol.float()), dim=-1)

    def encode_molecules(self, mol_feat):
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)


def load_sgn_v3(ckpt_path, dev):
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    net = SpecGraphNetV3().to(dev)
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    net.eval()
    return net


def score_mol_sgn_v3(net, spectra_recs, smiles_list, dev, mol_cache=None):
    """Pure cosine-head scoring (no noisy FP head)."""
    if not spectra_recs or not smiles_list:
        return None
    recs = spectra_recs[:6]
    s = len(recs)
    mz = np.zeros((1, s, MAX_PEAKS), dtype=np.float32)
    it = np.zeros((1, s, MAX_PEAKS), dtype=np.int32)
    meta = np.zeros((1, s, META_DIM), dtype=np.float32)
    add_id = np.zeros((1, s), dtype=np.int64)
    plen = np.zeros((1, s), dtype=np.int64)
    sval = np.ones((1, s), dtype=bool)
    for i, (mzs, its, prec, nm, add, ce, pol) in enumerate(recs):
        f = featurize_spectrum_v3(mzs, its, prec, nm, add, ce_ev=ce, polarity=pol)
        mz[0, i], it[0, i], meta[0, i], add_id[0, i], plen[0, i] = f["peaks_mz"], f["peaks_it_u16"].astype(np.int32), f["meta"], f["adduct_id"], f["peak_len"]

    feats, okm = [], []
    for smi in smiles_list:
        if mol_cache is not None:
            if smi not in mol_cache:
                mol_cache[smi] = featurize_molecule_v3(smi)
            mf = mol_cache[smi]
        else:
            mf = featurize_molecule_v3(smi)
        if mf is None:
            feats.append(np.zeros(MOL_FEAT_DIM, dtype=np.float32))
            okm.append(False)
        else:
            feats.append(mf)
            okm.append(True)
    ok_arr = np.asarray(okm, dtype=bool)
    if ok_arr.sum() < 2:
        return None

    with torch.inference_mode():
        t_pk = expand_peaks_v3_torch(torch.from_numpy(mz).to(dev), torch.from_numpy(it).to(dev), torch.from_numpy(meta).to(dev), torch.from_numpy(plen).to(dev))
        z_spec = net.encode_spectra(t_pk, torch.from_numpy(meta).to(dev), torch.from_numpy(add_id).to(dev), torch.from_numpy(plen).to(dev), torch.from_numpy(sval).to(dev))
        z_cand = net.encode_molecules(torch.from_numpy(np.stack(feats)).to(dev))
        sc = (z_cand @ z_spec[0]).cpu().numpy().astype(np.float64)
    sc[~ok_arr] = np.nan
    return sc
