"""Pre-encode np_superpool_v1 single-component molecules using SpecGraphNet-v2 on Kaggle GPU."""

from __future__ import annotations

import glob
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import rdkit  # noqa: F401
except ImportError:
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(glob.glob(f"/kaggle/input/**/rdkit*{py_tag}*.whl", recursive=True))
    if not wheels:
        wheels = sorted(glob.glob("/kaggle/input/**/rdkit*.whl", recursive=True))
    assert wheels, f"RDKit wheel not found for {py_tag}"
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", wheels[0]])

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors  # noqa: E402
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

MAX_PEAKS = 128
PEAK_RAW_DIM = 6
META_DIM = 6
FP_DIM = 4096
MACCS_DIM = 167
DESC_DIM = 20
MOL_FEAT_DIM = FP_DIM + MACCS_DIM + DESC_DIM
ELEM_DIM = 11
ELEM_BIN_DIM = 6
ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
_ELEM_SCALES = np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float32)
_MORGAN_GEN = None


def _get_morgan_gen():
    global _MORGAN_GEN
    if _MORGAN_GEN is None:
        _MORGAN_GEN = GetMorganGenerator(radius=2, fpSize=FP_DIM)
    return _MORGAN_GEN


def _mol_worker(item: tuple[int, str]):
    idx, smi = item
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return idx, None
    count_fp = _get_morgan_gen().GetCountFingerprintAsNumPy(mol)
    fp_u8 = np.clip(count_fp, 0, 255).astype(np.uint8)
    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[:MACCS_DIM]

    mol_h = Chem.AddHs(mol)
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol_h.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    nS, nP, nF, nCl, nBr, nI = counts["S"], counts["P"], counts["F"], counts["Cl"], counts["Br"], counts["I"]
    dbe_val = nC - (nH + nF + nCl + nBr + nI) / 2.0 + nN / 2.0 + 1.0
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    desc20 = np.array([
        Descriptors.ExactMolWt(mol) / 1000.0, Descriptors.MolLogP(mol) / 10.0,
        Descriptors.TPSA(mol) / 200.0, rdMolDescriptors.CalcFractionCSP3(mol),
        rdMolDescriptors.CalcNumRings(mol) / 10.0, rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0,
        rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0, rdMolDescriptors.CalcNumHBD(mol) / 10.0,
        rdMolDescriptors.CalcNumHBA(mol) / 15.0, rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0,
        mol.GetNumHeavyAtoms() / 100.0, dbe_val / 20.0, nO / max(nC, 1), nN / max(nC, 1),
        1.0 if nN > 0 else 0.0, 1.0 if nS > 0 else 0.0, 1.0 if nP > 0 else 0.0,
        1.0 if nF > 0 else 0.0, 1.0 if nCl > 0 else 0.0, chiral_centers / 15.0,
    ], dtype=np.float32)
    md = np.concatenate([maccs, desc20]).astype(np.float32)
    np.nan_to_num(md, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    md_fp16 = md.astype(np.float16)

    elem_t = np.empty(ELEM_DIM, dtype=np.float32)
    elem_t[:10] = np.array([counts[el] for el in _ELEM_LIST], dtype=np.float32) / _ELEM_SCALES
    elem_t[10] = dbe_val / 20.0
    elem_b = np.array([
        1.0 if nN > 0 else 0.0, 1.0 if nS > 0 else 0.0, 1.0 if nP > 0 else 0.0,
        1.0 if nF > 0 else 0.0, 1.0 if nCl > 0 else 0.0, 1.0 if nBr > 0 else 0.0,
    ], dtype=np.float32)
    elem17 = np.concatenate([elem_t, elem_b]).astype(np.float16)
    return idx, (fp_u8, md_fp16, elem17)


class PreLNBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim, self.dropout = d_model, nhead, d_model // nhead, dropout
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, dim_feedforward)
        self.ff2 = nn.Linear(dim_feedforward, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, l, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.norm2(x))))))


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.norm(x))))))


class SpecGraphNet(nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, peak_layers: int = 6, fusion_layers: int = 2, mol_hidden: int = 1024, mol_blocks: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 7.0, 16)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 64, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = nn.LayerNorm(d_model)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = nn.LayerNorm(d_model)
        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(d_model, 256), nn.GELU())
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)
        self.mol_in = nn.Sequential(nn.Linear(MOL_FEAT_DIM, mol_hidden), nn.LayerNorm(mol_hidden), nn.GELU())
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_molecules(self, mol_feat: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)


def find_input(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    assert hits, f"Missing {name} under /kaggle/input"
    return Path(hits[0])


def main() -> None:
    t0 = time.time()
    out_dir = Path("/kaggle/working")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    sp_path = find_input("np_superpool_v1.parquet")
    ckpt_path = find_input("specgraphnet_v2_fold0.pt")
    cols = [
        "scorer_key", "smiles", "formula", "exact_mass", "is_np_core",
        "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite",
        "coconut_annotation_level", "is_multicomponent",
    ]
    df = pd.read_parquet(sp_path, columns=cols)
    df = df.loc[~df["is_multicomponent"].astype(bool)].sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    df["log1p_nsrc_notrain"] = np.log1p(
        df["in_coconut"].astype(np.int32)
        + df["in_lotus"].astype(np.int32)
        + df["in_chebi_lmsd"].astype(np.int32)
        + df["in_pubchemlite"].astype(np.int32)
    ).astype(np.float32)
    df["coconut_annotation_level"] = df["coconut_annotation_level"].fillna(0).astype(np.float32)
    df = df[[
        "scorer_key", "smiles", "formula", "exact_mass", "is_np_core", "log1p_nsrc_notrain",
        "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite", "coconut_annotation_level",
    ]]
    n_total = len(df)
    print(f"[pool-v2] Loaded {n_total} single-component molecules", flush=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SpecGraphNet().to(device)
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    model.eval()

    smiles_all = df["smiles"].astype(str).tolist()
    valid_global = np.zeros(n_total, dtype=bool)
    z_chunks: list[np.ndarray] = []
    fp_chunks: list[np.ndarray] = []
    el_chunks: list[np.ndarray] = []

    chunk_size = 50000
    workers = min(4, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=workers) as ex, torch.no_grad():
        for st in range(0, n_total, chunk_size):
            ed = min(st + chunk_size, n_total)
            sub_smi = smiles_all[st:ed]
            m = len(sub_smi)
            fp_u8 = np.zeros((m, FP_DIM), dtype=np.uint8)
            md_fp16 = np.zeros((m, MACCS_DIM + DESC_DIM), dtype=np.float16)
            el17 = np.zeros((m, ELEM_DIM + ELEM_BIN_DIM), dtype=np.float16)
            v_loc = np.zeros(m, dtype=bool)

            for idx, res in ex.map(_mol_worker, enumerate(sub_smi), chunksize=512):
                if res is None:
                    continue
                v_loc[idx] = True
                fp_u8[idx], md_fp16[idx], el17[idx] = res

            v_idx = np.flatnonzero(v_loc)
            valid_global[st + v_idx] = True
            fp_v = fp_u8[v_idx]
            md_v = md_fp16[v_idx]
            el_v = el17[v_idx]

            z_parts = []
            for bst in range(0, len(v_idx), 1024):
                bed = min(bst + 1024, len(v_idx))
                t_fp = torch.from_numpy(fp_v[bst:bed]).to(device)
                t_md = torch.from_numpy(md_v[bst:bed]).to(device)
                mfeat = torch.cat([torch.log1p(t_fp.float()), t_md.float()], dim=-1)
                with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad():
                    z = model.encode_molecules(mfeat)
                z_parts.append(z.cpu().numpy().astype(np.float16))

            z_chunks.append(np.concatenate(z_parts, axis=0))
            fp_chunks.append(np.packbits((fp_v > 0).astype(np.uint8), axis=-1))
            el_chunks.append(el_v)
            print(f"[pool-v2] Encoded {ed}/{n_total} ({time.time()-t0:.1f}s)", flush=True)

    pool_z = np.concatenate(z_chunks, axis=0)
    pool_fp = np.concatenate(fp_chunks, axis=0)
    pool_el = np.concatenate(el_chunks, axis=0)
    meta_df = df.loc[valid_global].reset_index(drop=True)

    assert len(meta_df) == len(pool_z) == len(pool_fp) == len(pool_el)
    assert not np.isnan(pool_z).any(), "NaNs in pool_z!"
    norms = np.linalg.norm(pool_z[:1000].astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2), f"Bad norms: {norms[:5]}"

    np.save(out_dir / "sgn_v2_pool_z_fp16.npy", pool_z)
    np.save(out_dir / "sgn_v2_pool_fp_packbits.npy", pool_fp)
    np.save(out_dir / "sgn_v2_pool_elem_fp16.npy", pool_el)
    meta_df.to_parquet(out_dir / "sgn_v2_pool_meta.parquet", index=False)

    total_gb = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file()) / 1e9
    print(f"[done] N={len(meta_df)}, total_gb={total_gb:.3f}, elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
