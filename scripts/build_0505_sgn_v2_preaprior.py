"""Build kaggle/submit-0505-sgn-v2-preaprior (Hướng A: Pre-APRIOR pure-spectral SGN-v2 TTA, lock>=2)."""

from __future__ import annotations

import ast
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "kaggle/submit-0505-nistclean"
SRC_NB = "enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"
OUT_DIR = ROOT / "kaggle/submit-0505-sgn-v2-preaprior"
OUT_NB = "casmi26-0505-sgn-v2-preaprior.ipynb"

NEW_ID = "nguynhucng/casmi26-0505-sgn-v2-preaprior"
NEW_TITLE = "CASMI26 0505 SGN v2 Pre-APRIOR"
ADD_DATASETS = ["nguynhucng/casmi26-specgraphnet-v2"]
ADD_KERNELS = ["nguynhucng/casmi26-specgraphnet-v2-pool-index"]

OVERLAY_CODE = r'''# ===== Pre-APRIOR Pure-Spectral SpecGraphNet-v2 TTA Overlay (ranks >=3, lock>=2, tail-only NP-Core fill) =====
import glob as _s2p_glob
import json as _s2p_json
import math as _s2p_math
import os as _s2p_os
import time as _s2p_time
import uuid as _s2p_uuid
from pathlib import Path as _S2pPath

import numpy as _s2p_np
import pandas as _s2p_pd
import torch as _s2p_torch
import torch.nn as _s2p_nn
import torch.nn.functional as _s2p_F

_S2P_ON = True
_S2P_CAP_S = 1800.0
_S2P_MAX_PEAKS = 128
_S2P_MAX_SPECTRA = 4
_S2P_TTA_CHUNKS = 4
_S2P_FP_DIM = 4096
_S2P_MACCS_DIM = 167
_S2P_DESC_DIM = 20
_S2P_MOL_FEAT_DIM = _S2P_FP_DIM + _S2P_MACCS_DIM + _S2P_DESC_DIM
_S2P_ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
_S2P_ADDUCT_ALIASES = {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+H-H2O]+": "[M-H2O+H]+"}
_S2P_ADDUCT_TO_ID = {a: i for i, a in enumerate(_S2P_ADDUCT_VOCAB)}
_S2P_ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310, "[M]+": -0.000548580, "[M]-": 0.000548580,
}

def _s2p_find(pattern: str) -> str:
    hits = sorted(_s2p_glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"Missing {pattern} under /kaggle/input"
    return hits[0]

def _s2p_adduct_id(adduct: str | None) -> int:
    if not adduct:
        return 0
    return _S2P_ADDUCT_TO_ID.get(_S2P_ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip()), 0)

def _s2p_neutral_mass(prec: float, adduct: str | None) -> float:
    if not adduct:
        return float("nan")
    d = _S2P_ADDUCT_DELTAS.get(_S2P_ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip()))
    return float(prec) - d if d is not None else float("nan")

def _s2p_parse_ce(val) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, _s2p_np.floating, _s2p_np.integer)):
        v = float(val)
        return v if _s2p_np.isfinite(v) and v > 0 else -1.0
    arr = _s2p_np.asarray(val, dtype=_s2p_np.float64).ravel()
    arr = arr[_s2p_np.isfinite(arr) & (arr > 0)]
    return float(_s2p_np.mean(arr)) if len(arr) > 0 else -1.0

def _s2p_featurize_spec(mzs, intensities, prec_mz: float, nm: float, adduct: str | None, ce_ev: float, pol: str):
    mz_arr = _s2p_np.asarray(mzs, dtype=_s2p_np.float32).ravel()
    it_arr = _s2p_np.asarray(intensities, dtype=_s2p_np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = _s2p_np.isfinite(mz_arr) & _s2p_np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    peaks_mz_it = _s2p_np.zeros((_S2P_MAX_PEAKS, 2), dtype=_s2p_np.float32)
    plen = min(n_peaks, _S2P_MAX_PEAKS)
    if plen > 0:
        if n_peaks > _S2P_MAX_PEAKS:
            top_i = _s2p_np.argpartition(it_arr, -_S2P_MAX_PEAKS)[-_S2P_MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_i], it_arr[top_i]
        ord_i = _s2p_np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[ord_i], it_arr[ord_i]
        mx = float(_s2p_np.max(it_arr))
        peaks_mz_it[:plen, 0] = mz_arr
        peaks_mz_it[:plen, 1] = _s2p_np.clip(it_arr / mx, 0.0, 1.0) if mx > 0 else 0.0
    ce_k = 1.0 if (_s2p_np.isfinite(ce_ev) and ce_ev > 0) else 0.0
    ce_v = float(_s2p_np.clip(ce_ev, 0.0, 200.0) / 100.0) if ce_k > 0 else 0.0
    pol_s = -1.0 if (str(pol).strip().lower().startswith("n") or str(adduct or "").endswith("-")) else 1.0
    meta = _s2p_np.array([nm / 1000.0, prec_mz / 1000.0, ce_v, ce_k, pol_s, _s2p_math.log1p(n_peaks) / 6.0], dtype=_s2p_np.float32)
    return peaks_mz_it, meta, _s2p_adduct_id(adduct), plen

def _s2p_expand_peaks(peaks_mz_it: _s2p_torch.Tensor, meta: _s2p_torch.Tensor, plen: _s2p_torch.Tensor) -> _s2p_torch.Tensor:
    mz, it = peaks_mz_it[..., 0].float(), peaks_mz_it[..., 1].float()
    prec = meta[..., 1:2].float() * 1000.0
    denom = _s2p_torch.clamp(prec, min=1.0)
    log101 = _s2p_math.log(101.0)
    out = _s2p_torch.stack([
        mz / 1000.0, _s2p_torch.sqrt(_s2p_torch.clamp(it, min=0.0)),
        _s2p_torch.log1p(100.0 * _s2p_torch.clamp(it, min=0.0)) / log101,
        (prec - mz) / 1000.0, mz / denom, it,
    ], dim=-1)
    pos = _s2p_torch.arange(_S2P_MAX_PEAKS, device=out.device).view(1, 1, _S2P_MAX_PEAKS)
    return _s2p_torch.where((pos < plen.unsqueeze(-1)).unsqueeze(-1), out, _s2p_torch.zeros_like(out))

class _S2pPreLNBlock(_s2p_nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, dim_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.norm1 = _s2p_nn.LayerNorm(d_model)
        self.qkv = _s2p_nn.Linear(d_model, 3 * d_model)
        self.out_proj = _s2p_nn.Linear(d_model, d_model)
        self.norm2 = _s2p_nn.LayerNorm(d_model)
        self.ff1 = _s2p_nn.Linear(d_model, dim_ff)
        self.ff2 = _s2p_nn.Linear(dim_ff, d_model)
        self.drop = _s2p_nn.Dropout(dropout)

    def forward(self, x: _s2p_torch.Tensor, attn_mask: _s2p_torch.Tensor | None = None) -> _s2p_torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = _s2p_F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(_s2p_F.gelu(self.ff1(self.norm2(x))))))

class _S2pResMLPBlock(_s2p_nn.Module):
    def __init__(self, dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = _s2p_nn.LayerNorm(dim)
        self.fc1 = _s2p_nn.Linear(dim, dim)
        self.fc2 = _s2p_nn.Linear(dim, dim)
        self.drop = _s2p_nn.Dropout(dropout)

    def forward(self, x: _s2p_torch.Tensor) -> _s2p_torch.Tensor:
        return x + self.drop(self.fc2(self.drop(_s2p_F.gelu(self.fc1(self.norm(x))))))

class _S2pModel(_s2p_nn.Module):
    def __init__(self) -> None:
        super().__init__()
        d_model = 512
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** _s2p_torch.linspace(-2.0, 7.0, 16)) * _s2p_math.pi, persistent=True)
        self.peak_in = _s2p_nn.Linear(6 + 64, d_model)
        self.meta_proj = _s2p_nn.Linear(6, d_model)
        self.adduct_emb = _s2p_nn.Embedding(len(_S2P_ADDUCT_VOCAB), d_model)
        self.cls_spec = _s2p_nn.Parameter(_s2p_torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = _s2p_nn.ModuleList([_S2pPreLNBlock() for _ in range(6)])
        self.peak_norm = _s2p_nn.LayerNorm(d_model)
        self.cls_mol = _s2p_nn.Parameter(_s2p_torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = _s2p_nn.ModuleList([_S2pPreLNBlock() for _ in range(2)])
        self.fusion_norm = _s2p_nn.LayerNorm(d_model)
        self.spec_proj = _s2p_nn.Linear(d_model, d_model)
        self.fp_head = _s2p_nn.Sequential(_s2p_nn.Linear(d_model, 1024), _s2p_nn.GELU(), _s2p_nn.Linear(1024, _S2P_FP_DIM))
        self.elem_trunk = _s2p_nn.Sequential(_s2p_nn.Linear(d_model, 256), _s2p_nn.GELU())
        self.elem_head = _s2p_nn.Linear(256, 11)
        self.elem_bin_head = _s2p_nn.Linear(256, 6)
        self.mol_in = _s2p_nn.Sequential(_s2p_nn.Linear(_S2P_MOL_FEAT_DIM, 1024), _s2p_nn.LayerNorm(1024), _s2p_nn.GELU())
        self.mol_blocks = _s2p_nn.ModuleList([_S2pResMLPBlock() for _ in range(3)])
        self.mol_out = _s2p_nn.Linear(1024, d_model)
        self.logit_scale = _s2p_nn.Parameter(_s2p_torch.tensor(_s2p_math.log(1.0 / 0.07), dtype=_s2p_torch.float32))

    @_s2p_torch.no_grad()
    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        mz_s, nl_s = peaks.view(bs, p, 6)[..., 0:1], peaks.view(bs, p, 6)[..., 3:4]
        ang_mz, ang_nl = mz_s * self.fourier_freqs, nl_s * self.fourier_freqs
        p_in = self.peak_in(_s2p_torch.cat([peaks.view(bs, p, 6), _s2p_torch.sin(ang_mz), _s2p_torch.cos(ang_mz), _s2p_torch.sin(ang_nl), _s2p_torch.cos(ang_nl)], dim=-1))
        cls_t = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, 6)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = _s2p_torch.cat([cls_t, p_in], dim=1)
        pos = _s2p_torch.arange(p, device=peaks.device).unsqueeze(0)
        tok_v = _s2p_torch.cat([_s2p_torch.ones((bs, 1), dtype=_s2p_torch.bool, device=peaks.device), pos < peak_len.view(bs).unsqueeze(1)], dim=1)
        amask = _s2p_torch.where(tok_v, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=amask)
        h_s = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = _s2p_torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_s], dim=1)
        fv = _s2p_torch.cat([_s2p_torch.ones((b, 1), dtype=_s2p_torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        fm = _s2p_torch.where(fv, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fm)
        h_m = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_m)
        return {
            "z_spec": _s2p_F.normalize(self.spec_proj(h_m.float()), dim=-1),
            "fp_logits": self.fp_head(h_m), "elem_pred": self.elem_head(eh), "elem_bin_logits": self.elem_bin_head(eh),
        }

    @_s2p_torch.no_grad()
    def encode_molecules(self, mol_feat):
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return _s2p_F.normalize(self.mol_out(h).float(), dim=-1)

def _s2p_run(work_dir: str, test_path: str, apply_to_sub: bool, cap_s: float = _S2P_CAP_S) -> dict:
    t0 = _s2p_time.monotonic()
    audit: dict = {"status": "init", "apply_to_sub": apply_to_sub}
    work = _S2pPath(work_dir)
    sub_path = work / "submission.csv"
    parent_bytes = sub_path.read_bytes() if (apply_to_sub and sub_path.is_file()) else None

    try:
        from rdkit import Chem as _S2pChem, RDLogger as _S2pRDLogger
        from rdkit.Chem import Descriptors as _S2pDesc, MACCSkeys as _S2pMACCS, rdMolDescriptors as _S2pRDMD
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator as _S2pGetMorgan
        _S2pRDLogger.DisableLog("rdApp.*")
        _mgen = _S2pGetMorgan(radius=2, fpSize=_S2P_FP_DIM)
        _elem_list = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
        _elem_scales = _s2p_np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=_s2p_np.float32)

        ckpt_p = _s2p_find("specgraphnet_v2_fold0.pt")
        pm_p = _s2p_find("sgn_v2_pool_meta.parquet")
        pz_p = _s2p_find("sgn_v2_pool_z_fp16.npy")
        pf_p = _s2p_find("sgn_v2_pool_fp_packbits.npy")
        pe_p = _s2p_find("sgn_v2_pool_elem_fp16.npy")

        device = _s2p_torch.device("cuda:0" if _s2p_torch.cuda.is_available() else "cpu")
        ckpt = _s2p_torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model = _S2pModel().to(device)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        model.eval()

        pool_meta = _s2p_pd.read_parquet(pm_p, columns=["scorer_key", "smiles", "exact_mass", "is_np_core"])
        pool_keys = pool_meta["scorer_key"].astype(str).to_numpy()
        pool_smiles = pool_meta["smiles"].astype(str).to_numpy()
        pool_masses = pool_meta["exact_mass"].to_numpy(dtype=_s2p_np.float64)
        pool_npcore = pool_meta["is_np_core"].to_numpy(dtype=_s2p_np.int8) == 1
        key_to_pidx = {k: i for i, k in enumerate(pool_keys)}
        del pool_meta

        pool_z = _s2p_np.load(pz_p, mmap_mode="r")
        pool_fp = _s2p_np.load(pf_p, mmap_mode="r")
        pool_el = _s2p_np.load(pe_p, mmap_mode="r")

        test_df = _s2p_pd.read_parquet(
            test_path,
            columns=["molecule_id", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        )
        mol_groups = test_df.groupby(test_df["molecule_id"].astype(str), sort=False)

        if apply_to_sub:
            sub_df = _s2p_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
            ev_df = _s2p_pd.read_parquet(work / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
            lib_max_map = {str(m): float(v) for m, v in ev_df.groupby(ev_df["molecule_id"].astype(str))["library_max"].max().items()}
            target_mids = sub_df["molecule_id"].astype(str).tolist()
        else:
            target_mids = list(mol_groups.groups.keys())[:20]
            lib_max_map = {m: 0.0 for m in target_mids}

        n_m = len(target_mids)
        q_obs_mass = _s2p_np.zeros(n_m, dtype=_s2p_np.float64)
        has_spec = _s2p_np.zeros(n_m, dtype=bool)
        z_sum = _s2p_np.zeros((n_m, 512), dtype=_s2p_np.float32)
        fp_sum = _s2p_np.zeros((n_m, 4096), dtype=_s2p_np.float32)
        el_sum = _s2p_np.zeros((n_m, 11), dtype=_s2p_np.float32)
        eb_sum = _s2p_np.zeros((n_m, 6), dtype=_s2p_np.float32)
        q_cnt = _s2p_np.zeros(n_m, dtype=_s2p_np.float32)

        chunks = [
            (
                _s2p_np.zeros((n_m, _S2P_MAX_SPECTRA, _S2P_MAX_PEAKS, 2), dtype=_s2p_np.float32),
                _s2p_np.zeros((n_m, _S2P_MAX_SPECTRA, 6), dtype=_s2p_np.float32),
                _s2p_np.zeros((n_m, _S2P_MAX_SPECTRA), dtype=_s2p_np.int64),
                _s2p_np.zeros((n_m, _S2P_MAX_SPECTRA), dtype=_s2p_np.int64),
                _s2p_np.zeros((n_m, _S2P_MAX_SPECTRA), dtype=bool),
            )
            for _ in range(_S2P_TTA_CHUNKS)
        ]

        for mi, mid in enumerate(target_mids):
            if mid not in mol_groups.groups:
                continue
            grp = mol_groups.get_group(mid)
            nms = [_s2p_neutral_mass(float(p), str(a)) for p, a in zip(grp["precursor_mz"], grp["adduct"])]
            nms = [x for x in nms if _s2p_np.isfinite(x) and x > 0]
            if not nms:
                continue
            obs_m = float(_s2p_np.median(nms))
            q_obs_mass[mi] = obs_m
            has_spec[mi] = True

            all_idx = grp.index.tolist()
            pos_i = grp.index[grp["ionization_mode"].astype(str).str.lower().str.startswith("p")].tolist()
            neg_i = grp.index[grp["ionization_mode"].astype(str).str.lower().str.startswith("n")].tolist()
            c0 = []
            if pos_i and neg_i:
                c0.extend([pos_i[0], neg_i[0]])
                for r_i in all_idx:
                    if r_i not in c0 and len(c0) < _S2P_MAX_SPECTRA:
                        c0.append(r_i)
            else:
                c0 = all_idx[:_S2P_MAX_SPECTRA]
            c_lists = [c0]
            if len(all_idx) > _S2P_MAX_SPECTRA:
                c0_set = set(c0)
                rem = [r_i for r_i in all_idx if r_i not in c0_set]
                for ci in range(1, _S2P_TTA_CHUNKS):
                    sub_r = rem[(ci - 1) * _S2P_MAX_SPECTRA : ci * _S2P_MAX_SPECTRA]
                    if sub_r:
                        c_lists.append(sub_r)
            for ci, clist in enumerate(c_lists):
                for si, r_i in enumerate(clist):
                    row = grp.loc[r_i]
                    pm, mt, aid, pl = _s2p_featurize_spec(
                        row["ms2_mzs"], row["ms2_normalized_intensities"],
                        float(row["precursor_mz"]), obs_m, str(row["adduct"]),
                        _s2p_parse_ce(row["collision_energy_ev"]), str(row["ionization_mode"]),
                    )
                    chunks[ci][0][mi, si], chunks[ci][1][mi, si], chunks[ci][2][mi, si], chunks[ci][3][mi, si], chunks[ci][4][mi, si] = pm, mt, aid, pl, True

        for q_mz_it, q_meta, q_add, q_plen, q_sv in chunks:
            idx = _s2p_np.flatnonzero(q_sv.any(axis=1))
            for st in range(0, len(idx), 128):
                sl = idx[st : st + 128]
                t_mz_it = _s2p_torch.from_numpy(q_mz_it[sl]).to(device)
                t_meta = _s2p_torch.from_numpy(q_meta[sl]).to(device)
                t_plen = _s2p_torch.from_numpy(q_plen[sl]).to(device)
                t_p = _s2p_expand_peaks(t_mz_it, t_meta, t_plen)
                with _s2p_torch.autocast("cuda", dtype=_s2p_torch.float16) if device.type == "cuda" else _s2p_torch.no_grad():
                    out = model.encode_spectra(t_p, t_meta, _s2p_torch.from_numpy(q_add[sl]).to(device), t_plen, _s2p_torch.from_numpy(q_sv[sl]).to(device))
                z_sum[sl] += out["z_spec"].cpu().numpy()
                fp_sum[sl] += _s2p_torch.sigmoid(out["fp_logits"].float()).cpu().numpy()
                el_sum[sl] += out["elem_pred"].float().cpu().numpy()
                eb_sum[sl] += _s2p_torch.sigmoid(out["elem_bin_logits"].float()).cpu().numpy()
                q_cnt[sl] += 1.0
        del chunks
        q_cnt = _s2p_np.maximum(q_cnt, 1.0)[:, None]
        z_spec = z_sum / q_cnt
        z_spec = z_spec / _s2p_np.maximum(_s2p_np.linalg.norm(z_spec, axis=1, keepdims=True), 1e-8)
        fp_prob, elem_p, elem_b = fp_sum / q_cnt, el_sum / q_cnt, eb_sum / q_cnt

        otf_cache: dict[str, tuple[_s2p_np.ndarray, _s2p_np.ndarray, _s2p_np.ndarray]] = {}

        def _score_otf_batch(smi_list: list[str]) -> None:
            todo = [s for s in smi_list if s not in otf_cache]
            if not todo:
                return
            smi_ok, fp_l, md_l, el_l = [], [], [], []
            for s in todo:
                mol = _S2pChem.MolFromSmiles(s)
                if mol is None:
                    continue
                cfp = _mgen.GetCountFingerprintAsNumPy(mol)
                fp_u8 = _s2p_np.clip(cfp, 0, 255).astype(_s2p_np.uint8)
                maccs = _s2p_np.asarray(_S2pMACCS.GenMACCSKeys(mol), dtype=_s2p_np.float32)[:_S2P_MACCS_DIM]
                mh = _S2pChem.AddHs(mol)
                cts = {el: 0 for el in _elem_list}
                for at in mh.GetAtoms():
                    if at.GetSymbol() in cts:
                        cts[at.GetSymbol()] += 1
                nC, nH, nO, nN = cts["C"], cts["H"], cts["O"], cts["N"]
                nS, nP, nF, nCl, nBr, nI = cts["S"], cts["P"], cts["F"], cts["Cl"], cts["Br"], cts["I"]
                dbe_v = nC - (nH + nF + nCl + nBr + nI) / 2.0 + nN / 2.0 + 1.0
                mw = _S2pDesc.ExactMolWt(mol)
                d20 = _s2p_np.array([
                    mw / 1000.0, _S2pDesc.MolLogP(mol) / 10.0, _S2pDesc.TPSA(mol) / 200.0,
                    _S2pRDMD.CalcFractionCSP3(mol), _S2pRDMD.CalcNumRings(mol) / 10.0,
                    _S2pRDMD.CalcNumAromaticRings(mol) / 6.0, _S2pRDMD.CalcNumAliphaticRings(mol) / 6.0,
                    _S2pRDMD.CalcNumHBD(mol) / 10.0, _S2pRDMD.CalcNumHBA(mol) / 15.0,
                    _S2pRDMD.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0,
                    dbe_v / 20.0, nO / max(nC, 1), nN / max(nC, 1),
                    float(nN > 0), float(nS > 0), float(nP > 0), float(nF > 0), float(nCl > 0),
                    len(_S2pChem.FindMolChiralCenters(mol, includeUnassigned=True)) / 15.0,
                ], dtype=_s2p_np.float32)
                md = _s2p_np.nan_to_num(_s2p_np.concatenate([maccs, d20]), nan=0.0).astype(_s2p_np.float16)
                et = _s2p_np.empty(11, dtype=_s2p_np.float32)
                et[:10] = _s2p_np.array([cts[el] for el in _elem_list], dtype=_s2p_np.float32) / _elem_scales
                et[10] = dbe_v / 20.0
                eb = _s2p_np.array([float(nN > 0), float(nS > 0), float(nP > 0), float(nF > 0), float(nCl > 0), float(nBr > 0)], dtype=_s2p_np.float32)
                smi_ok.append(s); fp_l.append(fp_u8); md_l.append(md); el_l.append(_s2p_np.concatenate([et, eb]))
            if smi_ok:
                fp_arr, md_arr = _s2p_np.stack(fp_l), _s2p_np.stack(md_l)
                for b_s in range(0, len(smi_ok), 256):
                    b_e = min(b_s + 256, len(smi_ok))
                    mf = _s2p_torch.cat([
                        _s2p_torch.log1p(_s2p_torch.from_numpy(fp_arr[b_s:b_e]).to(device).float()),
                        _s2p_torch.from_numpy(md_arr[b_s:b_e]).to(device).float(),
                    ], dim=-1)
                    with _s2p_torch.autocast("cuda", dtype=_s2p_torch.float16) if device.type == "cuda" else _s2p_torch.no_grad():
                        zm = model.encode_molecules(mf).cpu().numpy()
                    for j in range(b_e - b_s):
                        idx_g = b_s + j
                        otf_cache[smi_ok[idx_g]] = (zm[j], (fp_arr[idx_g] > 0).astype(_s2p_np.float32), el_l[idx_g])

        def _ik14(smi: str) -> str:
            mol = _S2pChem.MolFromSmiles(smi)
            return _S2pChem.MolToInchiKey(mol)[:14] if mol is not None else smi

        def _pure_spectral(mi: int, cur_list: list[str]):
            qm = q_obs_mass[mi]
            tol = qm * 15e-6
            lo = int(_s2p_np.searchsorted(pool_masses, qm - tol, side="left"))
            hi = int(_s2p_np.searchsorted(pool_masses, qm + tol, side="right"))
            win_idxs = _s2p_np.arange(lo, hi, dtype=_s2p_np.int64)
            if len(win_idxs) > 0:
                win_idxs = win_idxs[pool_npcore[win_idxs]]
            if len(win_idxs) > 25:
                w_cos = pool_z[win_idxs].astype(_s2p_np.float32) @ z_spec[mi]
                top25 = _s2p_np.argpartition(w_cos, -25)[-25:]
                win_idxs = win_idxs[top25]

            cur_iks = [_ik14(s) for s in cur_list]
            miss = [s for s, ik in zip(cur_list, cur_iks) if ik not in key_to_pidx]
            if miss:
                _score_otf_batch(miss)

            seen_u: set[str] = set()
            u_cos, u_fp, u_el = [], [], []
            cur_pos: list[int] = []
            pool_items: list[tuple[int, int]] = []

            def _add_p(pi: int) -> int:
                sc_c = float(pool_z[pi].astype(_s2p_np.float32) @ z_spec[mi])
                fp_v = _s2p_np.unpackbits(pool_fp[pi]).astype(_s2p_np.float32)
                iw = float(fp_v @ fp_prob[mi])
                sc_f = iw / (float(fp_v.sum()) + float(fp_prob[mi].sum()) - iw + 1e-6)
                el_v = pool_el[pi].astype(_s2p_np.float32)
                sc_e = float(-_s2p_np.mean(_s2p_np.abs(el_v[:11] - elem_p[mi])) - 0.5 * _s2p_np.mean(_s2p_np.abs(el_v[11:] - elem_b[mi])))
                u_cos.append(sc_c); u_fp.append(sc_f); u_el.append(sc_e)
                return len(u_cos) - 1

            for s, ik in zip(cur_list, cur_iks):
                if ik in seen_u:
                    cur_pos.append(-1)
                    continue
                seen_u.add(ik)
                if ik in key_to_pidx:
                    cur_pos.append(_add_p(key_to_pidx[ik]))
                elif s in otf_cache:
                    zm, fp_v, el_v = otf_cache[s]
                    sc_c = float(zm @ z_spec[mi])
                    iw = float(fp_v @ fp_prob[mi])
                    sc_f = iw / (float(fp_v.sum()) + float(fp_prob[mi].sum()) - iw + 1e-6)
                    sc_e = float(-_s2p_np.mean(_s2p_np.abs(el_v[:11] - elem_p[mi])) - 0.5 * _s2p_np.mean(_s2p_np.abs(el_v[11:] - elem_b[mi])))
                    u_cos.append(sc_c); u_fp.append(sc_f); u_el.append(sc_e)
                    cur_pos.append(len(u_cos) - 1)
                else:
                    cur_pos.append(-1)

            for pi_np in win_idxs:
                pi = int(pi_np)
                pk = pool_keys[pi]
                if pk in seen_u:
                    continue
                seen_u.add(pk)
                pool_items.append((_add_p(pi), pi))

            if len(u_cos) < 2:
                return _s2p_np.zeros(len(u_cos), dtype=_s2p_np.float32), cur_pos, pool_items, cur_iks

            def _zn(arr):
                a = _s2p_np.asarray(arr, dtype=_s2p_np.float32)
                return (a - a.mean()) / max(float(a.std()), 1e-6)

            s_raw = _zn(u_cos) + 0.35 * _zn(u_fp) + 0.15 * _zn(u_el)
            s_z = _zn(s_raw)
            return s_z, cur_pos, pool_items, cur_iks

        if not apply_to_sub:
            n_win_hits = 0
            for mi in range(n_m):
                if not has_spec[mi]:
                    continue
                sz, _, p_items, _ = _pure_spectral(mi, [])
                if len(p_items) > 0 and len(sz) > 0:
                    n_win_hits += 1
            audit.update(status="dry_run_ok", n_mols=n_m, n_win_hits=n_win_hits, elapsed_s=round(_s2p_time.monotonic() - t0, 1))
            return audit

        counts = {"total": n_m, "changed": 0, "c1_locked3": 0, "c2_locked2": 0, "tail_injected": 0}
        new_smiles_col = []
        for mi, mid in enumerate(target_mids):
            cur_list = [s for s in sub_df.loc[mi, "smiles"].split(";") if s][:25]
            if (not has_spec[mi]) or len(cur_list) < 3 or (_s2p_time.monotonic() - t0 > cap_s):
                new_smiles_col.append(";".join(cur_list))
                continue

            sz, cur_pos, pool_items, cur_iks = _pure_spectral(mi, cur_list)
            lib_m = lib_max_map.get(mid, 0.0)
            if lib_m >= 0.75:
                lock_n, gamma, w_sgn = 3, 1.8, 0.25
                counts["c1_locked3"] += 1
            else:
                lock_n, gamma, w_sgn = 2, 1.5, 0.35
                counts["c2_locked2"] += 1
            lock_n = min(lock_n, len(cur_list))

            locked = cur_list[:lock_n]
            seen_ik = set(cur_iks[:lock_n])
            cands = []
            for r_idx in range(lock_n, len(cur_list)):
                s, ik, ui = cur_list[r_idx], cur_iks[r_idx], cur_pos[r_idx]
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                z_v = float(_s2p_np.clip(sz[ui], -2.5, 2.5)) if (ui >= 0 and len(sz) > ui) else -1.0
                cands.append((-gamma * _s2p_math.log(r_idx + 1) + w_sgn * z_v, -r_idx, s, False))

            if pool_items:
                p_sorted = sorted(pool_items, key=lambda t: float(sz[t[0]]), reverse=True)[:5]
                for p_rank, (ui, pi) in enumerate(p_sorted):
                    pk = pool_keys[pi]
                    if pk in seen_ik or float(sz[ui]) <= 0.5:
                        continue
                    seen_ik.add(pk)
                    z_v = float(_s2p_np.clip(sz[ui], -2.5, 2.5))
                    cands.append((-gamma * _s2p_math.log(16 + p_rank) + w_sgn * z_v, -(100 + p_rank), pool_smiles[pi], True))

            cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
            final_list = locked + [t[2] for t in cands[: max(0, 25 - lock_n)]]
            assert final_list[:lock_n] == cur_list[:lock_n], "Lock invariant violated!"
            if final_list != cur_list:
                counts["changed"] += 1
                counts["tail_injected"] += sum(1 for t in cands[: max(0, 25 - lock_n)] if t[3])
            new_smiles_col.append(";".join(final_list[:25]))

        sub_df["smiles"] = new_smiles_col
        tmp = sub_path.with_name("submission.csv.s2p_" + _s2p_uuid.uuid4().hex)
        sub_df.to_csv(tmp, index=False)
        _s2p_os.replace(tmp, sub_path)
        audit.update(status="applied", counts=counts, elapsed_s=round(_s2p_time.monotonic() - t0, 1))
    except Exception as exc:
        if parent_bytes is not None:
            sub_path.write_bytes(parent_bytes)
        audit.update(status="failed_closed", exception=repr(exc)[:400], elapsed_s=round(_s2p_time.monotonic() - t0, 1))

    try:
        (work / "sgn_v2_pre_audit.json").write_text(_s2p_json.dumps(audit, indent=2, default=str))
    except Exception:
        pass
    return audit

if "ROOT" in globals() and _S2P_ON:
    _s2p_left = 8.7 * 3600 - (_s2p_time.time() - float(globals().get("NB_T0", _s2p_time.time())))
    _s2p_test = str(COMP / "test.parquet") if "COMP" in globals() else _s2p_find("test.parquet")
    if bool(globals().get("PIPELINE_DONE")):
        if _s2p_left < 600:
            print(f"[sgn-v2-pre] skipped: session time guard ({_s2p_left:.0f}s left)", flush=True)
        else:
            _s2p_audit = _s2p_run(str(ROOT), _s2p_test, apply_to_sub=True, cap_s=min(_S2P_CAP_S, _s2p_left - 300))
            print("[sgn-v2-pre]", _s2p_json.dumps(_s2p_audit), flush=True)
    else:
        _s2p_audit = _s2p_run(str(ROOT), _s2p_test, apply_to_sub=False)
        print("[sgn-v2-pre] commit dry run ok:" if _s2p_audit.get("status") == "dry_run_ok" else "[sgn-v2-pre] commit dry run FAILED:", _s2p_json.dumps(_s2p_audit), flush=True)
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((SRC_DIR / SRC_NB).read_text(encoding="utf-8"))
    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    insert_idx = -1
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if "fr3to25_audit.json" in src:
            insert_idx = i + 1
            break
    assert insert_idx > 0, "Could not locate FR 3-25 cell in 0.505 notebook"

    ast.parse(OVERLAY_CODE)
    new_md = {"cell_type": "markdown", "metadata": {}, "source": ["## Pre-APRIOR Pure-Spectral SpecGraphNet-v2 (lock>=2)\n"]}
    new_code = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in OVERLAY_CODE.splitlines()]}
    nb["cells"].insert(insert_idx, new_code)
    nb["cells"].insert(insert_idx, new_md)

    for c in nb["cells"]:
        if c.get("cell_type") == "markdown":
            first_line = next((l for l in c.get("source", []) if l.strip()), "# Section\n")
            c["source"] = [first_line if first_line.endswith("\n") else first_line + "\n"]
        elif c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            src = "".join(c.get("source", []))
            if src.strip():
                ast.parse(src)

    out_nb_p = OUT_DIR / OUT_NB
    out_nb_p.write_text(json.dumps(nb, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    meta["id"] = NEW_ID
    meta["title"] = NEW_TITLE
    meta["code_file"] = OUT_NB
    ds = list(meta.get("dataset_sources", []))
    for d in ADD_DATASETS:
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    ks = list(meta.get("kernel_sources", []))
    for k in ADD_KERNELS:
        if k not in ks:
            ks.append(k)
    meta["kernel_sources"] = ks
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    sz = out_nb_p.stat().st_size
    assert sz < 1_048_576, f"Notebook too large: {sz} bytes"
    print(f"[build] Built {out_nb_p} ({sz} bytes, inserted after cell {insert_idx - 1}, total cells={len(nb['cells'])})")


if __name__ == "__main__":
    main()
