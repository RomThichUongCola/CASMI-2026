"""Build kaggle/submit-0505-specgraphnet-v2 from kaggle/submit-0505-nistclean.

Inserts a self-contained, fail-closed SpecGraphNet-v2 + Multi-subset TTA + 5-fold LGBMRanker
(±15ppm) overlay right AFTER Cell 44 (E180X 1.1), with strict Rank-1 locking (lock_n >= 1),
fair OTF prior imputation, and zero in_train_np leakage.
"""

from __future__ import annotations

import ast
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "kaggle/submit-0505-nistclean"
SRC_NB = "enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"
OUT_DIR = ROOT / "kaggle/submit-0505-specgraphnet-v2"
OUT_NB = "casmi26-0505-sgn-v2.ipynb"

NEW_ID = "nguynhucng/casmi26-0505-sgn-v2"
NEW_TITLE = "CASMI26 0505 SGN v2"
ADD_DATASETS = ["nguynhucng/casmi26-specgraphnet-v2"]
ADD_KERNELS = ["nguynhucng/casmi26-specgraphnet-v2-pool-index"]

OVERLAY_CODE = r'''# ===== SpecGraphNet-v2 + TTA + 5-fold LGBMRanker Overlay (post-E180X, Rank-1 locked, zero in_train_np) =====
import glob as _sgn2_glob
import json as _sgn2_json
import math as _sgn2_math
import os as _sgn2_os
import time as _sgn2_time
import uuid as _sgn2_uuid
from pathlib import Path as _Sgn2Path

import lightgbm as _sgn2_lgb
import numpy as _sgn2_np
import pandas as _sgn2_pd
import torch as _sgn2_torch
import torch.nn as _sgn2_nn
import torch.nn.functional as _sgn2_F

_SGN2_ON = True
_SGN2_CAP_S = 1800.0
_SGN2_MAX_PEAKS = 128
_SGN2_MAX_SPECTRA = 4
_SGN2_TTA_CHUNKS = 4
_SGN2_FP_DIM = 4096
_SGN2_MACCS_DIM = 167
_SGN2_DESC_DIM = 20
_SGN2_MOL_FEAT_DIM = _SGN2_FP_DIM + _SGN2_MACCS_DIM + _SGN2_DESC_DIM
_SGN2_ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
_SGN2_ADDUCT_ALIASES = {"[M+HCOO]-": "[M+CH2O2-H]-", "[M+FA-H]-": "[M+CH2O2-H]-", "[M+H-H2O]+": "[M-H2O+H]+"}
_SGN2_ADDUCT_TO_ID = {a: i for i, a in enumerate(_SGN2_ADDUCT_VOCAB)}
_SGN2_ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310, "[M]+": -0.000548580, "[M]-": 0.000548580,
}

def _sgn2_find(pattern: str) -> str:
    hits = sorted(_sgn2_glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"Missing {pattern} under /kaggle/input"
    return hits[0]

def _sgn2_adduct_id(adduct: str | None) -> int:
    if not adduct:
        return 0
    return _SGN2_ADDUCT_TO_ID.get(_SGN2_ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip()), 0)

def _sgn2_neutral_mass(prec: float, adduct: str | None) -> float:
    if not adduct:
        return float("nan")
    d = _SGN2_ADDUCT_DELTAS.get(_SGN2_ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip()))
    return float(prec) - d if d is not None else float("nan")

def _sgn2_parse_ce(val) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, _sgn2_np.floating, _sgn2_np.integer)):
        v = float(val)
        return v if _sgn2_np.isfinite(v) and v > 0 else -1.0
    arr = _sgn2_np.asarray(val, dtype=_sgn2_np.float64).ravel()
    arr = arr[_sgn2_np.isfinite(arr) & (arr > 0)]
    return float(_sgn2_np.mean(arr)) if len(arr) > 0 else -1.0

def _sgn2_featurize_spec(mzs, intensities, prec_mz: float, nm: float, adduct: str | None, ce_ev: float, pol: str):
    mz_arr = _sgn2_np.asarray(mzs, dtype=_sgn2_np.float32).ravel()
    it_arr = _sgn2_np.asarray(intensities, dtype=_sgn2_np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = _sgn2_np.isfinite(mz_arr) & _sgn2_np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    peaks_mz_it = _sgn2_np.zeros((_SGN2_MAX_PEAKS, 2), dtype=_sgn2_np.float32)
    plen = min(n_peaks, _SGN2_MAX_PEAKS)
    if plen > 0:
        if n_peaks > _SGN2_MAX_PEAKS:
            top_i = _sgn2_np.argpartition(it_arr, -_SGN2_MAX_PEAKS)[-_SGN2_MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_i], it_arr[top_i]
        ord_i = _sgn2_np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[ord_i], it_arr[ord_i]
        mx = float(_sgn2_np.max(it_arr))
        peaks_mz_it[:plen, 0] = mz_arr
        peaks_mz_it[:plen, 1] = _sgn2_np.clip(it_arr / mx, 0.0, 1.0) if mx > 0 else 0.0
    ce_k = 1.0 if (_sgn2_np.isfinite(ce_ev) and ce_ev > 0) else 0.0
    ce_v = float(_sgn2_np.clip(ce_ev, 0.0, 200.0) / 100.0) if ce_k > 0 else 0.0
    pol_s = -1.0 if (str(pol).strip().lower().startswith("n") or str(adduct or "").endswith("-")) else 1.0
    meta = _sgn2_np.array([nm / 1000.0, prec_mz / 1000.0, ce_v, ce_k, pol_s, _sgn2_math.log1p(n_peaks) / 6.0], dtype=_sgn2_np.float32)
    return peaks_mz_it, meta, _sgn2_adduct_id(adduct), plen

def _sgn2_expand_peaks(peaks_mz_it: _sgn2_torch.Tensor, meta: _sgn2_torch.Tensor, plen: _sgn2_torch.Tensor) -> _sgn2_torch.Tensor:
    mz, it = peaks_mz_it[..., 0].float(), peaks_mz_it[..., 1].float()
    prec = meta[..., 1:2].float() * 1000.0
    denom = _sgn2_torch.clamp(prec, min=1.0)
    log101 = _sgn2_math.log(101.0)
    out = _sgn2_torch.stack([
        mz / 1000.0, _sgn2_torch.sqrt(_sgn2_torch.clamp(it, min=0.0)),
        _sgn2_torch.log1p(100.0 * _sgn2_torch.clamp(it, min=0.0)) / log101,
        (prec - mz) / 1000.0, mz / denom, it,
    ], dim=-1)
    pos = _sgn2_torch.arange(_SGN2_MAX_PEAKS, device=out.device).view(1, 1, _SGN2_MAX_PEAKS)
    return _sgn2_torch.where((pos < plen.unsqueeze(-1)).unsqueeze(-1), out, _sgn2_torch.zeros_like(out))

class _Sgn2PreLNBlock(_sgn2_nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, dim_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.norm1 = _sgn2_nn.LayerNorm(d_model)
        self.qkv = _sgn2_nn.Linear(d_model, 3 * d_model)
        self.out_proj = _sgn2_nn.Linear(d_model, d_model)
        self.norm2 = _sgn2_nn.LayerNorm(d_model)
        self.ff1 = _sgn2_nn.Linear(d_model, dim_ff)
        self.ff2 = _sgn2_nn.Linear(dim_ff, d_model)
        self.drop = _sgn2_nn.Dropout(dropout)

    def forward(self, x: _sgn2_torch.Tensor, attn_mask: _sgn2_torch.Tensor | None = None) -> _sgn2_torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = _sgn2_F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(_sgn2_F.gelu(self.ff1(self.norm2(x))))))

class _Sgn2ResMLPBlock(_sgn2_nn.Module):
    def __init__(self, dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = _sgn2_nn.LayerNorm(dim)
        self.fc1 = _sgn2_nn.Linear(dim, dim)
        self.fc2 = _sgn2_nn.Linear(dim, dim)
        self.drop = _sgn2_nn.Dropout(dropout)

    def forward(self, x: _sgn2_torch.Tensor) -> _sgn2_torch.Tensor:
        return x + self.drop(self.fc2(self.drop(_sgn2_F.gelu(self.fc1(self.norm(x))))))

class _Sgn2Model(_sgn2_nn.Module):
    def __init__(self) -> None:
        super().__init__()
        d_model = 512
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** _sgn2_torch.linspace(-2.0, 7.0, 16)) * _sgn2_math.pi, persistent=True)
        self.peak_in = _sgn2_nn.Linear(6 + 64, d_model)
        self.meta_proj = _sgn2_nn.Linear(6, d_model)
        self.adduct_emb = _sgn2_nn.Embedding(len(_SGN2_ADDUCT_VOCAB), d_model)
        self.cls_spec = _sgn2_nn.Parameter(_sgn2_torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = _sgn2_nn.ModuleList([_Sgn2PreLNBlock() for _ in range(6)])
        self.peak_norm = _sgn2_nn.LayerNorm(d_model)
        self.cls_mol = _sgn2_nn.Parameter(_sgn2_torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = _sgn2_nn.ModuleList([_Sgn2PreLNBlock() for _ in range(2)])
        self.fusion_norm = _sgn2_nn.LayerNorm(d_model)
        self.spec_proj = _sgn2_nn.Linear(d_model, d_model)
        self.fp_head = _sgn2_nn.Sequential(_sgn2_nn.Linear(d_model, 1024), _sgn2_nn.GELU(), _sgn2_nn.Linear(1024, _SGN2_FP_DIM))
        self.elem_trunk = _sgn2_nn.Sequential(_sgn2_nn.Linear(d_model, 256), _sgn2_nn.GELU())
        self.elem_head = _sgn2_nn.Linear(256, 11)
        self.elem_bin_head = _sgn2_nn.Linear(256, 6)
        self.mol_in = _sgn2_nn.Sequential(_sgn2_nn.Linear(_SGN2_MOL_FEAT_DIM, 1024), _sgn2_nn.LayerNorm(1024), _sgn2_nn.GELU())
        self.mol_blocks = _sgn2_nn.ModuleList([_Sgn2ResMLPBlock() for _ in range(3)])
        self.mol_out = _sgn2_nn.Linear(1024, d_model)
        self.logit_scale = _sgn2_nn.Parameter(_sgn2_torch.tensor(_sgn2_math.log(1.0 / 0.07), dtype=_sgn2_torch.float32))

    @_sgn2_torch.no_grad()
    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        mz_s, nl_s = peaks.view(bs, p, 6)[..., 0:1], peaks.view(bs, p, 6)[..., 3:4]
        ang_mz, ang_nl = mz_s * self.fourier_freqs, nl_s * self.fourier_freqs
        p_in = self.peak_in(_sgn2_torch.cat([peaks.view(bs, p, 6), _sgn2_torch.sin(ang_mz), _sgn2_torch.cos(ang_mz), _sgn2_torch.sin(ang_nl), _sgn2_torch.cos(ang_nl)], dim=-1))
        cls_t = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, 6)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = _sgn2_torch.cat([cls_t, p_in], dim=1)
        pos = _sgn2_torch.arange(p, device=peaks.device).unsqueeze(0)
        tok_v = _sgn2_torch.cat([_sgn2_torch.ones((bs, 1), dtype=_sgn2_torch.bool, device=peaks.device), pos < peak_len.view(bs).unsqueeze(1)], dim=1)
        amask = _sgn2_torch.where(tok_v, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=amask)
        h_s = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = _sgn2_torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_s], dim=1)
        fv = _sgn2_torch.cat([_sgn2_torch.ones((b, 1), dtype=_sgn2_torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        fm = _sgn2_torch.where(fv, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fm)
        h_m = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_m)
        return {
            "z_spec": _sgn2_F.normalize(self.spec_proj(h_m.float()), dim=-1),
            "fp_logits": self.fp_head(h_m), "elem_pred": self.elem_head(eh), "elem_bin_logits": self.elem_bin_head(eh),
        }

    @_sgn2_torch.no_grad()
    def encode_molecules(self, mol_feat):
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return _sgn2_F.normalize(self.mol_out(h).float(), dim=-1)

def _sgn2_build_26feats(s_cos, s_fp, s_el, abs_ppm, priors, formulas):
    m = len(s_cos)
    def _z(x):
        sd = float(_sgn2_np.std(x))
        return ((x - float(_sgn2_np.mean(x))) / (sd if sd > 1e-6 else 1.0)).astype(_sgn2_np.float32)
    rank_pct_cos = (_sgn2_np.argsort(_sgn2_np.argsort(s_cos)) / max(1, m - 1)).astype(_sgn2_np.float32) if m > 1 else _sgn2_np.ones(1, dtype=_sgn2_np.float32)
    neg_ppm = (-abs_ppm / 10.0).astype(_sgn2_np.float32)
    ppm_min = (abs_ppm - float(_sgn2_np.min(abs_ppm))).astype(_sgn2_np.float32)
    log_win = _sgn2_np.full(m, _sgn2_math.log1p(m), dtype=_sgn2_np.float32)
    _, inv, counts = _sgn2_np.unique(formulas, return_inverse=True, return_counts=True)
    nf = len(counts)
    f_mean_cos = _sgn2_np.bincount(inv, weights=s_cos, minlength=nf) / counts
    f_mean_el = _sgn2_np.bincount(inv, weights=s_el, minlength=nf) / counts
    f_max_cos = _sgn2_np.full(nf, -1e9, dtype=_sgn2_np.float32)
    f_max_nsrc = _sgn2_np.full(nf, -1e9, dtype=_sgn2_np.float32)
    _sgn2_np.maximum.at(f_max_cos, inv, s_cos)
    _sgn2_np.maximum.at(f_max_nsrc, inv, priors[:, 1])
    X26 = _sgn2_np.stack([
        s_cos, s_fp, s_el,
        _z(s_cos), s_cos - float(_sgn2_np.max(s_cos)),
        _z(s_fp), s_fp - float(_sgn2_np.max(s_fp)),
        _z(s_el), s_el - float(_sgn2_np.max(s_el)),
        rank_pct_cos,
        priors[:, 0], priors[:, 1], priors[:, 2], priors[:, 3], priors[:, 4], priors[:, 5], priors[:, 6],
        neg_ppm, ppm_min, log_win,
        f_mean_cos[inv].astype(_sgn2_np.float32), f_max_cos[inv].astype(_sgn2_np.float32),
        (s_cos - f_max_cos[inv]).astype(_sgn2_np.float32), f_mean_el[inv].astype(_sgn2_np.float32),
        f_max_nsrc[inv].astype(_sgn2_np.float32), _sgn2_np.log1p(counts[inv]).astype(_sgn2_np.float32),
    ], axis=1).astype(_sgn2_np.float32)
    X6 = _sgn2_np.stack([s_cos, s_fp, s_el, priors[:, 0], priors[:, 1], neg_ppm], axis=1).astype(_sgn2_np.float32)
    return X26, X6

def _sgn2_run(work_dir: str, test_path: str, apply_to_sub: bool, cap_s: float = _SGN2_CAP_S) -> dict:
    t0 = _sgn2_time.monotonic()
    audit: dict = {"status": "init", "apply_to_sub": apply_to_sub}
    work = _Sgn2Path(work_dir)
    sub_path = work / "submission.csv"
    parent_bytes = sub_path.read_bytes() if (apply_to_sub and sub_path.is_file()) else None

    try:
        from rdkit import Chem as _Sgn2Chem, RDLogger as _Sgn2RDLogger
        from rdkit.Chem import Descriptors as _Sgn2Desc, MACCSkeys as _Sgn2MACCS, rdMolDescriptors as _Sgn2RDMD
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator as _Sgn2GetMorgan
        _Sgn2RDLogger.DisableLog("rdApp.*")
        _mgen = _Sgn2GetMorgan(radius=2, fpSize=_SGN2_FP_DIM)
        _elem_list = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
        _elem_scales = _sgn2_np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=_sgn2_np.float32)

        ckpt_p = _sgn2_find("specgraphnet_v2_fold0.pt")
        rk_p = _sgn2_find("sgn_v2_lgb_ranker.json")
        pm_p = _sgn2_find("sgn_v2_pool_meta.parquet")
        pz_p = _sgn2_find("sgn_v2_pool_z_fp16.npy")
        pf_p = _sgn2_find("sgn_v2_pool_fp_packbits.npy")
        pe_p = _sgn2_find("sgn_v2_pool_elem_fp16.npy")

        rk_data = _sgn2_json.loads(_Sgn2Path(rk_p).read_text())
        boosters = [_sgn2_lgb.Booster(model_str=s) for s in rk_data["boosters"]]
        w_lin = _sgn2_np.asarray(rk_data["linear_weights"], dtype=_sgn2_np.float32)
        assert len(boosters) == 5, f"Expected 5 boosters, got {len(boosters)}"

        device = _sgn2_torch.device("cuda:0" if _sgn2_torch.cuda.is_available() else "cpu")
        ckpt = _sgn2_torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model = _Sgn2Model().to(device)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        model.eval()

        pm_cols = [
            "scorer_key", "smiles", "formula", "exact_mass", "is_np_core", "log1p_nsrc_notrain",
            "in_coconut", "in_lotus", "in_chebi_lmsd", "in_pubchemlite", "coconut_annotation_level",
        ]
        pool_meta = _sgn2_pd.read_parquet(pm_p, columns=pm_cols)
        pool_keys = pool_meta["scorer_key"].astype(str).to_numpy()
        pool_smiles = pool_meta["smiles"].astype(str).to_numpy()
        pool_forms = pool_meta["formula"].astype(str).to_numpy()
        pool_masses = pool_meta["exact_mass"].to_numpy(dtype=_sgn2_np.float64)
        pool_priors = _sgn2_np.stack([
            pool_meta["is_np_core"].to_numpy(dtype=_sgn2_np.float32),
            pool_meta["log1p_nsrc_notrain"].to_numpy(dtype=_sgn2_np.float32),
            pool_meta["in_coconut"].to_numpy(dtype=_sgn2_np.float32),
            pool_meta["in_lotus"].to_numpy(dtype=_sgn2_np.float32),
            pool_meta["in_chebi_lmsd"].to_numpy(dtype=_sgn2_np.float32),
            pool_meta["in_pubchemlite"].to_numpy(dtype=_sgn2_np.float32),
            pool_meta["coconut_annotation_level"].fillna(0).to_numpy(dtype=_sgn2_np.float32),
        ], axis=1).astype(_sgn2_np.float32)
        key_to_pidx = {k: i for i, k in enumerate(pool_keys)}
        del pool_meta

        pool_z = _sgn2_np.load(pz_p, mmap_mode="r")
        pool_fp = _sgn2_np.load(pf_p, mmap_mode="r")
        pool_el = _sgn2_np.load(pe_p, mmap_mode="r")

        test_df = _sgn2_pd.read_parquet(
            test_path,
            columns=["molecule_id", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        )
        mol_groups = test_df.groupby(test_df["molecule_id"].astype(str), sort=False)

        if apply_to_sub:
            sub_df = _sgn2_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
            ev_df = _sgn2_pd.read_parquet(work / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
            lib_max_map = {str(m): float(v) for m, v in ev_df.groupby(ev_df["molecule_id"].astype(str))["library_max"].max().items()}
            target_mids = sub_df["molecule_id"].astype(str).tolist()
        else:
            target_mids = list(mol_groups.groups.keys())[:20]
            lib_max_map = {m: 0.0 for m in target_mids}

        n_m = len(target_mids)
        q_obs_mass = _sgn2_np.zeros(n_m, dtype=_sgn2_np.float64)
        has_spec = _sgn2_np.zeros(n_m, dtype=bool)
        z_sum = _sgn2_np.zeros((n_m, 512), dtype=_sgn2_np.float32)
        fp_sum = _sgn2_np.zeros((n_m, 4096), dtype=_sgn2_np.float32)
        el_sum = _sgn2_np.zeros((n_m, 11), dtype=_sgn2_np.float32)
        eb_sum = _sgn2_np.zeros((n_m, 6), dtype=_sgn2_np.float32)
        q_cnt = _sgn2_np.zeros(n_m, dtype=_sgn2_np.float32)

        chunks = [
            (
                _sgn2_np.zeros((n_m, _SGN2_MAX_SPECTRA, _SGN2_MAX_PEAKS, 2), dtype=_sgn2_np.float32),
                _sgn2_np.zeros((n_m, _SGN2_MAX_SPECTRA, 6), dtype=_sgn2_np.float32),
                _sgn2_np.zeros((n_m, _SGN2_MAX_SPECTRA), dtype=_sgn2_np.int64),
                _sgn2_np.zeros((n_m, _SGN2_MAX_SPECTRA), dtype=_sgn2_np.int64),
                _sgn2_np.zeros((n_m, _SGN2_MAX_SPECTRA), dtype=bool),
            )
            for _ in range(_SGN2_TTA_CHUNKS)
        ]

        for mi, mid in enumerate(target_mids):
            if mid not in mol_groups.groups:
                continue
            grp = mol_groups.get_group(mid)
            nms = [_sgn2_neutral_mass(float(p), str(a)) for p, a in zip(grp["precursor_mz"], grp["adduct"])]
            nms = [x for x in nms if _sgn2_np.isfinite(x) and x > 0]
            if not nms:
                continue
            obs_m = float(_sgn2_np.median(nms))
            q_obs_mass[mi] = obs_m
            has_spec[mi] = True

            all_idx = grp.index.tolist()
            pos_i = grp.index[grp["ionization_mode"].astype(str).str.lower().str.startswith("p")].tolist()
            neg_i = grp.index[grp["ionization_mode"].astype(str).str.lower().str.startswith("n")].tolist()
            c0 = []
            if pos_i and neg_i:
                c0.extend([pos_i[0], neg_i[0]])
                for r_i in all_idx:
                    if r_i not in c0 and len(c0) < _SGN2_MAX_SPECTRA:
                        c0.append(r_i)
            else:
                c0 = all_idx[:_SGN2_MAX_SPECTRA]
            c_lists = [c0]
            if len(all_idx) > _SGN2_MAX_SPECTRA:
                c0_set = set(c0)
                rem = [r_i for r_i in all_idx if r_i not in c0_set]
                for ci in range(1, _SGN2_TTA_CHUNKS):
                    sub_r = rem[(ci - 1) * _SGN2_MAX_SPECTRA : ci * _SGN2_MAX_SPECTRA]
                    if sub_r:
                        c_lists.append(sub_r)
            for ci, clist in enumerate(c_lists):
                for si, r_i in enumerate(clist):
                    row = grp.loc[r_i]
                    pm, mt, aid, pl = _sgn2_featurize_spec(
                        row["ms2_mzs"], row["ms2_normalized_intensities"],
                        float(row["precursor_mz"]), obs_m, str(row["adduct"]),
                        _sgn2_parse_ce(row["collision_energy_ev"]), str(row["ionization_mode"]),
                    )
                    chunks[ci][0][mi, si], chunks[ci][1][mi, si], chunks[ci][2][mi, si], chunks[ci][3][mi, si], chunks[ci][4][mi, si] = pm, mt, aid, pl, True

        for q_mz_it, q_meta, q_add, q_plen, q_sv in chunks:
            idx = _sgn2_np.flatnonzero(q_sv.any(axis=1))
            for st in range(0, len(idx), 128):
                sl = idx[st : st + 128]
                t_mz_it = _sgn2_torch.from_numpy(q_mz_it[sl]).to(device)
                t_meta = _sgn2_torch.from_numpy(q_meta[sl]).to(device)
                t_plen = _sgn2_torch.from_numpy(q_plen[sl]).to(device)
                t_p = _sgn2_expand_peaks(t_mz_it, t_meta, t_plen)
                with _sgn2_torch.autocast("cuda", dtype=_sgn2_torch.float16) if device.type == "cuda" else _sgn2_torch.no_grad():
                    out = model.encode_spectra(t_p, t_meta, _sgn2_torch.from_numpy(q_add[sl]).to(device), t_plen, _sgn2_torch.from_numpy(q_sv[sl]).to(device))
                z_sum[sl] += out["z_spec"].cpu().numpy()
                fp_sum[sl] += _sgn2_torch.sigmoid(out["fp_logits"].float()).cpu().numpy()
                el_sum[sl] += out["elem_pred"].float().cpu().numpy()
                eb_sum[sl] += _sgn2_torch.sigmoid(out["elem_bin_logits"].float()).cpu().numpy()
                q_cnt[sl] += 1.0
        del chunks
        q_cnt = _sgn2_np.maximum(q_cnt, 1.0)[:, None]
        z_spec = z_sum / q_cnt
        z_spec = z_spec / _sgn2_np.maximum(_sgn2_np.linalg.norm(z_spec, axis=1, keepdims=True), 1e-8)
        fp_prob, elem_p, elem_b = fp_sum / q_cnt, el_sum / q_cnt, eb_sum / q_cnt

        otf_cache: dict[str, tuple[_sgn2_np.ndarray, _sgn2_np.ndarray, _sgn2_np.ndarray, float, str]] = {}

        def _score_otf_batch(smi_list: list[str]) -> None:
            todo = [s for s in smi_list if s not in otf_cache]
            if not todo:
                return
            smi_ok, fp_l, md_l, el_l, mw_l, fm_l = [], [], [], [], [], []
            for s in todo:
                mol = _Sgn2Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                cfp = _mgen.GetCountFingerprintAsNumPy(mol)
                fp_u8 = _sgn2_np.clip(cfp, 0, 255).astype(_sgn2_np.uint8)
                maccs = _sgn2_np.asarray(_Sgn2MACCS.GenMACCSKeys(mol), dtype=_sgn2_np.float32)[:_SGN2_MACCS_DIM]
                mh = _Sgn2Chem.AddHs(mol)
                cts = {el: 0 for el in _elem_list}
                for at in mh.GetAtoms():
                    if at.GetSymbol() in cts:
                        cts[at.GetSymbol()] += 1
                nC, nH, nO, nN = cts["C"], cts["H"], cts["O"], cts["N"]
                nS, nP, nF, nCl, nBr, nI = cts["S"], cts["P"], cts["F"], cts["Cl"], cts["Br"], cts["I"]
                dbe_v = nC - (nH + nF + nCl + nBr + nI) / 2.0 + nN / 2.0 + 1.0
                mw = _Sgn2Desc.ExactMolWt(mol)
                d20 = _sgn2_np.array([
                    mw / 1000.0, _Sgn2Desc.MolLogP(mol) / 10.0, _Sgn2Desc.TPSA(mol) / 200.0,
                    _Sgn2RDMD.CalcFractionCSP3(mol), _Sgn2RDMD.CalcNumRings(mol) / 10.0,
                    _Sgn2RDMD.CalcNumAromaticRings(mol) / 6.0, _Sgn2RDMD.CalcNumAliphaticRings(mol) / 6.0,
                    _Sgn2RDMD.CalcNumHBD(mol) / 10.0, _Sgn2RDMD.CalcNumHBA(mol) / 15.0,
                    _Sgn2RDMD.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0,
                    dbe_v / 20.0, nO / max(nC, 1), nN / max(nC, 1),
                    float(nN > 0), float(nS > 0), float(nP > 0), float(nF > 0), float(nCl > 0),
                    len(_Sgn2Chem.FindMolChiralCenters(mol, includeUnassigned=True)) / 15.0,
                ], dtype=_sgn2_np.float32)
                md = _sgn2_np.nan_to_num(_sgn2_np.concatenate([maccs, d20]), nan=0.0).astype(_sgn2_np.float16)
                et = _sgn2_np.empty(11, dtype=_sgn2_np.float32)
                et[:10] = _sgn2_np.array([cts[el] for el in _elem_list], dtype=_sgn2_np.float32) / _elem_scales
                et[10] = dbe_v / 20.0
                eb = _sgn2_np.array([float(nN > 0), float(nS > 0), float(nP > 0), float(nF > 0), float(nCl > 0), float(nBr > 0)], dtype=_sgn2_np.float32)
                smi_ok.append(s)
                fp_l.append(fp_u8)
                md_l.append(md)
                el_l.append(_sgn2_np.concatenate([et, eb]))
                mw_l.append(mw)
                fm_l.append(_Sgn2RDMD.CalcMolFormula(mol))
            if smi_ok:
                fp_arr, md_arr = _sgn2_np.stack(fp_l), _sgn2_np.stack(md_l)
                for b_s in range(0, len(smi_ok), 256):
                    b_e = min(b_s + 256, len(smi_ok))
                    mf = _sgn2_torch.cat([
                        _sgn2_torch.log1p(_sgn2_torch.from_numpy(fp_arr[b_s:b_e]).to(device).float()),
                        _sgn2_torch.from_numpy(md_arr[b_s:b_e]).to(device).float(),
                    ], dim=-1)
                    with _sgn2_torch.autocast("cuda", dtype=_sgn2_torch.float16) if device.type == "cuda" else _sgn2_torch.no_grad():
                        zm = model.encode_molecules(mf).cpu().numpy()
                    for j in range(b_e - b_s):
                        idx_g = b_s + j
                        otf_cache[smi_ok[idx_g]] = (zm[j], (fp_arr[idx_g] > 0).astype(_sgn2_np.float32), el_l[idx_g], mw_l[idx_g], fm_l[idx_g])

        def _ik14(smi: str) -> str:
            mol = _Sgn2Chem.MolFromSmiles(smi)
            return _Sgn2Chem.MolToInchiKey(mol)[:14] if mol is not None else smi

        def _score_mol_unified(mi: int, cur_list: list[str]):
            qm = q_obs_mass[mi]
            tol = qm * 15e-6
            lo = int(_sgn2_np.searchsorted(pool_masses, qm - tol, side="left"))
            hi = int(_sgn2_np.searchsorted(pool_masses, qm + tol, side="right"))
            win_idxs = _sgn2_np.arange(lo, hi, dtype=_sgn2_np.int64)
            if len(win_idxs) > 400:
                w_cos = pool_z[lo:hi].astype(_sgn2_np.float32) @ z_spec[mi]
                top400 = _sgn2_np.argpartition(w_cos, -400)[-400:]
                win_idxs = win_idxs[top400]

            cur_iks = [_ik14(s) for s in cur_list]
            miss_otf = [s for s, ik in zip(cur_list, cur_iks) if ik not in key_to_pidx]
            if miss_otf:
                _score_otf_batch(miss_otf)

            in_pool_cur_priors = [pool_priors[key_to_pidx[ik]] for ik in cur_iks if ik in key_to_pidx]
            if in_pool_cur_priors:
                otf_prior = _sgn2_np.median(_sgn2_np.stack(in_pool_cur_priors), axis=0).astype(_sgn2_np.float32)
            else:
                otf_prior = _sgn2_np.array([0.5, 0.693, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=_sgn2_np.float32)

            seen_u: set[str] = set()
            u_cos, u_fp, u_el, u_ppm, u_pri, u_frm = [], [], [], [], [], []
            cur_u_pos: list[int] = []
            pool_u_items: list[tuple[int, int]] = []

            def _add_pool_item(pi: int) -> int:
                sc_c = float(pool_z[pi].astype(_sgn2_np.float32) @ z_spec[mi])
                fp_v = _sgn2_np.unpackbits(pool_fp[pi]).astype(_sgn2_np.float32)
                iw = float(fp_v @ fp_prob[mi])
                sc_f = iw / (float(fp_v.sum()) + float(fp_prob[mi].sum()) - iw + 1e-6)
                el_v = pool_el[pi].astype(_sgn2_np.float32)
                sc_e = float(-_sgn2_np.mean(_sgn2_np.abs(el_v[:11] - elem_p[mi])) - 0.5 * _sgn2_np.mean(_sgn2_np.abs(el_v[11:] - elem_b[mi])))
                u_cos.append(sc_c); u_fp.append(sc_f); u_el.append(sc_e)
                u_ppm.append(abs(pool_masses[pi] - qm) / qm * 1e6)
                u_pri.append(pool_priors[pi]); u_frm.append(pool_forms[pi])
                return len(u_cos) - 1

            for s, ik in zip(cur_list, cur_iks):
                if ik in seen_u:
                    cur_u_pos.append(-1)
                    continue
                seen_u.add(ik)
                if ik in key_to_pidx:
                    cur_u_pos.append(_add_pool_item(key_to_pidx[ik]))
                elif s in otf_cache:
                    zm, fp_v, el_v, mw, frm = otf_cache[s]
                    sc_c = float(zm @ z_spec[mi])
                    iw = float(fp_v @ fp_prob[mi])
                    sc_f = iw / (float(fp_v.sum()) + float(fp_prob[mi].sum()) - iw + 1e-6)
                    sc_e = float(-_sgn2_np.mean(_sgn2_np.abs(el_v[:11] - elem_p[mi])) - 0.5 * _sgn2_np.mean(_sgn2_np.abs(el_v[11:] - elem_b[mi])))
                    u_cos.append(sc_c); u_fp.append(sc_f); u_el.append(sc_e)
                    u_ppm.append(abs(mw - qm) / qm * 1e6); u_pri.append(otf_prior); u_frm.append(frm)
                    cur_u_pos.append(len(u_cos) - 1)
                else:
                    cur_u_pos.append(-1)

            for pi_np in win_idxs:
                pi = int(pi_np)
                pk = pool_keys[pi]
                if pk in seen_u:
                    continue
                seen_u.add(pk)
                ui = _add_pool_item(pi)
                pool_u_items.append((ui, pi))

            if not u_cos:
                return _sgn2_np.zeros(0, dtype=_sgn2_np.float32), cur_u_pos, pool_u_items, cur_iks

            X26, X6 = _sgn2_build_26feats(
                _sgn2_np.asarray(u_cos, dtype=_sgn2_np.float32),
                _sgn2_np.asarray(u_fp, dtype=_sgn2_np.float32),
                _sgn2_np.asarray(u_el, dtype=_sgn2_np.float32),
                _sgn2_np.asarray(u_ppm, dtype=_sgn2_np.float32),
                _sgn2_np.stack(u_pri).astype(_sgn2_np.float32),
                _sgn2_np.asarray(u_frm),
            )
            sc_lgb = _sgn2_np.mean([b.predict(X26) for b in boosters], axis=0).astype(_sgn2_np.float32)
            sc_lin = (X6 @ w_lin).astype(_sgn2_np.float32)
            s1 = (sc_lgb - sc_lgb.mean()) / max(float(sc_lgb.std()), 1e-6)
            s2 = (sc_lin - sc_lin.mean()) / max(float(sc_lin.std()), 1e-6)
            return (0.5 * s1 + 0.5 * s2).astype(_sgn2_np.float32), cur_u_pos, pool_u_items, cur_iks

        if not apply_to_sub:
            n_win_hits = 0
            for mi in range(n_m):
                if not has_spec[mi]:
                    continue
                sc_u, _, p_items, _ = _score_mol_unified(mi, [])
                if len(p_items) > 0 and len(sc_u) > 0:
                    n_win_hits += 1
            audit.update(status="dry_run_ok", n_mols=n_m, n_win_hits=n_win_hits, n_boosters=len(boosters), elapsed_s=round(_sgn2_time.monotonic() - t0, 1))
            return audit

        counts = {"total": n_m, "changed": 0, "c1_locked2": 0, "c2_locked1": 0, "injected": 0}
        new_smiles_col = []
        for mi, mid in enumerate(target_mids):
            cur_list = [s for s in sub_df.loc[mi, "smiles"].split(";") if s][:25]
            if (not has_spec[mi]) or (not cur_list) or (_sgn2_time.monotonic() - t0 > cap_s):
                new_smiles_col.append(";".join(cur_list))
                continue

            sc_u, cur_u_pos, pool_u_items, cur_iks = _score_mol_unified(mi, cur_list)
            if len(sc_u) == 0:
                new_smiles_col.append(";".join(cur_list))
                continue
            mu = float(_sgn2_np.mean(sc_u))
            sd = max(float(_sgn2_np.std(sc_u)), 1e-3)

            lib_m = lib_max_map.get(mid, 0.0)
            if lib_m >= 0.75:
                lock_n, gamma, w_sgn, floor_r = 2, 2.0, 0.6, 15
                counts["c1_locked2"] += 1
            else:
                lock_n, gamma, w_sgn, floor_r = 1, 1.6, 0.9, 6
                counts["c2_locked1"] += 1
            lock_n = min(lock_n, len(cur_list))

            locked = cur_list[:lock_n]
            seen_ik = set(cur_iks[:lock_n])
            cands = []
            for r_idx in range(lock_n, len(cur_list)):
                s, ik, ui = cur_list[r_idx], cur_iks[r_idx], cur_u_pos[r_idx]
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                z = (float(sc_u[ui]) - mu) / sd if ui >= 0 else -1.5
                cands.append((-gamma * _sgn2_math.log(r_idx + 1) + w_sgn * z, -r_idx, s, False))

            if pool_u_items:
                p_sorted = sorted(pool_u_items, key=lambda t: float(sc_u[t[0]]), reverse=True)[:15]
                for p_rank, (ui, pi) in enumerate(p_sorted):
                    pk = pool_keys[pi]
                    if pk in seen_ik or float(sc_u[ui]) <= mu:
                        continue
                    seen_ik.add(pk)
                    z = (float(sc_u[ui]) - mu) / sd
                    cands.append((-gamma * _sgn2_math.log(floor_r + p_rank) + w_sgn * z, -(100 + p_rank), pool_smiles[pi], True))

            cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
            final_list = locked + [t[2] for t in cands[: max(0, 25 - lock_n)]]
            assert final_list[0] == cur_list[0], "Rank-1 inviolability violated!"
            if final_list != cur_list:
                counts["changed"] += 1
                counts["injected"] += sum(1 for t in cands[: max(0, 25 - lock_n)] if t[3])
            new_smiles_col.append(";".join(final_list[:25]))

        sub_df["smiles"] = new_smiles_col
        tmp = sub_path.with_name("submission.csv.sgn2_" + _sgn2_uuid.uuid4().hex)
        sub_df.to_csv(tmp, index=False)
        _sgn2_os.replace(tmp, sub_path)
        audit.update(status="applied", counts=counts, elapsed_s=round(_sgn2_time.monotonic() - t0, 1))
    except Exception as exc:
        if parent_bytes is not None:
            sub_path.write_bytes(parent_bytes)
        audit.update(status="failed_closed", exception=repr(exc)[:400], elapsed_s=round(_sgn2_time.monotonic() - t0, 1))

    try:
        (work / "sgn_v2_audit.json").write_text(_sgn2_json.dumps(audit, indent=2, default=str))
    except Exception:
        pass
    return audit

if "ROOT" in globals() and _SGN2_ON:
    _sgn2_left = 8.7 * 3600 - (_sgn2_time.time() - float(globals().get("NB_T0", _sgn2_time.time())))
    _sgn2_test = str(COMP / "test.parquet") if "COMP" in globals() else _sgn2_find("test.parquet")
    if bool(globals().get("PIPELINE_DONE")):
        if _sgn2_left < 600:
            print(f"[sgn-v2] skipped: session time guard ({_sgn2_left:.0f}s left)", flush=True)
        else:
            _sgn2_audit = _sgn2_run(str(ROOT), _sgn2_test, apply_to_sub=True, cap_s=min(_SGN2_CAP_S, _sgn2_left - 300))
            print("[sgn-v2]", _sgn2_json.dumps(_sgn2_audit), flush=True)
    else:
        _sgn2_audit = _sgn2_run(str(ROOT), _sgn2_test, apply_to_sub=False)
        print("[sgn-v2] commit dry run ok:" if _sgn2_audit.get("status") == "dry_run_ok" else "[sgn-v2] commit dry run FAILED:", _sgn2_json.dumps(_sgn2_audit), flush=True)
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((SRC_DIR / SRC_NB).read_text(encoding="utf-8"))
    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    insert_idx = -1
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if "e180x_audit.json" in src or "[e180x] commit dry run ok:" in src:
            insert_idx = i + 1
            break
    assert insert_idx > 0, "Could not locate E180X cell in 0.505 notebook"

    ast.parse(OVERLAY_CODE)
    new_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## SpecGraphNet-v2 + TTA + LGBMRanker (post-E180X, Rank-1 Locked)\n"],
    }
    new_code = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in OVERLAY_CODE.splitlines()],
    }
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
