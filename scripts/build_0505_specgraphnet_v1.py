"""Build kaggle/submit-0505-specgraphnet-v1 from kaggle/submit-0505-nistclean.

Inserts a self-contained, fail-closed SpecGraphNet-v1 + np_superpool_v1 overlay
cell right AFTER FR 3-25 (Cell 36) and BEFORE APRIOR (Cell 38), with strict
library_max Class-1 gating and zero in_train_np leakage (n_sources_notrain only).
"""

from __future__ import annotations

import ast
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "kaggle/submit-0505-nistclean"
SRC_NB = "enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"
OUT_DIR = ROOT / "kaggle/submit-0505-specgraphnet-v1"
OUT_NB = "casmi26-0505-sgn-v1.ipynb"

NEW_ID = "nguynhucng/casmi26-0505-sgn-v1"
NEW_TITLE = "CASMI26 0505 SGN v1"
ADD_DATASETS = [
    "nguynhucng/casmi26-specgraphnet-v1",
]
ADD_KERNELS = [
    "nguynhucng/casmi26-sgn-v1-index-clean",
]

OVERLAY_CODE = r'''# ===== SpecGraphNet-v1 + np_superpool_v1 Overlay (Class-2/3 enrichment + rerank, strictly zero in_train_np leakage) =====
import glob as _sgn_glob
import json as _sgn_json
import math as _sgn_math
import os as _sgn_os
import time as _sgn_time
import uuid as _sgn_uuid
from pathlib import Path as _SgnPath

import numpy as _sgn_np
import pandas as _sgn_pd
import torch as _sgn_torch
import torch.nn as _sgn_nn
import torch.nn.functional as _sgn_F

_SGN_ON = True
_SGN_CAP_S = 1800.0
_SGN_MAX_PEAKS = 128
_SGN_MAX_SPECTRA = 4
_SGN_FP_DIM = 4096
_SGN_MACCS_DIM = 167
_SGN_DESC_DIM = 20
_SGN_MOL_FEAT_DIM = _SGN_FP_DIM + _SGN_MACCS_DIM + _SGN_DESC_DIM

_SGN_ADDUCT_VOCAB = [
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M]+", "[M]-",
]
_SGN_ADDUCT_ALIASES = {
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
}
_SGN_ADDUCT_TO_ID = {a: i for i, a in enumerate(_SGN_ADDUCT_VOCAB)}
_SGN_ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466, "[M-H]-": -1.007276466, "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154, "[M+K]+": 38.963158100, "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260, "[M-H2O+H]+": -17.003288233, "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310, "[M+CH3COO]-": 59.013851310,
    "[M]+": -0.000548580, "[M]-": 0.000548580,
}

# Calibrated 5-fold CV weights from realistic_fold0_eval.json (zero in_train_np)
_SGN_W_COS = 1.45
_SGN_W_FP = 0.30
_SGN_W_ELEM = 0.30
_SGN_W_NPCORE = 0.45
_SGN_W_NSRC = 0.40
_SGN_W_PPM = 0.45


def _sgn_find(pattern: str) -> str:
    hits = sorted(_sgn_glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert hits, f"Missing {pattern} under /kaggle/input"
    return hits[0]


def _sgn_adduct_id(adduct: str | None) -> int:
    if not adduct:
        return 0
    s = _SGN_ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip())
    return _SGN_ADDUCT_TO_ID.get(s, 0)


def _sgn_neutral_mass(prec: float, adduct: str | None) -> float:
    if not adduct:
        return float("nan")
    s = _SGN_ADDUCT_ALIASES.get(str(adduct).strip(), str(adduct).strip())
    d = _SGN_ADDUCT_DELTAS.get(s)
    return float(prec) - d if d is not None else float("nan")


def _sgn_parse_ce(val) -> float:
    if val is None:
        return -1.0
    if isinstance(val, (int, float, _sgn_np.floating, _sgn_np.integer)):
        v = float(val)
        return v if _sgn_np.isfinite(v) and v > 0 else -1.0
    arr = _sgn_np.asarray(val, dtype=_sgn_np.float64).ravel()
    arr = arr[_sgn_np.isfinite(arr) & (arr > 0)]
    return float(_sgn_np.mean(arr)) if len(arr) > 0 else -1.0


def _sgn_featurize_spec(mzs, intensities, prec_mz: float, nm: float, adduct: str | None, ce_ev: float, pol: str):
    mz_arr = _sgn_np.asarray(mzs, dtype=_sgn_np.float32).ravel()
    it_arr = _sgn_np.asarray(intensities, dtype=_sgn_np.float32).ravel()
    n = min(len(mz_arr), len(it_arr))
    mz_arr, it_arr = mz_arr[:n], it_arr[:n]
    valid = _sgn_np.isfinite(mz_arr) & _sgn_np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    n_peaks = int(len(mz_arr))
    peaks_mz_it = _sgn_np.zeros((_SGN_MAX_PEAKS, 2), dtype=_sgn_np.float32)
    plen = min(n_peaks, _SGN_MAX_PEAKS)
    if plen > 0:
        if n_peaks > _SGN_MAX_PEAKS:
            top_i = _sgn_np.argpartition(it_arr, -_SGN_MAX_PEAKS)[-_SGN_MAX_PEAKS:]
            mz_arr, it_arr = mz_arr[top_i], it_arr[top_i]
        ord_i = _sgn_np.argsort(mz_arr, kind="mergesort")
        mz_arr, it_arr = mz_arr[ord_i], it_arr[ord_i]
        mx = float(_sgn_np.max(it_arr))
        peaks_mz_it[:plen, 0] = mz_arr
        peaks_mz_it[:plen, 1] = _sgn_np.clip(it_arr / mx, 0.0, 1.0) if mx > 0 else 0.0
    ce_k = 1.0 if (_sgn_np.isfinite(ce_ev) and ce_ev > 0) else 0.0
    ce_v = float(_sgn_np.clip(ce_ev, 0.0, 200.0) / 100.0) if ce_k > 0 else 0.0
    pol_s = -1.0 if (str(pol).strip().lower().startswith("n") or str(adduct or "").endswith("-")) else 1.0
    meta = _sgn_np.array([nm / 1000.0, prec_mz / 1000.0, ce_v, ce_k, pol_s, _sgn_math.log1p(n_peaks) / 6.0], dtype=_sgn_np.float32)
    return peaks_mz_it, meta, _sgn_adduct_id(adduct), plen


def _sgn_expand_peaks(peaks_mz_it: _sgn_torch.Tensor, meta: _sgn_torch.Tensor, plen: _sgn_torch.Tensor) -> _sgn_torch.Tensor:
    mz, it = peaks_mz_it[..., 0].float(), peaks_mz_it[..., 1].float()
    prec = (meta[..., 1:2].float() * 1000.0)
    denom = _sgn_torch.clamp(prec, min=1.0)
    log101 = _sgn_math.log(101.0)
    out = _sgn_torch.stack([
        mz / 1000.0, _sgn_torch.sqrt(_sgn_torch.clamp(it, min=0.0)),
        _sgn_torch.log1p(100.0 * _sgn_torch.clamp(it, min=0.0)) / log101,
        (prec - mz) / 1000.0, mz / denom, it,
    ], dim=-1)
    pos = _sgn_torch.arange(_SGN_MAX_PEAKS, device=out.device).view(1, 1, _SGN_MAX_PEAKS)
    return _sgn_torch.where((pos < plen.unsqueeze(-1)).unsqueeze(-1), out, _sgn_torch.zeros_like(out))


class _SgnPreLNBlock(_sgn_nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, dim_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model, self.nhead, self.head_dim = d_model, nhead, d_model // nhead
        self.norm1 = _sgn_nn.LayerNorm(d_model)
        self.qkv = _sgn_nn.Linear(d_model, 3 * d_model)
        self.out_proj = _sgn_nn.Linear(d_model, d_model)
        self.norm2 = _sgn_nn.LayerNorm(d_model)
        self.ff1 = _sgn_nn.Linear(d_model, dim_ff)
        self.ff2 = _sgn_nn.Linear(dim_ff, d_model)
        self.drop = _sgn_nn.Dropout(dropout)

    def forward(self, x: _sgn_torch.Tensor, attn_mask: _sgn_torch.Tensor | None = None) -> _sgn_torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_out = _sgn_F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=0.0)
        x = x + self.drop(self.out_proj(attn_out.transpose(1, 2).contiguous().view(b, l, d)))
        return x + self.drop(self.ff2(self.drop(_sgn_F.gelu(self.ff1(self.norm2(x))))))


class _SgnResMLPBlock(_sgn_nn.Module):
    def __init__(self, dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = _sgn_nn.LayerNorm(dim)
        self.fc1 = _sgn_nn.Linear(dim, dim)
        self.fc2 = _sgn_nn.Linear(dim, dim)
        self.drop = _sgn_nn.Dropout(dropout)

    def forward(self, x: _sgn_torch.Tensor) -> _sgn_torch.Tensor:
        return x + self.drop(self.fc2(self.drop(_sgn_F.gelu(self.fc1(self.norm(x))))))


class _SgnModel(_sgn_nn.Module):
    def __init__(self) -> None:
        super().__init__()
        d_model = 512
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** _sgn_torch.linspace(-2.0, 7.0, 16)) * _sgn_math.pi, persistent=True)
        self.peak_in = _sgn_nn.Linear(6 + 64, d_model)
        self.meta_proj = _sgn_nn.Linear(6, d_model)
        self.adduct_emb = _sgn_nn.Embedding(len(_SGN_ADDUCT_VOCAB), d_model)
        self.cls_spec = _sgn_nn.Parameter(_sgn_torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = _sgn_nn.ModuleList([_SgnPreLNBlock() for _ in range(6)])
        self.peak_norm = _sgn_nn.LayerNorm(d_model)
        self.cls_mol = _sgn_nn.Parameter(_sgn_torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = _sgn_nn.ModuleList([_SgnPreLNBlock() for _ in range(2)])
        self.fusion_norm = _sgn_nn.LayerNorm(d_model)
        self.spec_proj = _sgn_nn.Linear(d_model, d_model)
        self.fp_head = _sgn_nn.Sequential(_sgn_nn.Linear(d_model, 1024), _sgn_nn.GELU(), _sgn_nn.Linear(1024, _SGN_FP_DIM))
        self.elem_trunk = _sgn_nn.Sequential(_sgn_nn.Linear(d_model, 256), _sgn_nn.GELU())
        self.elem_head = _sgn_nn.Linear(256, 11)
        self.elem_bin_head = _sgn_nn.Linear(256, 6)
        self.mol_in = _sgn_nn.Sequential(_sgn_nn.Linear(_SGN_MOL_FEAT_DIM, 1024), _sgn_nn.LayerNorm(1024), _sgn_nn.GELU())
        self.mol_blocks = _sgn_nn.ModuleList([_SgnResMLPBlock() for _ in range(3)])
        self.mol_out = _sgn_nn.Linear(1024, d_model)
        self.logit_scale = _sgn_nn.Parameter(_sgn_torch.tensor(_sgn_math.log(1.0 / 0.07), dtype=_sgn_torch.float32))

    @_sgn_torch.no_grad()
    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        mz_s, nl_s = peaks.view(bs, p, 6)[..., 0:1], peaks.view(bs, p, 6)[..., 3:4]
        ang_mz, ang_nl = mz_s * self.fourier_freqs, nl_s * self.fourier_freqs
        p_in = self.peak_in(_sgn_torch.cat([peaks.view(bs, p, 6), _sgn_torch.sin(ang_mz), _sgn_torch.cos(ang_mz), _sgn_torch.sin(ang_nl), _sgn_torch.cos(ang_nl)], dim=-1))
        cls_t = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, 6)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = _sgn_torch.cat([cls_t, p_in], dim=1)
        pos = _sgn_torch.arange(p, device=peaks.device).unsqueeze(0)
        tok_v = _sgn_torch.cat([_sgn_torch.ones((bs, 1), dtype=_sgn_torch.bool, device=peaks.device), pos < peak_len.view(bs).unsqueeze(1)], dim=1)
        amask = _sgn_torch.where(tok_v, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=amask)
        h_s = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = _sgn_torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_s], dim=1)
        fv = _sgn_torch.cat([_sgn_torch.ones((b, 1), dtype=_sgn_torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        fm = _sgn_torch.where(fv, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fm)
        h_m = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_m)
        return {
            "z_spec": _sgn_F.normalize(self.spec_proj(h_m.float()), dim=-1),
            "fp_logits": self.fp_head(h_m),
            "elem_pred": self.elem_head(eh),
            "elem_bin_logits": self.elem_bin_head(eh),
        }

    @_sgn_torch.no_grad()
    def encode_molecules(self, mol_feat):
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return _sgn_F.normalize(self.mol_out(h).float(), dim=-1)


def _sgn_run(work_dir: str, test_path: str, apply_to_sub: bool, cap_s: float = _SGN_CAP_S) -> dict:
    t0 = _sgn_time.monotonic()
    audit: dict = {"status": "init", "apply_to_sub": apply_to_sub}
    work = _SgnPath(work_dir)
    sub_path = work / "submission.csv"
    parent_bytes = sub_path.read_bytes() if (apply_to_sub and sub_path.is_file()) else None

    try:
        from rdkit import Chem as _SgnChem, RDLogger as _SgnRDLogger
        from rdkit.Chem import Descriptors as _SgnDesc, MACCSkeys as _SgnMACCS, rdMolDescriptors as _SgnRDMD
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator as _SgnGetMorgan
        _SgnRDLogger.DisableLog("rdApp.*")
        _mgen = _SgnGetMorgan(radius=2, fpSize=_SGN_FP_DIM)
        _elem_list = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")
        _elem_scales = _sgn_np.array([50.0, 100.0, 20.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0], dtype=_sgn_np.float32)

        ckpt_p = _sgn_find("specgraphnet_v1_fold0.pt")
        pm_p = _sgn_find("sgn_v1_pool_meta.parquet")
        pz_p = _sgn_find("sgn_v1_pool_z_fp16.npy")
        pf_p = _sgn_find("sgn_v1_pool_fp_packbits.npy")
        pe_p = _sgn_find("sgn_v1_pool_elem_fp16.npy")

        device = _sgn_torch.device("cuda:0" if _sgn_torch.cuda.is_available() else "cpu")
        ckpt = _sgn_torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model = _SgnModel().to(device)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
        model.eval()

        pool_meta = _sgn_pd.read_parquet(pm_p, columns=["scorer_key", "smiles", "exact_mass", "is_np_core", "log1p_nsrc_notrain"])
        pool_keys = pool_meta["scorer_key"].astype(str).to_numpy()
        pool_smiles = pool_meta["smiles"].astype(str).to_numpy()
        pool_masses = pool_meta["exact_mass"].to_numpy(dtype=_sgn_np.float64)
        pool_npcore = pool_meta["is_np_core"].to_numpy(dtype=_sgn_np.float32)
        pool_nsrc = pool_meta["log1p_nsrc_notrain"].to_numpy(dtype=_sgn_np.float32)
        key_to_pidx = {k: i for i, k in enumerate(pool_keys)}
        del pool_meta

        pool_z = _sgn_np.load(pz_p, mmap_mode="r")
        pool_fp = _sgn_np.load(pf_p, mmap_mode="r")
        pool_el = _sgn_np.load(pe_p, mmap_mode="r")

        test_df = _sgn_pd.read_parquet(
            test_path,
            columns=["molecule_id", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        )
        mol_groups = test_df.groupby(test_df["molecule_id"].astype(str), sort=False)

        if apply_to_sub:
            sub_df = _sgn_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
            ev_df = _sgn_pd.read_parquet(work / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
            lib_max_map = {str(m): float(v) for m, v in ev_df.groupby(ev_df["molecule_id"].astype(str))["library_max"].max().items()}
            target_mids = sub_df["molecule_id"].astype(str).tolist()
        else:
            target_mids = list(mol_groups.groups.keys())[:20]
            lib_max_map = {m: 0.0 for m in target_mids}

        # Encode all target molecules' spectra in batches
        n_m = len(target_mids)
        q_obs_mass = _sgn_np.zeros(n_m, dtype=_sgn_np.float64)
        q_mz_it = _sgn_np.zeros((n_m, _SGN_MAX_SPECTRA, _SGN_MAX_PEAKS, 2), dtype=_sgn_np.float32)
        q_meta = _sgn_np.zeros((n_m, _SGN_MAX_SPECTRA, 6), dtype=_sgn_np.float32)
        q_add = _sgn_np.zeros((n_m, _SGN_MAX_SPECTRA), dtype=_sgn_np.int64)
        q_plen = _sgn_np.zeros((n_m, _SGN_MAX_SPECTRA), dtype=_sgn_np.int64)
        q_svalid = _sgn_np.zeros((n_m, _SGN_MAX_SPECTRA), dtype=bool)
        has_spec = _sgn_np.zeros(n_m, dtype=bool)

        for mi, mid in enumerate(target_mids):
            if mid not in mol_groups.groups:
                continue
            grp = mol_groups.get_group(mid)
            nms = [_sgn_neutral_mass(float(p), str(a)) for p, a in zip(grp["precursor_mz"], grp["adduct"])]
            nms = [x for x in nms if _sgn_np.isfinite(x) and x > 0]
            if not nms:
                continue
            obs_m = float(_sgn_np.median(nms))
            q_obs_mass[mi] = obs_m
            has_spec[mi] = True

            pos_i = grp.index[grp["ionization_mode"].astype(str).str.lower().str.startswith("p")].tolist()
            neg_i = grp.index[grp["ionization_mode"].astype(str).str.lower().str.startswith("n")].tolist()
            chosen = []
            if pos_i and neg_i:
                chosen.extend([pos_i[0], neg_i[0]])
                for r_i in grp.index.tolist():
                    if r_i not in chosen and len(chosen) < _SGN_MAX_SPECTRA:
                        chosen.append(r_i)
            else:
                chosen = grp.index.tolist()[:_SGN_MAX_SPECTRA]

            for si, r_i in enumerate(chosen):
                row = grp.loc[r_i]
                pm, mt, aid, pl = _sgn_featurize_spec(
                    row["ms2_mzs"], row["ms2_normalized_intensities"],
                    float(row["precursor_mz"]), obs_m, str(row["adduct"]),
                    _sgn_parse_ce(row["collision_energy_ev"]), str(row["ionization_mode"]),
                )
                q_mz_it[mi, si], q_meta[mi, si], q_add[mi, si], q_plen[mi, si], q_svalid[mi, si] = pm, mt, aid, pl, True

        z_spec_l, fp_p_l, el_p_l, el_b_l = [], [], [], []
        for st in range(0, n_m, 128):
            ed = min(st + 128, n_m)
            t_mz_it = _sgn_torch.from_numpy(q_mz_it[st:ed]).to(device)
            t_meta = _sgn_torch.from_numpy(q_meta[st:ed]).to(device)
            t_plen = _sgn_torch.from_numpy(q_plen[st:ed]).to(device)
            t_p = _sgn_expand_peaks(t_mz_it, t_meta, t_plen)
            with _sgn_torch.autocast("cuda", dtype=_sgn_torch.float16) if device.type == "cuda" else _sgn_torch.no_grad():
                out = model.encode_spectra(t_p, t_meta, _sgn_torch.from_numpy(q_add[st:ed]).to(device), t_plen, _sgn_torch.from_numpy(q_svalid[st:ed]).to(device))
            z_spec_l.append(out["z_spec"].cpu().numpy())
            fp_p_l.append(_sgn_torch.sigmoid(out["fp_logits"].float()).cpu().numpy())
            el_p_l.append(out["elem_pred"].float().cpu().numpy())
            el_b_l.append(_sgn_torch.sigmoid(out["elem_bin_logits"].float()).cpu().numpy())

        z_spec = _sgn_np.concatenate(z_spec_l, axis=0)
        fp_prob = _sgn_np.concatenate(fp_p_l, axis=0)
        elem_p = _sgn_np.concatenate(el_p_l, axis=0)
        elem_b = _sgn_np.concatenate(el_b_l, axis=0)

        # On-the-fly encoder cache for existing candidates outside np_superpool_v1
        otf_cache: dict[str, tuple[_sgn_np.ndarray, _sgn_np.ndarray, _sgn_np.ndarray, float]] = {}

        def _score_otf_batch(smi_list: list[str]) -> dict[str, tuple[_sgn_np.ndarray, _sgn_np.ndarray, _sgn_np.ndarray, float]]:
            todo = [s for s in smi_list if s not in otf_cache]
            if not todo:
                return otf_cache
            mols_ok, smi_ok, fp_l, md_l, el_l, mass_l = [], [], [], [], [], []
            for s in todo:
                mol = _SgnChem.MolFromSmiles(s)
                if mol is None:
                    continue
                cfp = _mgen.GetCountFingerprintAsNumPy(mol)
                fp_u8 = _sgn_np.clip(cfp, 0, 255).astype(_sgn_np.uint8)
                maccs = _sgn_np.asarray(_SgnMACCS.GenMACCSKeys(mol), dtype=_sgn_np.float32)[:_SGN_MACCS_DIM]
                mh = _SgnChem.AddHs(mol)
                cts = {el: 0 for el in _elem_list}
                for at in mh.GetAtoms():
                    if at.GetSymbol() in cts:
                        cts[at.GetSymbol()] += 1
                nC, nH, nO, nN = cts["C"], cts["H"], cts["O"], cts["N"]
                nS, nP, nF, nCl, nBr, nI = cts["S"], cts["P"], cts["F"], cts["Cl"], cts["Br"], cts["I"]
                dbe_v = nC - (nH + nF + nCl + nBr + nI) / 2.0 + nN / 2.0 + 1.0
                mw = _SgnDesc.ExactMolWt(mol)
                d20 = _sgn_np.array([
                    mw / 1000.0, _SgnDesc.MolLogP(mol) / 10.0, _SgnDesc.TPSA(mol) / 200.0,
                    _SgnRDMD.CalcFractionCSP3(mol), _SgnRDMD.CalcNumRings(mol) / 10.0,
                    _SgnRDMD.CalcNumAromaticRings(mol) / 6.0, _SgnRDMD.CalcNumAliphaticRings(mol) / 6.0,
                    _SgnRDMD.CalcNumHBD(mol) / 10.0, _SgnRDMD.CalcNumHBA(mol) / 15.0,
                    _SgnRDMD.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0,
                    dbe_v / 20.0, nO / max(nC, 1), nN / max(nC, 1),
                    float(nN > 0), float(nS > 0), float(nP > 0), float(nF > 0), float(nCl > 0),
                    len(_SgnChem.FindMolChiralCenters(mol, includeUnassigned=True)) / 15.0,
                ], dtype=_sgn_np.float32)
                md = _sgn_np.nan_to_num(_sgn_np.concatenate([maccs, d20]), nan=0.0).astype(_sgn_np.float16)
                et = _sgn_np.empty(11, dtype=_sgn_np.float32)
                et[:10] = _sgn_np.array([cts[el] for el in _elem_list], dtype=_sgn_np.float32) / _elem_scales
                et[10] = dbe_v / 20.0
                eb = _sgn_np.array([float(nN > 0), float(nS > 0), float(nP > 0), float(nF > 0), float(nCl > 0), float(nBr > 0)], dtype=_sgn_np.float32)
                smi_ok.append(s)
                fp_l.append(fp_u8)
                md_l.append(md)
                el_l.append(_sgn_np.concatenate([et, eb]))
                mass_l.append(mw)
            if smi_ok:
                fp_arr = _sgn_np.stack(fp_l)
                md_arr = _sgn_np.stack(md_l)
                for b_s in range(0, len(smi_ok), 256):
                    b_e = min(b_s + 256, len(smi_ok))
                    mf = _sgn_torch.cat([
                        _sgn_torch.log1p(_sgn_torch.from_numpy(fp_arr[b_s:b_e]).to(device).float()),
                        _sgn_torch.from_numpy(md_arr[b_s:b_e]).to(device).float(),
                    ], dim=-1)
                    with _sgn_torch.autocast("cuda", dtype=_sgn_torch.float16) if device.type == "cuda" else _sgn_torch.no_grad():
                        zm = model.encode_molecules(mf).cpu().numpy()
                    for j in range(b_e - b_s):
                        idx_g = b_s + j
                        otf_cache[smi_ok[idx_g]] = (zm[j], (fp_arr[idx_g] > 0).astype(_sgn_np.float32), el_l[idx_g], mass_l[idx_g])
            return otf_cache

        def _ik14(smi: str) -> str:
            mol = _SgnChem.MolFromSmiles(smi)
            return _SgnChem.MolToInchiKey(mol)[:14] if mol is not None else smi

        if not apply_to_sub:
            # Fast-commit dry run on first 20 test molecules
            n_win_hits = 0
            for mi in range(n_m):
                if not has_spec[mi]:
                    continue
                qm = q_obs_mass[mi]
                tol = qm * 10e-6
                lo = int(_sgn_np.searchsorted(pool_masses, qm - tol, side="left"))
                hi = int(_sgn_np.searchsorted(pool_masses, qm + tol, side="right"))
                if hi > lo:
                    n_win_hits += 1
                    w_z = pool_z[lo:hi].astype(_sgn_np.float32)
                    _ = w_z @ z_spec[mi]
            audit.update(status="dry_run_ok", n_mols=n_m, n_win_hits=n_win_hits, elapsed_s=round(_sgn_time.monotonic() - t0, 1))
            return audit

        counts = {"total": n_m, "changed": 0, "c1_locked2": 0, "c1_locked1": 0, "c2_open": 0, "injected": 0}
        new_smiles_col = []
        for mi, mid in enumerate(target_mids):
            cur_list = [s for s in sub_df.loc[mi, "smiles"].split(";") if s][:25]
            if (not has_spec[mi]) or (_sgn_time.monotonic() - t0 > cap_s):
                new_smiles_col.append(";".join(cur_list))
                continue

            qm = q_obs_mass[mi]
            tol = qm * 10e-6
            lo = int(_sgn_np.searchsorted(pool_masses, qm - tol, side="left"))
            hi = int(_sgn_np.searchsorted(pool_masses, qm + tol, side="right"))
            lib_m = lib_max_map.get(mid, 0.0)

            # Score ±10ppm pool window
            pool_scores = _sgn_np.empty(0, dtype=_sgn_np.float32)
            if hi > lo:
                w_z = pool_z[lo:hi].astype(_sgn_np.float32)
                s_cos = w_z @ z_spec[mi]
                w_fp = _sgn_np.unpackbits(pool_fp[lo:hi], axis=-1).astype(_sgn_np.float32)
                iw = w_fp @ fp_prob[mi]
                s_fp = iw / (w_fp.sum(axis=1) + fp_prob[mi].sum() - iw + 1e-6)
                w_el = pool_el[lo:hi].astype(_sgn_np.float32)
                s_el = -_sgn_np.mean(_sgn_np.abs(w_el[:, :11] - elem_p[mi]), axis=1) - 0.5 * _sgn_np.mean(_sgn_np.abs(w_el[:, 11:] - elem_b[mi]), axis=1)
                abs_ppm = _sgn_np.abs(pool_masses[lo:hi] - qm) / qm * 1e6
                pool_scores = (
                    _SGN_W_COS * s_cos + _SGN_W_FP * s_fp + _SGN_W_ELEM * s_el
                    + _SGN_W_NPCORE * pool_npcore[lo:hi] + _SGN_W_NSRC * pool_nsrc[lo:hi]
                    - _SGN_W_PPM * (abs_ppm / 10.0)
                ).astype(_sgn_np.float32)

            # Score existing candidates
            cur_iks = [_ik14(s) for s in cur_list]
            miss_otf = [s for s, ik in zip(cur_list, cur_iks) if ik not in key_to_pidx]
            if miss_otf:
                _score_otf_batch(miss_otf)

            cur_scores = []
            for s, ik in zip(cur_list, cur_iks):
                if ik in key_to_pidx:
                    pi = key_to_pidx[ik]
                    sc_c = float(pool_z[pi].astype(_sgn_np.float32) @ z_spec[mi])
                    fp_v = _sgn_np.unpackbits(pool_fp[pi]).astype(_sgn_np.float32)
                    iw_v = float(fp_v @ fp_prob[mi])
                    sc_f = iw_v / (float(fp_v.sum()) + float(fp_prob[mi].sum()) - iw_v + 1e-6)
                    el_v = pool_el[pi].astype(_sgn_np.float32)
                    sc_e = float(-_sgn_np.mean(_sgn_np.abs(el_v[:11] - elem_p[mi])) - 0.5 * _sgn_np.mean(_sgn_np.abs(el_v[11:] - elem_b[mi])))
                    ppm_v = abs(pool_masses[pi] - qm) / qm * 1e6
                    cur_scores.append(_SGN_W_COS * sc_c + _SGN_W_FP * sc_f + _SGN_W_ELEM * sc_e + _SGN_W_NPCORE * float(pool_npcore[pi]) + _SGN_W_NSRC * float(pool_nsrc[pi]) - _SGN_W_PPM * (ppm_v / 10.0))
                elif s in otf_cache:
                    zm, fp_v, el_v, mw = otf_cache[s]
                    sc_c = float(zm @ z_spec[mi])
                    iw_v = float(fp_v @ fp_prob[mi])
                    sc_f = iw_v / (float(fp_v.sum()) + float(fp_prob[mi].sum()) - iw_v + 1e-6)
                    sc_e = float(-_sgn_np.mean(_sgn_np.abs(el_v[:11] - elem_p[mi])) - 0.5 * _sgn_np.mean(_sgn_np.abs(el_v[11:] - elem_b[mi])))
                    ppm_v = abs(mw - qm) / qm * 1e6
                    cur_scores.append(_SGN_W_COS * sc_c + _SGN_W_FP * sc_f + _SGN_W_ELEM * sc_e - _SGN_W_PPM * (ppm_v / 10.0))
                else:
                    cur_scores.append(-1e6)

            valid_sc = [x for x in cur_scores if x > -1e5]
            mu = float(_sgn_np.mean(valid_sc)) if valid_sc else 0.0
            sd = float(_sgn_np.std(valid_sc)) if len(valid_sc) > 1 else 1.0
            sd = max(sd, 1e-3)

            if lib_m >= 0.75:
                lock_n, gamma, w_sgn = 2, 1.5, 0.8
                counts["c1_locked2"] += 1
            elif lib_m >= 0.55:
                lock_n, gamma, w_sgn = 1, 1.5, 1.2
                counts["c1_locked1"] += 1
            else:
                lock_n, gamma, w_sgn = 0, 1.2, 1.5
                counts["c2_open"] += 1

            locked = cur_list[:lock_n]
            seen_ik = set(_ik14(s) for s in locked)
            cands = []
            for r_idx in range(lock_n, len(cur_list)):
                s, ik, sc = cur_list[r_idx], cur_iks[r_idx], cur_scores[r_idx]
                if ik in seen_ik:
                    continue
                seen_ik.add(ik)
                z = (sc - mu) / sd if sc > -1e5 else -3.0
                cands.append((-gamma * _sgn_math.log(r_idx + 1) + w_sgn * z, -r_idx, s, False))

            if len(pool_scores) > 0:
                top_pool_ord = _sgn_np.argsort(-pool_scores)[:25]
                for p_rank, loc_i in enumerate(top_pool_ord):
                    pi = lo + int(loc_i)
                    pk = pool_keys[pi]
                    if pk in seen_ik:
                        continue
                    seen_ik.add(pk)
                    z = (float(pool_scores[loc_i]) - mu) / sd
                    base_r = 12 if (lock_n == 0 and p_rank < 3) else 26
                    cands.append((-gamma * _sgn_math.log(base_r) + w_sgn * z, -(100 + p_rank), pool_smiles[pi], True))

            cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
            final_list = locked + [t[2] for t in cands[: max(0, 25 - lock_n)]]
            if final_list != cur_list:
                counts["changed"] += 1
                counts["injected"] += sum(1 for t in cands[: max(0, 25 - lock_n)] if t[3])
            new_smiles_col.append(";".join(final_list[:25]))

        sub_df["smiles"] = new_smiles_col
        tmp = sub_path.with_name("submission.csv.sgn_" + _sgn_uuid.uuid4().hex)
        sub_df.to_csv(tmp, index=False)
        _sgn_os.replace(tmp, sub_path)
        audit.update(status="applied", counts=counts, elapsed_s=round(_sgn_time.monotonic() - t0, 1))
    except Exception as exc:
        if parent_bytes is not None:
            sub_path.write_bytes(parent_bytes)
        audit.update(status="failed_closed", exception=repr(exc)[:400], elapsed_s=round(_sgn_time.monotonic() - t0, 1))

    try:
        (work / "sgn_v1_audit.json").write_text(_sgn_json.dumps(audit, indent=2, default=str))
    except Exception:
        pass
    return audit


if "ROOT" in globals() and _SGN_ON:
    _sgn_left = 8.7 * 3600 - (_sgn_time.time() - float(globals().get("NB_T0", _sgn_time.time())))
    _sgn_test = str(COMP / "test.parquet") if "COMP" in globals() else _sgn_find("test.parquet")
    if bool(globals().get("PIPELINE_DONE")):
        if _sgn_left < 600:
            print(f"[sgn-v1] skipped: session time guard ({_sgn_left:.0f}s left)", flush=True)
        else:
            _sgn_audit = _sgn_run(str(ROOT), _sgn_test, apply_to_sub=True, cap_s=min(_SGN_CAP_S, _sgn_left - 300))
            print("[sgn-v1]", _sgn_json.dumps(_sgn_audit), flush=True)
    else:
        _sgn_audit = _sgn_run(str(ROOT), _sgn_test, apply_to_sub=False)
        print("[sgn-v1] commit dry run ok:" if _sgn_audit.get("status") == "dry_run_ok" else "[sgn-v1] commit dry run FAILED:", _sgn_json.dumps(_sgn_audit), flush=True)
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = SRC_DIR / SRC_NB
    meta_path = SRC_DIR / "kernel-metadata.json"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Find Cell 36 (FR 3-25 after P5) and insert right after it
    insert_idx = -1
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if "fr3to25_audit.json" in src:
            insert_idx = i + 1
            break
    assert insert_idx > 0, "Could not locate FR 3-25 cell in 0.505 notebook"

    ast.parse(OVERLAY_CODE)
    new_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["## SpecGraphNet-v1 + `np_superpool_v1` (Class-2/3 Enrichment & Rerank)\n"],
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

    (OUT_DIR / OUT_NB).write_text(json.dumps(nb, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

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
    print(f"[build] Built {OUT_DIR / OUT_NB} (inserted after cell {insert_idx - 1}, total cells={len(nb['cells'])})")


if __name__ == "__main__":
    main()
