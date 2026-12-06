"""SpecGraphNet-v3 Colab TPU V6E1 / torch_xla / CUDA / CPU Trainer.

3-tier hard-negative batch sampler (40% same-formula/±0.02 Da, 40% ±0.5 Da, 20% random),
exact float32 peak defects, stereo-free multi-FP ResMLP, MS/MS augmentations, and static-shape eval.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from casmi.specgraphnet_v3 import (
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    SpecGraphNetV3,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
)


def load_val_split(cache: Path, npz_name: str, c_r2: np.ndarray, c_r3_pk: np.ndarray, c_ap_pk: np.ndarray, c_md: np.ndarray) -> dict[str, Any]:
    vq = np.load(cache / npz_name, allow_pickle=False)
    nq = int(vq["n_q"])
    win_flat, win_off = vq["win_flat"], vq["win_offsets"]
    return {
        "n_q": nq,
        "q_mz": vq["q_peaks_mz"].astype(np.float32),
        "q_it": vq["q_peaks_it_u16"],
        "q_meta": vq["q_meta"].astype(np.float32),
        "q_add": vq["q_add"].astype(np.int64),
        "q_plen": vq["q_plen"].astype(np.int64),
        "q_svalid": vq["q_svalid"].astype(bool),
        "q_windows": [win_flat[win_off[i] : win_off[i + 1]] for i in range(nq)],
        "q_true_local": vq["q_true_local"].tolist(),
        "c_r2": c_r2,
        "c_r3_pk": c_r3_pk,
        "c_ap_pk": c_ap_pk,
        "c_md": c_md,
    }


def augment_spectra_v3(b_mz: torch.Tensor, b_it: torch.Tensor, b_mt: torch.Tensor, b_pl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p = b_mz.shape[-1]
    pos = torch.arange(p, device=b_mz.device).view(1, 1, p)
    valid = pos < b_pl.unsqueeze(-1)
    it_f = (b_it.float() / 65535.0) * torch.exp(torch.randn_like(b_mz) * 0.25)
    it_f = torch.where(valid, it_f, torch.zeros_like(it_f))
    max_it = it_f.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    aug_it = torch.round((it_f / max_it).clamp(0.0, 1.0) * 65535.0)
    ppm = 1.0 + torch.randn(b_mt.shape[0], b_mt.shape[1], 1, device=b_mt.device) * 5e-6
    aug_mz = torch.where(valid, b_mz * ppm, torch.zeros_like(b_mz))
    aug_mt = b_mt.clone()
    aug_mt[..., 0:2] = aug_mt[..., 0:2] * ppm
    return aug_mz, aug_it, aug_mt


@torch.no_grad()
def encode_candidates_padded(
    model: SpecGraphNetV3,
    c_r2: np.ndarray,
    c_r3_pk: np.ndarray,
    c_ap_pk: np.ndarray,
    c_md: np.ndarray,
    device: torch.device,
    autocast_ctx,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    nc = len(c_r2)
    if nc == 0:
        return np.zeros((0, 512), dtype=np.float32)
    pad_c = ((nc + batch_size - 1) // batch_size) * batch_size
    cz_l = []
    for st in range(0, pad_c, batch_size):
        ed = min(st + batch_size, nc)
        cur = ed - st
        r2_b = np.zeros((batch_size, c_r2.shape[1]), dtype=np.uint8)
        r3_b = np.zeros((batch_size, c_r3_pk.shape[1] * 8), dtype=np.uint8)
        ap_b = np.zeros((batch_size, c_ap_pk.shape[1] * 8), dtype=np.uint8)
        md_b = np.zeros((batch_size, c_md.shape[1]), dtype=np.float16)
        if cur > 0:
            r2_b[:cur] = c_r2[st:ed]
            r3_b[:cur] = np.unpackbits(c_r3_pk[st:ed], axis=-1)
            ap_b[:cur] = np.unpackbits(c_ap_pk[st:ed], axis=-1)
            md_b[:cur] = c_md[st:ed]
        mf, _, _ = expand_mol_feat_v3_torch(
            torch.from_numpy(r2_b).to(device), torch.from_numpy(r3_b).to(device),
            torch.from_numpy(ap_b).to(device), torch.from_numpy(md_b).to(device),
        )
        with autocast_ctx():
            cz_l.append(model.encode_molecules(mf).float().cpu().numpy())
    return np.concatenate(cz_l, axis=0)[:nc]


@torch.no_grad()
def evaluate_split(
    model: SpecGraphNetV3,
    val_data: dict[str, Any],
    cand_z: np.ndarray,
    device: torch.device,
    autocast_ctx,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    nq = val_data["n_q"]
    pad_q = ((nq + batch_size - 1) // batch_size) * batch_size
    q_mz = np.zeros((pad_q, MAX_SPECTRA, MAX_PEAKS), dtype=np.float32)
    q_it = np.zeros((pad_q, MAX_SPECTRA, MAX_PEAKS), dtype=np.int32)
    q_mt = np.zeros((pad_q, MAX_SPECTRA, META_DIM), dtype=np.float32)
    q_ad = np.zeros((pad_q, MAX_SPECTRA), dtype=np.int64)
    q_pl = np.zeros((pad_q, MAX_SPECTRA), dtype=np.int64)
    q_sv = np.zeros((pad_q, MAX_SPECTRA), dtype=bool)
    q_mz[:nq] = val_data["q_mz"]
    q_it[:nq] = val_data["q_it"].astype(np.int32)
    q_mt[:nq] = val_data["q_meta"]
    q_ad[:nq] = val_data["q_add"]
    q_pl[:nq] = val_data["q_plen"]
    q_sv[:nq] = val_data["q_svalid"]

    z_spec_l = []
    for st in range(0, pad_q, batch_size):
        ed = st + batch_size
        t_mz = torch.from_numpy(q_mz[st:ed]).to(device)
        t_it = torch.from_numpy(q_it[st:ed]).to(device)
        t_mt = torch.from_numpy(q_mt[st:ed]).to(device)
        t_ad = torch.from_numpy(q_ad[st:ed]).to(device)
        t_pl = torch.from_numpy(q_pl[st:ed]).to(device)
        t_sv = torch.from_numpy(q_sv[st:ed]).to(device)
        t_pk = expand_peaks_v3_torch(t_mz, t_it, t_mt, t_pl)
        with autocast_ctx():
            out = model.encode_spectra(t_pk, t_mt, t_ad, t_pl, t_sv)
        z_spec_l.append(out["z_spec"].float().cpu().numpy())
    z_spec = np.concatenate(z_spec_l, axis=0)[:nq]

    mrr25 = top1 = rec25 = 0.0
    evaluated = 0
    for qi in range(nq):
        t_loc, win = val_data["q_true_local"][qi], val_data["q_windows"][qi]
        if t_loc < 0 or len(win) == 0:
            continue
        evaluated += 1
        t_pos = int(np.flatnonzero(win == t_loc)[0])
        sc = cand_z[win] @ z_spec[qi]
        rank = int(np.sum(sc > sc[t_pos])) + 1
        if rank == 1:
            top1 += 1.0
        if rank <= 25:
            rec25 += 1.0
            mrr25 += 1.0 / rank
    denom = max(1, evaluated)
    return {
        "evaluated": evaluated,
        "cos_mrr25": round(mrr25 / denom, 5),
        "cos_top1": round(top1 / denom, 5),
        "cos_rec25": round(rec25 / denom, 5),
    }


def sample_epoch_batches_v3(
    n_mol: int,
    is_np: np.ndarray,
    mono_mass: np.ndarray,
    formula_hash: np.ndarray,
    epoch_mols: int,
    batch_size: int,
    rng: np.random.Generator,
    has_ce: np.ndarray | None = None,
    formula_frac: float = 0.40,
    is_polish: bool = False,
) -> list[np.ndarray]:
    """3-tier sampler with optional CE-aware CASMI/external curriculum and configurable formula_frac."""
    if has_ce is not None:
        np_ce = np.flatnonzero((is_np == 1) & has_ce)
        non_ce = np.flatnonzero((is_np == 0) & has_ce)
        ext_noce = np.flatnonzero(~has_ce)
        f_np, f_non = (0.60, 0.35) if is_polish else (0.50, 0.30)
        n_np_ce = int(epoch_mols * f_np)
        n_non_ce = int(epoch_mols * f_non)
        n_ext = epoch_mols - n_np_ce - n_non_ce
        parts = []
        for idx_arr, take in ((np_ce, n_np_ce), (non_ce, n_non_ce), (ext_noce, n_ext)):
            if take > 0:
                src = idx_arr if len(idx_arr) > 0 else np.arange(n_mol, dtype=np.int64)
                parts.append(rng.choice(src, size=take, replace=(len(src) < take)))
        pool = np.concatenate(parts)
    else:
        np_idx, non_idx = np.flatnonzero(is_np == 1), np.flatnonzero(is_np == 0)
        n_np = int(epoch_mols * 0.65)
        pool = np.concatenate([
            rng.choice(np_idx, size=n_np, replace=(len(np_idx) < n_np)) if len(np_idx) else np.array([], dtype=np.int64),
            rng.choice(non_idx, size=epoch_mols - n_np, replace=(len(non_idx) < epoch_mols - n_np)) if len(non_idx) else np.arange(epoch_mols) % n_mol,
        ])
    rng.shuffle(pool)
    n_f = int(len(pool) * formula_frac)
    mass_frac = 0.50 if formula_frac <= 0.30 else 0.40
    n_m = min(len(pool) - n_f, int(len(pool) * mass_frac))
    part_f, part_m, part_r = pool[:n_f], pool[n_f : n_f + n_m], pool[n_f + n_m :]

    f_keys = np.lexsort((mono_mass[part_f] + rng.normal(0.0, 0.01, size=len(part_f)), formula_hash[part_f]))
    part_f = part_f[f_keys]
    part_m = part_m[np.argsort(mono_mass[part_m] + rng.normal(0.0, 0.5, size=len(part_m)))]

    batches = [
        part[b * batch_size : (b + 1) * batch_size]
        for part in (part_f, part_m, part_r)
        for b in range(len(part) // batch_size)
    ]
    rng.shuffle(batches)
    return batches


def fmt_dur(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def compute_step_train_flops(
    batch_size: int,
    n_specs: int,
    max_peaks: int = 127,
    d_model: int = 512,
    peak_layers: int = 6,
    fusion_layers: int = 2,
    mol_hidden: int = 1024,
    mol_blocks: int = 4,
    bucket_specs: list[tuple[int, int]] | None = None,
) -> float:
    """Analytical 3x (fwd + 2x bwd) FLOPs for one SpecGraphNetV3 training step."""
    l_f = MAX_SPECTRA + 1
    specs_list = bucket_specs if bucket_specs is not None else [(n_specs, max_peaks)]
    peak_fwd = 0
    for m_b, mp in specs_list:
        l_p = mp + 1
        peak_fwd += 2 * m_b * mp * 104 * d_model + peak_layers * (
            24 * m_b * l_p * d_model * d_model + 4 * m_b * l_p * l_p * d_model
        )
    fusion_fwd = fusion_layers * (
        24 * batch_size * l_f * d_model * d_model + 4 * batch_size * l_f * l_f * d_model
    )
    mol_fwd = 2 * batch_size * (
        8378 * mol_hidden
        + 2 * mol_blocks * mol_hidden * mol_hidden
        + mol_hidden * d_model
        + d_model * d_model
        + d_model * 1024
        + 1024 * 4096
        + d_model * 1024
        + 1024 * 2048
        + d_model * 256
        + batch_size * d_model
    )
    return 3.0 * float(peak_fwd + fusion_fwd + mol_fwd)


def trim_peaks_to_127(
    p_mz: torch.Tensor,
    p_it: torch.Tensor,
    p_pl: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop the single weakest peak when peak_len==128 so L = 1 + 127 = 128 aligns with Cutlass/TPU tiles."""
    if p_mz.shape[-1] <= 127:
        return p_mz, p_it, p_pl
    full_mask = p_pl >= 128
    masked_it = torch.where(full_mask.unsqueeze(-1), p_it, 70000)
    min_idx = masked_it.argmin(dim=-1, keepdim=True)
    last_mz = p_mz[..., 127:128].clone()
    last_it = p_it[..., 127:128].clone()
    p_mz = p_mz.scatter(-1, min_idx, last_mz)[..., :127]
    p_it = p_it.scatter(-1, min_idx, last_it)[..., :127]
    return p_mz, p_it, p_pl.clamp(max=127)


class CompiledTrainStep(nn.Module):
    def __init__(
        self,
        base: SpecGraphNetV3,
        packed: bool,
        max_peaks: int = 127,
        hard_margin: float = 0.15,
        w_r2: float = 1.5,
        w_r3: float = 1.0,
        w_elem: float = 0.3,
    ) -> None:
        super().__init__()
        self.base = base
        self.packed = packed
        self.max_peaks = max_peaks
        self.hard_margin = hard_margin
        self.w_r2 = w_r2
        self.w_r3 = w_r3
        self.w_elem = w_elem

    def forward(
        self,
        p_mz: torch.Tensor,
        p_it: torch.Tensor,
        p_mt: torch.Tensor,
        p_ad: torch.Tensor,
        p_pl: torch.Tensor,
        slot_or_sv: torch.Tensor,
        b_sv: torch.Tensor,
        b_r2: torch.Tensor,
        b_r3: torch.Tensor,
        b_ap: torch.Tensor,
        b_md: torch.Tensor,
        b_et: torch.Tensor,
        b_eb: torch.Tensor,
        b_fh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.packed:
            if self.max_peaks == 127:
                p_mz, p_it, p_pl = trim_peaks_to_127(p_mz, p_it, p_pl)
            p_mz, p_it, p_mt = augment_spectra_v3(p_mz.unsqueeze(0), p_it.unsqueeze(0), p_mt.unsqueeze(0), p_pl.unsqueeze(0))
            p_pk = expand_peaks_v3_torch(p_mz, p_it, p_mt, p_pl.unsqueeze(0)).squeeze(0)
            p_mt = p_mt.squeeze(0)
            b_mf, b_r2b, b_r3b = expand_mol_feat_v3_torch(b_r2, b_r3, b_ap, b_md)
            out = self.base.forward_packed(p_pk, p_mt, p_ad, p_pl, slot_or_sv, b_sv, b_mf)
        else:
            if self.max_peaks == 127:
                p_mz, p_it, p_pl = trim_peaks_to_127(p_mz, p_it, p_pl)
            p_mz, p_it, p_mt = augment_spectra_v3(p_mz, p_it, p_mt, p_pl)
            p_pk = expand_peaks_v3_torch(p_mz, p_it, p_mt, p_pl)
            b_mf, b_r2b, b_r3b = expand_mol_feat_v3_torch(b_r2, b_r3, b_ap, b_md)
            out = self.base.forward(p_pk, p_mt, p_ad, p_pl, b_sv, b_mf)
        losses = self.base.compute_losses(
            out, b_r2b, b_r3b, b_et, b_eb, formula_hash=b_fh,
            hard_margin=self.hard_margin, w_r2=self.w_r2, w_r3=self.w_r3, w_elem=self.w_elem,
        )
        return losses["total"], losses["clip"], losses["r2_tan"]


class CompiledBucketedTrainStep(nn.Module):
    def __init__(
        self,
        base: SpecGraphNetV3,
        max_peaks: int = 127,
        hard_margin: float = 0.15,
        w_r2: float = 1.5,
        w_r3: float = 1.0,
        w_elem: float = 0.3,
    ) -> None:
        super().__init__()
        self.base = base
        self.max_peaks = max_peaks
        self.hard_margin = hard_margin
        self.w_r2 = w_r2
        self.w_r3 = w_r3
        self.w_elem = w_elem

    def forward(
        self,
        mz0, it0, mt0, ad0, pl0,
        mz1, it1, mt1, ad1, pl1,
        mz2, it2, mt2, ad2, pl2,
        slot_idx, b_sv, b_r2, b_r3, b_ap, b_md, b_et, b_eb, b_fh,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.max_peaks == 127:
            mz2, it2, pl2 = trim_peaks_to_127(mz2, it2, pl2)
        buckets_in = ((mz0, it0, mt0, ad0, pl0), (mz1, it1, mt1, ad1, pl1), (mz2, it2, mt2, ad2, pl2))
        buckets_pk = []
        for mz, it, mt, ad, pl in buckets_in:
            amz, ait, amt = augment_spectra_v3(mz.unsqueeze(0), it.unsqueeze(0), mt.unsqueeze(0), pl.unsqueeze(0))
            apk = expand_peaks_v3_torch(amz, ait, amt, pl.unsqueeze(0)).squeeze(0)
            buckets_pk.append((apk, amt.squeeze(0), ad, pl))
        b_mf, b_r2b, b_r3b = expand_mol_feat_v3_torch(b_r2, b_r3, b_ap, b_md)
        out = self.base.forward_bucketed(buckets_pk, slot_idx, b_sv, b_mf)
        losses = self.base.compute_losses(
            out, b_r2b, b_r3b, b_et, b_eb, formula_hash=b_fh,
            hard_margin=self.hard_margin, w_r2=self.w_r2, w_r3=self.w_r3, w_elem=self.w_elem,
        )
        return losses["total"], losses["clip"], losses["r2_tan"]


def gather_batch_bucketed_v3(
    mol_ids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, spec_start, spec_count,
    peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr, rng,
    caps: tuple[int, int, int], pin_memory: bool = False, unpack_on_cpu: bool = False,
):
    """Gather batch into 3 static peak-length buckets: (<=31, 32..63, >63) with overflow spillover."""
    m0, m1, m2 = caps
    m_tot = m0 + m1 + m2
    b = len(mol_ids)
    ks = np.empty(b, dtype=np.int64)
    chosen_list: list[np.ndarray] = []
    for bi, mid in enumerate(mol_ids):
        st, cnt = int(spec_start[mid]), int(spec_count[mid])
        k = int(rng.integers(1, min(MAX_SPECTRA, cnt) + 1))
        ks[bi] = k
        if cnt <= MAX_SPECTRA:
            chosen = np.arange(st, st + cnt)
            if k < cnt:
                chosen = rng.choice(chosen, size=k, replace=False)
        else:
            all_s, pols = np.arange(st, st + cnt), pol_arr[st : st + cnt]
            pos_s, neg_s = all_s[pols > 0], all_s[pols < 0]
            if k >= 2 and len(pos_s) > 0 and len(neg_s) > 0:
                chosen_l = [int(rng.choice(pos_s)), int(rng.choice(neg_s))]
                if k > 2:
                    rest = all_s[(all_s != chosen_l[0]) & (all_s != chosen_l[1])]
                    chosen_l.extend(int(x) for x in rng.choice(rest, size=k - 2, replace=False))
                chosen = np.array(chosen_l, dtype=np.int64)
            else:
                chosen = rng.choice(all_s, size=k, replace=False)
        chosen_list.append(chosen)

    # Trim if total > m_tot or long (>63) > m2
    def _long_count():
        return sum(int((plen_arr[ch] > 63).sum()) for ch in chosen_list)

    excess_tot = int(ks.sum()) - m_tot
    if excess_tot > 0:
        multi_idx = np.flatnonzero(ks > 1)
        rng.shuffle(multi_idx)
        for bi in multi_idx:
            if excess_tot <= 0:
                break
            take = min(excess_tot, int(ks[bi]) - 1)
            if take > 0:
                chosen_list[bi] = chosen_list[bi][:-take]
                ks[bi] -= take
                excess_tot -= take

    excess_long = _long_count() - m2
    if excess_long > 0:
        multi_idx = np.flatnonzero(ks > 1)
        rng.shuffle(multi_idx)
        for bi in multi_idx:
            if excess_long <= 0:
                break
            ch = chosen_list[bi]
            pls = plen_arr[ch]
            long_pos = np.flatnonzero(pls > 63)
            if len(long_pos) > 0 and len(ch) > 1:
                drop_n = min(excess_long, len(long_pos), len(ch) - 1)
                keep = np.ones(len(ch), dtype=bool)
                keep[long_pos[:drop_n]] = False
                chosen_list[bi] = ch[keep]
                ks[bi] -= drop_n
                excess_long -= drop_n

    widths = (31, 63, MAX_PEAKS)
    offsets = (0, m0, m0 + m1)
    b_mz = [np.zeros((cap, w), dtype=np.float32) for cap, w in zip(caps, widths)]
    b_it = [np.zeros((cap, w), dtype=np.int32) for cap, w in zip(caps, widths)]
    b_mt = [np.zeros((cap, META_DIM), dtype=np.float32) for cap in caps]
    b_ad = [np.zeros((cap,), dtype=np.int64) for cap in caps]
    b_pl = [np.zeros((cap,), dtype=np.int64) for cap in caps]
    ptrs = [0, 0, 0]
    slot_idx = np.full((b, MAX_SPECTRA), m_tot, dtype=np.int64)
    b_sv = np.zeros((b, MAX_SPECTRA), dtype=bool)

    # Strict priority placement: long (>63) -> b2; mid (32..63) -> b1/b2; short (<=31) -> b0/b1/b2
    items_by_tier: list[list[tuple[int, int, int]]] = [[], [], []]
    for bi, ch in enumerate(chosen_list):
        for sj, sid in enumerate(ch):
            plv = int(plen_arr[sid])
            tier = 2 if plv > 63 else (1 if plv > 31 else 0)
            items_by_tier[tier].append((bi, sj, int(sid)))

    for tier in (2, 1, 0):
        for bi, sj, sid in items_by_tier[tier]:
            if tier == 2:
                tgt = 2 if ptrs[2] < caps[2] else -1
            elif tier == 1:
                tgt = 1 if ptrs[1] < caps[1] else (2 if ptrs[2] < caps[2] else -1)
            else:
                tgt = 0 if ptrs[0] < caps[0] else (1 if ptrs[1] < caps[1] else (2 if ptrs[2] < caps[2] else -1))
            if tgt < 0:
                continue
            idx = ptrs[tgt]
            w = widths[tgt]
            b_mz[tgt][idx] = peaks_mz[sid, :w]
            b_it[tgt][idx] = peaks_it[sid, :w].astype(np.int32)
            b_mt[tgt][idx] = meta_arr[sid]
            b_ad[tgt][idx] = add_arr[sid]
            b_pl[tgt][idx] = min(int(plen_arr[sid]), w)
            slot_idx[bi, sj] = offsets[tgt] + idx
            b_sv[bi, sj] = True
            ptrs[tgt] += 1

    r3_arr = np.unpackbits(r3_pk[mol_ids], axis=-1) if unpack_on_cpu else np.array(r3_pk[mol_ids], dtype=np.uint8)
    ap_arr = np.unpackbits(ap_pk[mol_ids], axis=-1) if unpack_on_cpu else np.array(ap_pk[mol_ids], dtype=np.uint8)
    tensors = (
        torch.from_numpy(b_mz[0]), torch.from_numpy(b_it[0]), torch.from_numpy(b_mt[0]), torch.from_numpy(b_ad[0]), torch.from_numpy(b_pl[0]),
        torch.from_numpy(b_mz[1]), torch.from_numpy(b_it[1]), torch.from_numpy(b_mt[1]), torch.from_numpy(b_ad[1]), torch.from_numpy(b_pl[1]),
        torch.from_numpy(b_mz[2]), torch.from_numpy(b_it[2]), torch.from_numpy(b_mt[2]), torch.from_numpy(b_ad[2]), torch.from_numpy(b_pl[2]),
        torch.from_numpy(slot_idx), torch.from_numpy(b_sv),
        torch.from_numpy(np.array(r2_u8[mol_ids], dtype=np.uint8)),
        torch.from_numpy(r3_arr),
        torch.from_numpy(ap_arr),
        torch.from_numpy(np.array(md_fp16[mol_ids], dtype=np.float16)),
        torch.from_numpy(np.array(elem_t[mol_ids], dtype=np.float32)),
        torch.from_numpy(np.array(elem_b[mol_ids], dtype=np.float32)),
        torch.from_numpy(fhash[mol_ids]),
    )
    if pin_memory:
        return tuple(t.pin_memory() for t in tensors)
    return tensors


def gather_batch_packed_v3(
    mol_ids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, spec_start, spec_count,
    peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr, rng, m_packed: int, pin_memory: bool = False,
):
    b = len(mol_ids)
    ks = np.empty(b, dtype=np.int64)
    chosen_list: list[np.ndarray] = []
    for bi, mid in enumerate(mol_ids):
        st, cnt = int(spec_start[mid]), int(spec_count[mid])
        k = int(rng.integers(1, min(MAX_SPECTRA, cnt) + 1))
        ks[bi] = k
        if cnt <= MAX_SPECTRA:
            chosen = np.arange(st, st + cnt)
            if k < cnt:
                chosen = rng.choice(chosen, size=k, replace=False)
        else:
            all_s, pols = np.arange(st, st + cnt), pol_arr[st : st + cnt]
            pos_s, neg_s = all_s[pols > 0], all_s[pols < 0]
            if k >= 2 and len(pos_s) > 0 and len(neg_s) > 0:
                chosen_l = [int(rng.choice(pos_s)), int(rng.choice(neg_s))]
                if k > 2:
                    rest = all_s[(all_s != chosen_l[0]) & (all_s != chosen_l[1])]
                    chosen_l.extend(int(x) for x in rng.choice(rest, size=k - 2, replace=False))
                chosen = np.array(chosen_l, dtype=np.int64)
            else:
                chosen = rng.choice(all_s, size=k, replace=False)
        chosen_list.append(chosen)

    excess = int(ks.sum()) - m_packed
    if excess > 0:
        multi_idx = np.flatnonzero(ks > 1)
        rng.shuffle(multi_idx)
        for bi in multi_idx:
            if excess <= 0:
                break
            take = min(excess, int(ks[bi]) - 1)
            if take > 0:
                chosen_list[bi] = chosen_list[bi][:-take]
                ks[bi] -= take
                excess -= take

    p_mz = np.zeros((m_packed, MAX_PEAKS), dtype=np.float32)
    p_it = np.zeros((m_packed, MAX_PEAKS), dtype=np.int32)
    p_mt = np.zeros((m_packed, META_DIM), dtype=np.float32)
    p_ad = np.zeros((m_packed,), dtype=np.int64)
    p_pl = np.zeros((m_packed,), dtype=np.int64)
    slot_idx = np.full((b, MAX_SPECTRA), m_packed, dtype=np.int64)
    b_sv = np.zeros((b, MAX_SPECTRA), dtype=bool)

    ptr = 0
    for bi, chosen in enumerate(chosen_list):
        ns = len(chosen)
        p_mz[ptr : ptr + ns] = peaks_mz[chosen]
        p_it[ptr : ptr + ns] = peaks_it[chosen].astype(np.int32)
        p_mt[ptr : ptr + ns] = meta_arr[chosen]
        p_ad[ptr : ptr + ns] = add_arr[chosen]
        p_pl[ptr : ptr + ns] = plen_arr[chosen]
        slot_idx[bi, :ns] = np.arange(ptr, ptr + ns, dtype=np.int64)
        b_sv[bi, :ns] = True
        ptr += ns

    r3_unpacked = np.unpackbits(r3_pk[mol_ids], axis=-1)
    ap_unpacked = np.unpackbits(ap_pk[mol_ids], axis=-1)
    tensors = (
        torch.from_numpy(p_mz), torch.from_numpy(p_it), torch.from_numpy(p_mt),
        torch.from_numpy(p_ad), torch.from_numpy(p_pl), torch.from_numpy(slot_idx), torch.from_numpy(b_sv),
        torch.from_numpy(np.array(r2_u8[mol_ids], dtype=np.uint8)),
        torch.from_numpy(r3_unpacked),
        torch.from_numpy(ap_unpacked),
        torch.from_numpy(np.array(md_fp16[mol_ids], dtype=np.float16)),
        torch.from_numpy(np.array(elem_t[mol_ids], dtype=np.float32)),
        torch.from_numpy(np.array(elem_b[mol_ids], dtype=np.float32)),
        torch.from_numpy(fhash[mol_ids]),
    )
    if pin_memory:
        return tuple(t.pin_memory() for t in tensors)
    return tensors


def gather_batch_v3(
    mol_ids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, spec_start, spec_count,
    peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr, rng, pin_memory: bool = False,
):
    b = len(mol_ids)
    b_mz = np.zeros((b, MAX_SPECTRA, MAX_PEAKS), dtype=np.float32)
    b_it = np.zeros((b, MAX_SPECTRA, MAX_PEAKS), dtype=np.int32)
    b_mt = np.zeros((b, MAX_SPECTRA, META_DIM), dtype=np.float32)
    b_ad = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_pl = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_sv = np.zeros((b, MAX_SPECTRA), dtype=bool)

    for bi, mid in enumerate(mol_ids):
        st, cnt = int(spec_start[mid]), int(spec_count[mid])
        k = int(rng.integers(1, min(MAX_SPECTRA, cnt) + 1))
        if cnt <= MAX_SPECTRA:
            chosen = np.arange(st, st + cnt)
            if k < cnt:
                chosen = rng.choice(chosen, size=k, replace=False)
        else:
            all_s, pols = np.arange(st, st + cnt), pol_arr[st : st + cnt]
            pos_s, neg_s = all_s[pols > 0], all_s[pols < 0]
            if k >= 2 and len(pos_s) > 0 and len(neg_s) > 0:
                chosen_l = [int(rng.choice(pos_s)), int(rng.choice(neg_s))]
                if k > 2:
                    rest = all_s[(all_s != chosen_l[0]) & (all_s != chosen_l[1])]
                    chosen_l.extend(int(x) for x in rng.choice(rest, size=k - 2, replace=False))
                chosen = np.array(chosen_l, dtype=np.int64)
            else:
                chosen = rng.choice(all_s, size=k, replace=False)
        ns = len(chosen)
        b_mz[bi, :ns] = peaks_mz[chosen]
        b_it[bi, :ns] = peaks_it[chosen].astype(np.int32)
        b_mt[bi, :ns] = meta_arr[chosen]
        b_ad[bi, :ns] = add_arr[chosen]
        b_pl[bi, :ns] = plen_arr[chosen]
        b_sv[bi, :ns] = True

    r3_unpacked = np.unpackbits(r3_pk[mol_ids], axis=-1)
    ap_unpacked = np.unpackbits(ap_pk[mol_ids], axis=-1)
    tensors = (
        torch.from_numpy(b_mz), torch.from_numpy(b_it), torch.from_numpy(b_mt),
        torch.from_numpy(b_ad), torch.from_numpy(b_pl), torch.from_numpy(b_sv),
        torch.from_numpy(np.array(r2_u8[mol_ids], dtype=np.uint8)),
        torch.from_numpy(r3_unpacked),
        torch.from_numpy(ap_unpacked),
        torch.from_numpy(np.array(md_fp16[mol_ids], dtype=np.float16)),
        torch.from_numpy(np.array(elem_t[mol_ids], dtype=np.float32)),
        torch.from_numpy(np.array(elem_b[mol_ids], dtype=np.float32)),
        torch.from_numpy(fhash[mol_ids]),
    )
    if pin_memory:
        return tuple(t.pin_memory() for t in tensors)
    return tensors


def make_tpu_clip_adamw_step(
    params: list[torch.nn.Parameter],
    exp_avg: list[torch.Tensor],
    exp_avg_sq: list[torch.Tensor],
    weight_decay: float = 0.02,
    max_norm: float = 1.0,
):
    """Pure-tensor compiled grad-clip + AdamW step for TPU PrivateUse1 (zero host syncs)."""

    def _step(grads: list[torch.Tensor], lr_t: torch.Tensor, bc1_t: torch.Tensor, bc2_t: torch.Tensor) -> None:
        sq_sum = torch.zeros((), dtype=torch.float32, device=lr_t.device)
        for g in grads:
            gf = g.float()
            sq_sum = sq_sum + (gf * gf).sum()
        clip_coef = torch.clamp(max_norm / (torch.sqrt(sq_sum) + 1e-6), max=1.0)
        wd_scale = 1.0 - lr_t * weight_decay
        step_sz = lr_t / bc1_t
        inv_bc2_sqrt = 1.0 / torch.sqrt(bc2_t)
        for p, g, m, v in zip(params, grads, exp_avg, exp_avg_sq):
            gf = g.float() * clip_coef
            p.data.mul_(wd_scale)
            m.mul_(0.9).add_(gf, alpha=0.1)
            v.mul_(0.999).addcmul_(gf, gf, value=0.001)
            denom = v.sqrt().mul_(inv_bc2_sqrt).add_(1e-8)
            p.data.addcdiv_(m, denom, value=-step_sz)

    return _step


def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float, on_device: bool = False) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                src = v.detach().float() if on_device else v.detach().float().cpu()
                ema_state[k].lerp_(src, 1.0 - decay)


def _backup_ckpt_to_kaggle(out_dir: Path, ckpt_name: str, ds_slug: str, epoch: int, best_score: float) -> None:
    if not ds_slug:
        return
    ckpt_p = out_dir / ckpt_name
    if not ckpt_p.is_file():
        return
    try:
        stg = out_dir / "_kds"
        stg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_p, stg / ckpt_name)
        for extra in ("progress.json", "specgraphnet_v3_eval.json"):
            if (out_dir / extra).is_file():
                shutil.copy2(out_dir / extra, stg / extra)
        title = ds_slug.split("/")[-1].replace("-", " ").title()
        (stg / "dataset-metadata.json").write_text(
            json.dumps({"title": title, "id": ds_slug, "licenses": [{"name": "CC0-1.0"}]}, indent=2)
        )
        msg = f"ep{epoch} best={best_score:.5f}"
        res = subprocess.run(["kaggle", "datasets", "version", "-p", str(stg), "-m", msg, "-r", "tar"], capture_output=True, text=True)
        if res.returncode != 0:
            res2 = subprocess.run(["kaggle", "datasets", "create", "-p", str(stg), "-r", "tar"], capture_output=True, text=True)
            if res2.returncode != 0:
                print(f"[backup] warn: {(res.stderr or res2.stderr).strip()[:200]}", flush=True)
                return
        print(f"[backup] OK -> {ds_slug} ({msg})", flush=True)
    except Exception as exc:
        print(f"[backup] warn: {exc!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--epoch-mols", type=int, default=360000)
    ap.add_argument("--max-train-mols", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--no-preload-ram", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile", action="store_true", help="Deprecated alias; compile is enabled by default on TPU/CUDA.")
    ap.add_argument("--packed-ratio", type=float, default=2.25)
    ap.add_argument("--no-bucketed", action="store_true")
    ap.add_argument("--max-peaks", type=int, default=127)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--peak-tflops", type=float, default=0.0)
    ap.add_argument("--hard-margin", type=float, default=0.15)
    ap.add_argument("--w-r2", type=float, default=1.5)
    ap.add_argument("--w-r3", type=float, default=1.0)
    ap.add_argument("--w-elem", type=float, default=0.3)
    ap.add_argument("--formula-frac", type=float, default=0.40)
    ap.add_argument("--ce-aware-sampling", action="store_true")
    ap.add_argument("--polish-start-epoch", type=int, default=0)
    ap.add_argument("--ckpt-name", default="specgraphnet_v3_fold0.pt")
    ap.add_argument("--kaggle-backup-ds", default="")
    ap.add_argument("--backup-min-epoch", type=int, default=12)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    cache, out_dir = Path(args.cache_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_xla = False
    scaler = None
    peak_tflops = 1.0
    if hasattr(torch, "tpu") and torch.accelerator.is_available():
        dev_mode, device = "tpu", torch.device("tpu")
        autocast_ctx = lambda: torch.autocast("tpu", dtype=torch.bfloat16)
        batch_size = args.batch_size or 512
        lr = args.lr or 8e-4
        tpu_name = ""
        try:
            tpu_name = str(torch.tpu.get_device_name()).lower()
        except Exception:
            pass
        peak_tflops = 918.0 if "v6" in tpu_name else 197.0
    else:
        try:
            import torch_xla.core.xla_model as xm  # noqa: F401
            dev_mode, device, use_xla = "tpu", xm.xla_device(), True
            autocast_ctx = lambda: torch.autocast("xla", dtype=torch.bfloat16)
            batch_size = args.batch_size or 512
            lr = args.lr or 8e-4
            peak_tflops = 918.0
        except Exception:
            if torch.cuda.is_available():
                dev_mode, device = "cuda", torch.device("cuda:0")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
                use_bf16 = torch.cuda.is_bf16_supported()
                autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
                scaler = None if use_bf16 else torch.amp.GradScaler("cuda")
                total_mem = torch.cuda.get_device_properties(0).total_memory
                batch_size = args.batch_size or (512 if total_mem >= 20 * 1024**3 else 256)
                lr = args.lr or (8e-4 if batch_size >= 512 else 6e-4)
                gpu_name = torch.cuda.get_device_name(0).lower()
                if "h100" in gpu_name:
                    peak_tflops = 989.0
                elif "a100" in gpu_name:
                    peak_tflops = 312.0
                elif "l4" in gpu_name:
                    peak_tflops = 57.5
                elif "t4" in gpu_name:
                    peak_tflops = 65.0
                else:
                    peak_tflops = 57.5
            else:
                dev_mode, device, autocast_ctx = "cpu", torch.device("cpu"), nullcontext
                batch_size = args.batch_size or 32
                lr = args.lr or 4e-4
                peak_tflops = 1.0
    if args.peak_tflops > 0:
        peak_tflops = args.peak_tflops
    m_packed = ((int(math.ceil(batch_size * args.packed_ratio)) + 127) // 128) * 128 if args.packed_ratio > 0 else 0
    use_bucketed = (m_packed > 0) and (not args.no_bucketed)
    if use_bucketed:
        m32 = ((int(math.ceil(batch_size * 0.75)) + 31) // 32) * 32
        m64 = ((int(math.ceil(batch_size * 0.44)) + 31) // 32) * 32
        m128 = ((int(math.ceil(batch_size * 1.1875)) + 31) // 32) * 32
        bucket_caps = (m32, m64, m128)
        bucket_specs = [(m32, 31), (m64, 63), (m128, args.max_peaks)]
    else:
        bucket_caps = (0, 0, 0)
        bucket_specs = None
    use_ckpt = args.grad_checkpoint or (dev_mode == "tpu" and m_packed == 0)
    preload_ram = not args.no_preload_ram
    do_compile = (not args.no_compile) and ((dev_mode == "tpu" and not use_xla) or dev_mode == "cuda")
    n_specs_step = m_packed if m_packed > 0 else batch_size * MAX_SPECTRA
    step_flops = compute_step_train_flops(batch_size, n_specs_step, max_peaks=args.max_peaks, bucket_specs=bucket_specs)
    eval_bs = min(256, batch_size) if dev_mode == "cpu" else 256
    print(
        f"[v3] mode={dev_mode} xla={use_xla} device={device} B={batch_size} M_pack={m_packed} buckets={bucket_caps if use_bucketed else 'off'} max_peaks={args.max_peaks} lr={lr} "
        f"ckpt={use_ckpt} preload_ram={preload_ram} compile={do_compile} peak_tflops={peak_tflops:.1f} "
        f"step_GFLOP={step_flops/1e9:.1f}",
        flush=True,
    )

    n_mol = int(json.loads((cache / "meta.json").read_text())["n_mol"])
    c_r2 = np.load(cache / "val_cand_r2_u8.npy")
    c_r3 = np.load(cache / "val_cand_r3_pack.npy")
    c_ap = np.load(cache / "val_cand_ap_pack.npy")
    c_md = np.load(cache / "val_cand_md_fp16.npy")
    val_c2 = load_val_split(cache, "val_c2_fold0.npz", c_r2, c_r3, c_ap, c_md)
    val_c3 = load_val_split(cache, "val_c3_strict.npz", c_r2, c_r3, c_ap, c_md)

    mmap_mode = "r" if args.no_preload_ram else None
    r2_u8 = np.load(cache / "fp_r2_u8.npy", mmap_mode=mmap_mode)
    r3_pk = np.load(cache / "fp_r3_pack.npy", mmap_mode=mmap_mode)
    ap_pk = np.load(cache / "fp_ap_pack.npy", mmap_mode=mmap_mode)
    md_fp16 = np.load(cache / "maccs_desc_fp16.npy", mmap_mode=mmap_mode)
    elem_t = np.load(cache / "elem_target.npy", mmap_mode=mmap_mode)
    elem_b = np.load(cache / "elem_bin.npy", mmap_mode=mmap_mode)
    fhash = np.load(cache / "formula_hash.npy")
    mono_mass = np.load(cache / "mono_mass.npy")
    is_np = np.load(cache / "is_np.npy")
    spec_start = np.load(cache / "mol_spec_start.npy")
    spec_count = np.load(cache / "mol_spec_count.npy")
    peaks_mz = np.load(cache / "peaks_mz_fp32.npy", mmap_mode=mmap_mode)
    peaks_it = np.load(cache / "peaks_it_u16.npy", mmap_mode=mmap_mode)
    meta_arr = np.load(cache / "meta_fp32.npy", mmap_mode=mmap_mode)
    add_arr = np.load(cache / "adduct_id.npy")
    plen_arr = np.load(cache / "peak_len.npy")
    pol_arr = np.load(cache / "polarity.npy")

    has_ce = None
    if args.ce_aware_sampling:
        has_ce = np.array([bool(np.any(meta_arr[st : st + cnt, 3] > 0.5)) for st, cnt in zip(spec_start, spec_count)], dtype=bool)
        print(
            f"[v3] CE-aware pools: np_ce={int(((is_np == 1) & has_ce).sum())}, "
            f"non_ce={int(((is_np == 0) & has_ce).sum())}, ext_noce={int((~has_ce).sum())}",
            flush=True,
        )

    model = SpecGraphNetV3(grad_checkpoint=use_ckpt).to(device)
    if use_bucketed:
        fwd_mod: nn.Module = CompiledBucketedTrainStep(
            model, max_peaks=args.max_peaks, hard_margin=args.hard_margin,
            w_r2=args.w_r2, w_r3=args.w_r3, w_elem=args.w_elem,
        )
    else:
        fwd_mod = CompiledTrainStep(
            model, packed=(m_packed > 0), max_peaks=args.max_peaks, hard_margin=args.hard_margin,
            w_r2=args.w_r2, w_r3=args.w_r3, w_elem=args.w_elem,
        )
    train_model = torch.compile(fwd_mod) if do_compile else fwd_mod
    ema_on_device = (dev_mode == "cuda") or (dev_mode == "tpu" and not use_xla)
    ema_state = {
        k: (v.detach().float().clone() if ema_on_device else v.detach().float().cpu().clone())
        for k, v in model.state_dict().items()
    }
    ema_float_pairs = [
        (ema_state[k], v)
        for k, v in model.state_dict().items()
        if v.is_floating_point()
    ]
    ema_model = SpecGraphNetV3()

    epoch_mols = args.max_train_mols if args.max_train_mols > 0 else min(args.epoch_mols, n_mol)
    n_steps_est = max(1, epoch_mols // batch_size)
    total_steps = args.epochs * n_steps_est
    warmup_steps = max(1, min(2 * n_steps_est, total_steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=(dev_mode == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    use_tpu_comp_opt = False  # Disabled: TPU compiled AdamW differed from eager AdamW in hardware parity check
    tpu_params = [p for p in model.parameters() if p.requires_grad] if use_tpu_comp_opt else []
    tpu_exp_avg = [torch.zeros_like(p) for p in tpu_params] if use_tpu_comp_opt else []
    tpu_exp_avg_sq = [torch.zeros_like(p) for p in tpu_params] if use_tpu_comp_opt else []
    tpu_opt_step = torch.compile(make_tpu_clip_adamw_step(tpu_params, tpu_exp_avg, tpu_exp_avg_sq)) if use_tpu_comp_opt else None
    tpu_lr_t = torch.tensor(lr, dtype=torch.float32, device=device) if use_tpu_comp_opt else None
    tpu_bc1_t = torch.tensor(0.1, dtype=torch.float32, device=device) if use_tpu_comp_opt else None
    tpu_bc2_t = torch.tensor(0.001, dtype=torch.float32, device=device) if use_tpu_comp_opt else None
    tpu_step_i = 0
    rng = np.random.default_rng(args.seed)
    best_score = -1.0
    history = []
    pin_mem = dev_mode == "cuda"
    non_blocking = dev_mode == "cuda"
    prefetch_depth = 6

    with ThreadPoolExecutor(max_workers=4) as ex:
        for epoch in range(1, args.epochs + 1):
            model.train()
            is_polish = args.polish_start_epoch > 0 and epoch >= args.polish_start_epoch
            batches = sample_epoch_batches_v3(
                n_mol, is_np, mono_mass, fhash, epoch_mols, batch_size, rng,
                has_ce=has_ce, formula_frac=args.formula_frac, is_polish=is_polish,
            )
            if not batches:
                batches = [np.arange(min(batch_size, n_mol))]
            t_ep = time.time()
            steady_start_t = t_ep if epoch > 1 else None
            steady_steps = 0
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            clip_acc = torch.zeros((), dtype=torch.float32, device=device)
            r2_tan_acc = torch.zeros((), dtype=torch.float32, device=device)

            def _fetch(mids, child_seed):
                child_rng = np.random.default_rng(child_seed)
                if use_bucketed:
                    return gather_batch_bucketed_v3(
                        mids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, spec_start, spec_count,
                        peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr, child_rng, bucket_caps, pin_memory=pin_mem,
                    )
                if m_packed > 0:
                    return gather_batch_packed_v3(
                        mids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, spec_start, spec_count,
                        peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr, child_rng, m_packed, pin_memory=pin_mem,
                    )
                return gather_batch_v3(
                    mids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, spec_start, spec_count,
                    peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr, child_rng, pin_memory=pin_mem,
                )

            q = deque()
            next_submit = 0
            while next_submit < len(batches) and len(q) < prefetch_depth:
                q.append(ex.submit(_fetch, batches[next_submit], int(rng.integers(0, 2**63 - 1))))
                next_submit += 1

            last_tflops = 0.0
            last_mfu = 0.0
            last_step_s = 0.0
            last_mol_s = 0.0
            for si in range(len(batches)):
                ten = q.popleft().result()
                while next_submit < len(batches) and len(q) < prefetch_depth:
                    q.append(ex.submit(_fetch, batches[next_submit], int(rng.integers(0, 2**63 - 1))))
                    next_submit += 1

                if use_bucketed:
                    d_ten = [t.to(device, non_blocking=non_blocking) for t in ten]
                    opt.zero_grad(set_to_none=True)
                    with autocast_ctx():
                        loss, clip_val, r2_val = train_model(*d_ten)
                elif m_packed > 0:
                    p_mz, p_it, p_mt, p_ad, p_pl, slot_idx, b_sv, b_r2, b_r3, b_ap, b_md, b_et, b_eb, b_fh = [
                        t.to(device, non_blocking=non_blocking) for t in ten
                    ]
                    opt.zero_grad(set_to_none=True)
                    with autocast_ctx():
                        loss, clip_val, r2_val = train_model(p_mz, p_it, p_mt, p_ad, p_pl, slot_idx, b_sv, b_r2, b_r3, b_ap, b_md, b_et, b_eb, b_fh)
                else:
                    b_mz, b_it, b_mt, b_ad, b_pl, b_sv, b_r2, b_r3, b_ap, b_md, b_et, b_eb, b_fh = [
                        t.to(device, non_blocking=non_blocking) for t in ten
                    ]
                    opt.zero_grad(set_to_none=True)
                    with autocast_ctx():
                        loss, clip_val, r2_val = train_model(b_mz, b_it, b_mt, b_ad, b_pl, b_sv, b_sv, b_r2, b_r3, b_ap, b_md, b_et, b_eb, b_fh)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    if tpu_opt_step is not None:
                        tpu_step_i += 1
                        cur_lr_val = float(opt.param_groups[0]["lr"])
                        tpu_lr_t.fill_(cur_lr_val)
                        tpu_bc1_t.fill_(1.0 - 0.9 ** tpu_step_i)
                        tpu_bc2_t.fill_(1.0 - 0.999 ** tpu_step_i)
                        tpu_opt_step([p.grad for p in tpu_params], tpu_lr_t, tpu_bc1_t, tpu_bc2_t)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                        if use_xla:
                            import torch_xla.core.xla_model as xm
                            xm.optimizer_step(opt, barrier=True)
                        else:
                            opt.step()
                sched.step()
                loss_acc = loss_acc + loss.detach().float()
                clip_acc = clip_acc + clip_val.detach().float()
                r2_tan_acc = r2_tan_acc + r2_val.detach().float()

                if dev_mode == "cuda":
                    ema_every = 8
                    if (si + 1) % ema_every == 0 or (si + 1) == len(batches):
                        with torch.no_grad():
                            torch._foreach_lerp_(
                                [p[0] for p in ema_float_pairs],
                                [p[1].detach().float() for p in ema_float_pairs],
                                1.0 - (0.9985 ** ema_every),
                            )
                elif dev_mode == "tpu" and not use_xla:
                    ema_every = 16
                    if (si + 1) % ema_every == 0 or (si + 1) == len(batches):
                        update_ema(ema_state, model, decay=0.9985 ** ema_every, on_device=True)
                else:
                    ema_every = 64 if dev_mode == "tpu" else 8
                    if (si + 1) % ema_every == 0 or (si + 1) == len(batches):
                        update_ema(ema_state, model, decay=0.999 ** ema_every, on_device=False)

                if epoch == 1 and si == 2:
                    if dev_mode == "tpu" and not use_xla:
                        torch.accelerator.synchronize()
                    elif dev_mode == "cuda":
                        torch.cuda.synchronize()
                    steady_start_t = time.time()
                elif steady_start_t is not None:
                    steady_steps += 1

                is_log_step = ((si + 1) % args.log_every == 0) or (epoch == 1 and (si + 1) == min(10, len(batches)))
                if is_log_step and steady_start_t is not None and steady_steps > 0:
                    if dev_mode == "tpu" and not use_xla:
                        torch.accelerator.synchronize()
                    elif dev_mode == "cuda":
                        torch.cuda.synchronize()
                    dt_s = max(1e-6, time.time() - steady_start_t)
                    last_step_s = steady_steps / dt_s
                    last_mol_s = last_step_s * batch_size
                    last_tflops = (steady_steps * step_flops) / (dt_s * 1e12)
                    last_mfu = 100.0 * last_tflops / peak_tflops
                    ep_eta_s = (len(batches) - (si + 1)) / max(1e-6, last_step_s)
                    rem_steps = (args.epochs - epoch) * len(batches) + (len(batches) - (si + 1))
                    tot_eta_s = rem_steps / max(1e-6, last_step_s)
                    cur_lr = float(opt.param_groups[0]["lr"])
                    n_done = si + 1
                    print(
                        f"[v3 ep {epoch}/{args.epochs} step {n_done}/{len(batches)}] "
                        f"loss={float(loss_acc.cpu().item())/n_done:.4f} clip={float(clip_acc.cpu().item())/n_done:.4f} "
                        f"r2_tan={float(r2_tan_acc.cpu().item())/n_done:.4f} lr={cur_lr:.2e} | "
                        f"TFLOP/s={last_tflops:.1f} MFU={last_mfu:.1f}% | step/s={last_step_s:.2f} mol/s={last_mol_s:.0f} | "
                        f"ep_eta={fmt_dur(ep_eta_s)} total_eta={fmt_dur(tot_eta_s)}",
                        flush=True,
                    )

            if dev_mode == "tpu" and not use_xla:
                torch.accelerator.synchronize()
            elif dev_mode == "cuda":
                torch.cuda.synchronize()
            ep_sec = time.time() - t_ep
            if steady_start_t is not None and steady_steps > 0:
                dt_s = max(1e-6, time.time() - steady_start_t)
                last_step_s = steady_steps / dt_s
                last_mol_s = last_step_s * batch_size
                last_tflops = (steady_steps * step_flops) / (dt_s * 1e12)
                last_mfu = 100.0 * last_tflops / peak_tflops
            avg_ep_s = (time.time() - t0) / epoch
            eta_sec = round((args.epochs - epoch) * avg_ep_s, 1)
            rec: dict[str, Any] = {
                "epoch": epoch,
                "steps": len(batches),
                "sec": round(ep_sec, 2),
                "loss": round(float(loss_acc.cpu().item()) / len(batches), 4),
                "clip_loss": round(float(clip_acc.cpu().item()) / len(batches), 4),
                "r2_tan": round(float(r2_tan_acc.cpu().item()) / len(batches), 4),
                "lr": round(float(opt.param_groups[0]["lr"]), 8),
                "logit_scale": round(float(math.exp(max(-0.5, min(math.log(50.0), float(model.logit_scale.detach().cpu().item()))))), 2),
                "tflops": round(last_tflops, 2),
                "mfu_pct": round(last_mfu, 2),
                "step_per_s": round(last_step_s, 3),
                "mol_per_s": round(last_mol_s, 1),
                "elapsed_sec": round(time.time() - t0, 1),
                "eta_sec": eta_sec,
                "total_eta": fmt_dur(eta_sec),
            }

            if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
                cz_raw = encode_candidates_padded(model, c_r2, c_r3, c_ap, c_md, device, autocast_ctx, eval_bs)
                r_c2 = evaluate_split(model, val_c2, cz_raw, device, autocast_ctx, eval_bs)
                r_c3 = evaluate_split(model, val_c3, cz_raw, device, autocast_ctx, eval_bs)

                ema_model.to(device)
                ema_model.load_state_dict(ema_state if ema_on_device else {k: v.to(device) for k, v in ema_state.items()})
                cz_ema = encode_candidates_padded(ema_model, c_r2, c_r3, c_ap, c_md, device, autocast_ctx, eval_bs)
                e_c2 = evaluate_split(ema_model, val_c2, cz_ema, device, autocast_ctx, eval_bs)
                e_c3 = evaluate_split(ema_model, val_c3, cz_ema, device, autocast_ctx, eval_bs)
                ema_model.cpu()
                if dev_mode == "cuda":
                    torch.cuda.empty_cache()

                rec["raw_c2"], rec["raw_c3"] = r_c2, r_c3
                rec["ema_c2"], rec["ema_c3"] = e_c2, e_c3
                r_score = 0.5 * r_c2["cos_mrr25"] + 0.5 * r_c3["cos_mrr25"]
                e_score = 0.5 * e_c2["cos_mrr25"] + 0.5 * e_c3["cos_mrr25"]
                updated_best = False
                if e_score > best_score:
                    best_score = e_score
                    torch.save({"epoch": epoch, "val_c2": e_c2, "val_c3": e_c3, "state_dict": {k: v.detach().cpu().half() for k, v in ema_state.items()}}, out_dir / args.ckpt_name)
                    updated_best = True
                if r_score > best_score:
                    best_score = r_score
                    torch.save({"epoch": epoch, "val_c2": r_c2, "val_c3": r_c3, "state_dict": {k: v.detach().cpu().half() for k, v in model.state_dict().items()}}, out_dir / args.ckpt_name)
                    updated_best = True
            history.append(rec)
            (out_dir / "progress.json").write_text(json.dumps({"epoch": epoch, "best_score": best_score, "last": rec}, indent=2))
            print(f"[v3 ep {epoch}/{args.epochs}] {json.dumps(rec)}", flush=True)
            if args.kaggle_backup_ds and ((epoch == args.epochs) or (epoch >= args.backup_min_epoch and (epoch == 1 or epoch % args.eval_every == 0) and updated_best)):
                _backup_ckpt_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, epoch, best_score)

    (out_dir / "specgraphnet_v3_eval.json").write_text(json.dumps({"best_score": best_score, "total_sec": round(time.time() - t0, 1), "history": history}, indent=2))


if __name__ == "__main__":
    main()
