"""TPU v5e/v6e & CUDA trainer for SpecCrossRanker-v1 (Phase E Hard-Isomer Peak<->Substructure Cross-Attention Reranker).

Key features:
  - Warm-starts spectrum + FP branches from SpecGraphNet-v3.5 and 2D Graphormer from SpecMolGNN-v1.
  - Deduplicated Hard-Isomer Group Batching (16 distinct same-formula/isobaric isomers per group x 16 groups = B=256).
  - Static 3-bucket peak packing (L=32/64/128) + trim_peaks_to_127 + branchless augment_spectra_v3 + torch.compile.
  - Native AdamW with differential LR (gentle backbone fine-tuning + faster cross-attention head) + batched foreach EMA.
  - Evaluates TRUE pairwise Cross-Attention + MaxSim MRR@25 (plus bi-encoder cos MRR@25) on val_c2 & val_c3 at Epoch 0 and every eval_every epochs.
  - Supports --bench-steps for mandatory pre-flight speed & MFU optimization and --kaggle-backup-ds for durable checkpointing.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
    FP_R2_DIM,
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
)
from casmi.specmolgnn import (
    MAX_ATOMS,
    PAIR_TRIU_LEN,
    _PAIR_LUT_NP,
    expand_atom_feat_v1_torch,
    expand_graph_v1_torch,
)
from casmi.speccrossranker import (
    N_CAND_SLOTS,
    N_FRAG_SLOTS,
    SLOT_DIM,
    SpecCrossRankerV1,
)


def augment_spectra_v3(b_mz: torch.Tensor, b_it: torch.Tensor, b_mt: torch.Tensor, b_pl: torch.Tensor):
    noise = 1.0 + (torch.rand_like(b_mz) * 2.0 - 1.0) * 1.5e-5
    b_mz = b_mz * noise
    it_scale = torch.empty_like(b_mz).uniform_(0.7, 1.3)
    b_it = torch.clamp(b_it.float() * it_scale, 0.0, 65535.0)
    if b_mt.ndim == 3:
        ce_drop = (torch.rand((b_mt.shape[0], b_mt.shape[1]), device=b_mt.device) < 0.20) & (b_mt[..., 3] > 0.5)
    else:
        ce_drop = (torch.rand((b_mt.shape[0],), device=b_mt.device) < 0.20) & (b_mt[..., 3] > 0.5)
    zero = torch.zeros_like(b_mt[..., 2])
    c2 = torch.where(ce_drop, zero, b_mt[..., 2])
    c3 = torch.where(ce_drop, zero, b_mt[..., 3])
    b_mt = torch.cat([b_mt[..., :2], c2.unsqueeze(-1), c3.unsqueeze(-1), b_mt[..., 4:]], dim=-1)
    return b_mz, b_it, b_mt


def trim_peaks_to_127(p_mz: torch.Tensor, p_it: torch.Tensor, p_pl: torch.Tensor):
    if p_mz.shape[-1] <= 127:
        return p_mz, p_it, p_pl
    return p_mz[..., :127], p_it[..., :127], torch.clamp(p_pl, max=127)


def _make_unique_groups(
    idx: np.ndarray,
    formula_hash: np.ndarray,
    mono_mass: np.ndarray,
    group_size: int,
    formula_frac: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Partition unique molecule indices into deduplicated groups of `group_size` hard isomers."""
    if len(idx) < group_size:
        return []
    perm = idx[rng.permutation(len(idx))]
    n_groups = len(perm) // group_size
    n_f_groups = int(round(n_groups * formula_frac))
    n_f = n_f_groups * group_size
    n_m = (n_groups - n_f_groups) * group_size
    groups: list[np.ndarray] = []

    if n_f >= group_size:
        fp = perm[:n_f]
        # Sort by (formula_hash, mono_mass) so same-formula molecules sit together,
        # and small formulas seamlessly pack with nearest exact-mass neighbors.
        order = np.lexsort((rng.random(len(fp)), mono_mass[fp], formula_hash[fp]))
        sf = fp[order]
        for i in range(n_f_groups):
            groups.append(sf[i * group_size : (i + 1) * group_size])

    if n_m >= group_size:
        mp = perm[n_f : n_f + n_m]
        order = np.argsort(mono_mass[mp] + rng.normal(0.0, 0.05, size=len(mp)))
        sm = mp[order]
        for i in range(n_groups - n_f_groups):
            groups.append(sm[i * group_size : (i + 1) * group_size])

    return groups


def make_hard_isomer_batches(
    n_mol: int,
    is_np: np.ndarray,
    mono_mass: np.ndarray,
    formula_hash: np.ndarray,
    epoch_mols: int,
    batch_size: int,
    group_size: int,
    rng: np.random.Generator,
    has_ce: np.ndarray | None = None,
    formula_frac: float = 0.70,
    is_polish: bool = False,
) -> list[np.ndarray]:
    """Build B-sized batches where every group of `group_size` has 100% unique hard-isomer molecules."""
    assert batch_size % group_size == 0
    groups_per_batch = batch_size // group_size
    all_groups: list[np.ndarray] = []

    if has_ce is not None:
        np_ce = np.flatnonzero((is_np == 1) & has_ce)
        non_ce = np.flatnonzero((is_np == 0) & has_ce)
        ext_noce = np.flatnonzero(~has_ce)
        # Build non-overlapping unique passes to upsample NP+CE without ever duplicating inside a group!
        n_np_target = int(epoch_mols * (0.55 if is_polish else 0.45))
        n_non_target = int(epoch_mols * (0.35 if is_polish else 0.30))
        n_ext_target = max(0, epoch_mols - n_np_target - n_non_target)

        # Pass 1: union of all CE molecules + sampled no-CE
        ext_take = rng.choice(ext_noce, size=min(len(ext_noce), n_ext_target), replace=False) if len(ext_noce) > 0 and n_ext_target > 0 else np.empty(0, dtype=np.int64)
        non_take = rng.choice(non_ce, size=min(len(non_ce), n_non_target), replace=False) if len(non_ce) > 0 and n_non_target > 0 else np.empty(0, dtype=np.int64)
        pass1 = np.concatenate([np_ce, non_take, ext_take])
        all_groups.extend(_make_unique_groups(pass1, formula_hash, mono_mass, group_size, formula_frac, rng))

        # Extra unique passes over NP-CE (each pass strictly deduplicated inside every group!)
        rem_np = max(0, n_np_target - len(np_ce))
        while rem_np >= group_size and len(np_ce) >= group_size:
            take = min(rem_np, len(np_ce))
            sub = np_ce if take == len(np_ce) else rng.choice(np_ce, size=take, replace=False)
            all_groups.extend(_make_unique_groups(sub, formula_hash, mono_mass, group_size, formula_frac, rng))
            rem_np -= take
        # Extra unique pass over non-CE if needed
        rem_non = max(0, n_non_target - len(non_ce))
        while rem_non >= group_size and len(non_ce) >= group_size:
            take = min(rem_non, len(non_ce))
            sub = non_ce if take == len(non_ce) else rng.choice(non_ce, size=take, replace=False)
            all_groups.extend(_make_unique_groups(sub, formula_hash, mono_mass, group_size, formula_frac, rng))
            rem_non -= take
    else:
        all_idx = np.arange(n_mol, dtype=np.int64)
        all_groups.extend(_make_unique_groups(all_idx, formula_hash, mono_mass, group_size, formula_frac, rng))

    rng.shuffle(all_groups)
    n_batches = min(len(all_groups) // groups_per_batch, max(1, epoch_mols // batch_size))
    batches = [
        np.concatenate(all_groups[i * groups_per_batch : (i + 1) * groups_per_batch])
        for i in range(n_batches)
    ]
    return batches


def compute_crossranker_step_flops(
    batch_size: int,
    bucket_specs: list[tuple[int, int]],
    group_size: int = 16,
    spec_dim: int = 512,
    peak_layers: int = 6,
    fusion_layers: int = 2,
    mol_hidden: int = 1024,
    mol_blocks: int = 4,
    gnn_dim: int = 384,
    gnn_layers: int = 6,
) -> float:
    """Analytical forward+backward FLOPs (3x fwd) for SpecCrossRanker-v1."""
    fwd = 0.0
    # 1. Peak Transformer + Peak Perceiver Slot Pool
    for m_b, p_b in bucket_specs:
        l_peak = p_b + 1
        fwd += m_b * l_peak * 264 * spec_dim * 2.0
        fwd += peak_layers * (m_b * l_peak * 12 * spec_dim * spec_dim * 2.0 + m_b * 2 * l_peak * l_peak * spec_dim * 2.0)
        fwd += m_b * (p_b * spec_dim * 256 + 8 * p_b * 128 * 2 + 8 * 128 * 128 * 2) * 2.0
    # 2. Multi-spectrum Fusion + Spec Heads
    l_fus = MAX_SPECTRA + 1
    fwd += fusion_layers * (batch_size * l_fus * 12 * spec_dim * spec_dim * 2.0 + batch_size * 2 * l_fus * l_fus * spec_dim * 2.0)
    fwd += batch_size * (spec_dim * 1024 + 1024 * FP_R2_DIM + spec_dim * spec_dim + spec_dim * 8 * SLOT_DIM) * 2.0
    # 3. FP ResMLP Branch
    fwd += batch_size * (8378 * mol_hidden + mol_blocks * 2 * mol_hidden * mol_hidden + mol_hidden * spec_dim + mol_hidden * 4 * SLOT_DIM) * 2.0
    # 4. 2D Graphormer Branch + Graph Perceiver Slot Pool
    l_mol = MAX_ATOMS + 1
    fwd += batch_size * MAX_ATOMS * 28 * gnn_dim * 2.0
    fwd += gnn_layers * (batch_size * l_mol * 12 * gnn_dim * gnn_dim * 2.0 + batch_size * 2 * l_mol * l_mol * gnn_dim * 2.0)
    fwd += batch_size * (gnn_dim * spec_dim + MAX_ATOMS * gnn_dim * 256 + 12 * MAX_ATOMS * 128 * 2) * 2.0
    # 5. Pairwise Hard-Isomer Cross-Attention Head (G * K * K pairs)
    n_pairs = batch_size * group_size
    fwd += n_pairs * (N_FRAG_SLOTS * N_CAND_SLOTS * SLOT_DIM * 6 + 540 * 256 + 256 * 64) * 2.0
    return 3.0 * fwd


def load_val_split(cache: Path, npz_name: str) -> dict[str, Any]:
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
    }


@torch.no_grad()
def encode_candidates_padded(
    model: SpecCrossRankerV1,
    c_r2: np.ndarray,
    c_r3: np.ndarray,
    c_ap: np.ndarray,
    c_md: np.ndarray,
    c_atom: np.ndarray,
    c_natoms: np.ndarray,
    c_pair: np.ndarray,
    device: torch.device,
    autocast_ctx,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    nc = len(c_atom)
    if nc == 0:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0, N_CAND_SLOTS, SLOT_DIM), dtype=np.float32)
    pad_c = ((nc + batch_size - 1) // batch_size) * batch_size
    cz_l, cs_l = [], []
    for st in range(0, pad_c, batch_size):
        ed = min(st + batch_size, nc)
        cur = ed - st
        r2_b = np.zeros((batch_size, 4096), dtype=np.uint8)
        r3_b = np.zeros((batch_size, 256), dtype=np.uint8)
        ap_b = np.zeros((batch_size, 256), dtype=np.uint8)
        md_b = np.zeros((batch_size, 186), dtype=np.float16)
        a_b = np.zeros((batch_size, MAX_ATOMS, 6), dtype=np.uint8)
        n_b = np.ones((batch_size,), dtype=np.uint8)
        p_b = np.full((batch_size, PAIR_TRIU_LEN), 15, dtype=np.uint8)
        if cur > 0:
            r2_b[:cur] = c_r2[st:ed]
            r3_b[:cur] = c_r3[st:ed]
            ap_b[:cur] = c_ap[st:ed]
            md_b[:cur] = c_md[st:ed]
            a_b[:cur] = c_atom[st:ed]
            n_b[:cur] = np.maximum(c_natoms[st:ed], 1)
            p_b[:cur] = c_pair[st:ed]
        t_r2 = torch.from_numpy(r2_b).to(device)
        t_r3 = torch.from_numpy(r3_b).to(device)
        t_ap = torch.from_numpy(ap_b).to(device)
        t_md = torch.from_numpy(md_b).to(device)
        t_a = torch.from_numpy(a_b).to(device)
        t_n = torch.from_numpy(n_b).to(device)
        t_p = torch.from_numpy(p_b).to(device)
        with autocast_ctx():
            mf, _, _ = expand_mol_feat_v3_torch(t_r2, t_r3, t_ap, t_md)
            af, _, _ = expand_graph_v1_torch(t_a, t_n, t_p, pair_lut=model.mol_encoder.pair_lut)
            mout = model.encode_molecules(mf, af, t_n, t_p)
        cz_l.append(mout["z_mol"].float().cpu().numpy())
        cs_l.append(mout["c_slots"].float().cpu().numpy())
    return np.concatenate(cz_l, axis=0)[:nc], np.concatenate(cs_l, axis=0)[:nc]


@torch.no_grad()
def evaluate_crossranker_split(
    model: SpecCrossRankerV1,
    val_data: dict[str, Any],
    cand_z: np.ndarray,
    cand_slots: np.ndarray,
    device: torch.device,
    autocast_ctx,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate BOTH bi-encoder cosine MRR@25 and full Cross-Attention + MaxSim MRR@25 (CPU window scoring)."""
    model.eval()
    nq = val_data["n_q"]
    if nq == 0:
        return {"evaluated": 0, "cos_mrr25": 0.0, "xattn_mrr25": 0.0, "xattn_top1": 0.0, "xattn_rec25": 0.0}
    pad_q = ((nq + batch_size - 1) // batch_size) * batch_size
    qz_l, qs_l = [], []
    for st in range(0, pad_q, batch_size):
        ed = min(st + batch_size, nq)
        cur = ed - st
        mz = np.zeros((batch_size, MAX_SPECTRA, MAX_PEAKS), dtype=np.float32)
        it = np.zeros((batch_size, MAX_SPECTRA, MAX_PEAKS), dtype=np.int32)
        mt = np.zeros((batch_size, MAX_SPECTRA, META_DIM), dtype=np.float32)
        ad = np.zeros((batch_size, MAX_SPECTRA), dtype=np.int64)
        pl = np.zeros((batch_size, MAX_SPECTRA), dtype=np.int64)
        sv = np.zeros((batch_size, MAX_SPECTRA), dtype=bool)
        if cur > 0:
            mz[:cur] = val_data["q_mz"][st:ed]
            it[:cur] = val_data["q_it"][st:ed].astype(np.int32)
            mt[:cur] = val_data["q_meta"][st:ed]
            ad[:cur] = val_data["q_add"][st:ed]
            pl[:cur] = val_data["q_plen"][st:ed]
            sv[:cur] = val_data["q_svalid"][st:ed]
        t_mz = torch.from_numpy(mz).to(device)
        t_it = torch.from_numpy(it).to(device)
        t_mt = torch.from_numpy(mt).to(device)
        t_ad = torch.from_numpy(ad).to(device)
        t_pl = torch.from_numpy(pl).to(device)
        t_sv = torch.from_numpy(sv).to(device)
        t_mz, t_it, t_pl = trim_peaks_to_127(t_mz, t_it, t_pl)
        with autocast_ctx():
            tpk = expand_peaks_v3_torch(t_mz, t_it, t_mt, t_pl)
            sout = model.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)
        qz_l.append(sout["z_spec"].float().cpu().numpy())
        qs_l.append(sout["q_slots"].float().cpu().numpy())
    qz = np.concatenate(qz_l, axis=0)[:nq]
    qs = np.concatenate(qs_l, axis=0)[:nq]

    # Run dynamic-window pair_head on CPU to avoid XLA dynamic-shape recompilation!
    head_cpu = copy.deepcopy(model.pair_head).float().cpu().eval()
    t_cz_all = torch.from_numpy(cand_z)
    t_cs_all = torch.from_numpy(cand_slots)
    t_qz_all = torch.from_numpy(qz)
    t_qs_all = torch.from_numpy(qs)

    cos_mrr25 = x_mrr25 = x_top1 = x_rec25 = 0.0
    evaluated = 0
    for i in range(nq):
        t_loc, win = val_data["q_true_local"][i], val_data["q_windows"][i]
        if t_loc < 0 or len(win) == 0:
            continue
        evaluated += 1
        t_pos = int(np.flatnonzero(win == t_loc)[0])
        w_idx = torch.as_tensor(win, dtype=torch.long)

        sc_cos = cand_z[win] @ qz[i]
        r_cos = int(np.sum(sc_cos > sc_cos[t_pos])) + 1
        if r_cos <= 25:
            cos_mrr25 += 1.0 / r_cos

        sc_x = head_cpu.score_query_candidates(
            t_qs_all[i], t_cs_all[w_idx], t_qz_all[i], t_cz_all[w_idx], chunk_size=2048
        ).numpy()
        r_x = int(np.sum(sc_x > sc_x[t_pos])) + 1
        if r_x == 1:
            x_top1 += 1.0
        if r_x <= 25:
            x_rec25 += 1.0
            x_mrr25 += 1.0 / r_x

    denom = max(1, evaluated)
    return {
        "evaluated": evaluated,
        "cos_mrr25": round(cos_mrr25 / denom, 5),
        "xattn_mrr25": round(x_mrr25 / denom, 5),
        "xattn_top1": round(x_top1 / denom, 5),
        "xattn_rec25": round(x_rec25 / denom, 5),
    }


class CompiledBucketedCrossRankerStep(nn.Module):
    """Fused 3-bucket (L=32/64/128) spectrum + Dual-Stream Molecule + Hard-Isomer Cross-Attention step."""

    def __init__(
        self,
        base: SpecCrossRankerV1,
        max_peaks: int = 127,
        group_size: int = 16,
        w_group: float = 1.5,
        w_global: float = 0.5,
        w_r2: float = 0.4,
        w_elem: float = 0.1,
    ) -> None:
        super().__init__()
        self.base = base
        self.max_peaks = max_peaks
        self.group_size = group_size
        self.w_group = w_group
        self.w_global = w_global
        self.w_r2 = w_r2
        self.w_elem = w_elem
        self.register_buffer("pair_lut", torch.from_numpy(_PAIR_LUT_NP.copy()), persistent=False)

    def forward(
        self,
        mz0, it0, mt0, ad0, pl0,
        mz1, it1, mt1, ad1, pl1,
        mz2, it2, mt2, ad2, pl2,
        slot_idx, b_sv, b_mids,
        b_r2, b_r3, b_ap, b_md,
        b_atom, b_natoms, b_pair,
        b_et, b_eb,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        buckets = []
        for mz, it, mt, ad, pl in ((mz0, it0, mt0, ad0, pl0), (mz1, it1, mt1, ad1, pl1), (mz2, it2, mt2, ad2, pl2)):
            if mz.shape[-1] > self.max_peaks:
                mz, it, pl = mz[..., : self.max_peaks], it[..., : self.max_peaks], torch.clamp(pl, max=self.max_peaks)
            mz, it, mt = augment_spectra_v3(mz, it, mt, pl)
            pk = expand_peaks_v3_torch(mz.unsqueeze(1), it.unsqueeze(1), mt.unsqueeze(1), pl.unsqueeze(1)).squeeze(1)
            buckets.append((pk, mt, ad, pl))
        mf, r2_bin, _ = expand_mol_feat_v3_torch(b_r2, b_r3, b_ap, b_md)
        af = expand_atom_feat_v1_torch(b_atom, b_natoms)
        spec_out = self.base.encode_spectra_bucketed(buckets, slot_idx, b_sv)
        mol_out = self.base.encode_molecules(mf, af, b_natoms, b_pair)
        losses = self.base.compute_losses(
            spec_out, mol_out, b_mids, r2_bin, b_et, b_eb,
            group_size=self.group_size,
            w_group=self.w_group,
            w_global=self.w_global,
            w_r2=self.w_r2,
            w_elem=self.w_elem,
        )
        return losses["total"], losses["group"], losses["global"], losses["g_top1"]


def gather_batch_crossranker(
    mol_ids,
    r2_u8, r3_pk, ap_pk, md_fp16,
    atom_u8, n_atoms_arr, pair_triu,
    elem_t, elem_b,
    spec_start, spec_count, peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr,
    rng, caps: tuple[int, int, int], pin_memory: bool = False,
):
    b = len(mol_ids)
    p_lens = (31, 63, 127)
    b_mz = [np.zeros((c, p), dtype=np.float32) for c, p in zip(caps, p_lens)]
    b_it = [np.zeros((c, p), dtype=np.int32) for c, p in zip(caps, p_lens)]
    b_mt = [np.zeros((c, META_DIM), dtype=np.float32) for c in caps]
    b_ad = [np.zeros((c,), dtype=np.int64) for c in caps]
    b_pl = [np.ones((c,), dtype=np.int64) for c in caps]
    pad_idx = sum(caps)
    offsets = (0, caps[0], caps[0] + caps[1])
    ptrs = [0, 0, 0]
    slot_idx = np.full((b, MAX_SPECTRA), pad_idx, dtype=np.int64)
    b_sv = np.zeros((b, MAX_SPECTRA), dtype=bool)
    picked: list[tuple[int, int, int]] = []

    for bi, mid in enumerate(mol_ids):
        st, cnt = int(spec_start[mid]), int(spec_count[mid])
        if cnt == 0:
            continue
        if cnt == 1:
            chosen = [st]
        else:
            p = rng.random()
            k = 1 if p < 0.30 else (min(cnt, int(rng.integers(2, 5))) if p < 0.70 else min(cnt, int(rng.integers(2, MAX_SPECTRA + 1))))
            pols = pol_arr[st : st + cnt]
            if k >= 2 and (pols == 1).any() and (pols == 0).any():
                chosen = [int(rng.choice(st + np.flatnonzero(pols == 1))), int(rng.choice(st + np.flatnonzero(pols == 0)))]
                rem = np.setdiff1d(np.arange(st, st + cnt), chosen, assume_unique=True)
                if len(rem) > 0 and k > 2:
                    chosen.extend(rng.choice(rem, size=min(k - 2, len(rem)), replace=False).tolist())
            else:
                chosen = rng.choice(np.arange(st, st + cnt), size=k, replace=False).tolist()
        for si, sidx in enumerate(chosen[:MAX_SPECTRA]):
            picked.append((bi, si, int(sidx)))

    for bi, si, sidx in picked:
        pl = int(plen_arr[sidx])
        tgt = 0 if pl <= 31 else (1 if pl <= 63 else 2)
        if ptrs[tgt] >= caps[tgt]:
            placed = False
            for alt in range(tgt + 1, 3):
                if ptrs[alt] < caps[alt]:
                    tgt = alt
                    placed = True
                    break
            if not placed:
                continue
        loc = ptrs[tgt]
        pw = p_lens[tgt]
        b_mz[tgt][loc] = peaks_mz[sidx, :pw]
        b_it[tgt][loc] = peaks_it[sidx, :pw].astype(np.int32)
        b_mt[tgt][loc] = meta_arr[sidx]
        b_ad[tgt][loc] = add_arr[sidx]
        b_pl[tgt][loc] = max(1, min(pl, pw))
        slot_idx[bi, si] = offsets[tgt] + loc
        b_sv[bi, si] = True
        ptrs[tgt] += 1

    tensors = (
        torch.from_numpy(b_mz[0]), torch.from_numpy(b_it[0]), torch.from_numpy(b_mt[0]), torch.from_numpy(b_ad[0]), torch.from_numpy(b_pl[0]),
        torch.from_numpy(b_mz[1]), torch.from_numpy(b_it[1]), torch.from_numpy(b_mt[1]), torch.from_numpy(b_ad[1]), torch.from_numpy(b_pl[1]),
        torch.from_numpy(b_mz[2]), torch.from_numpy(b_it[2]), torch.from_numpy(b_mt[2]), torch.from_numpy(b_ad[2]), torch.from_numpy(b_pl[2]),
        torch.from_numpy(slot_idx), torch.from_numpy(b_sv), torch.from_numpy(np.asarray(mol_ids, dtype=np.int64)),
        torch.from_numpy(r2_u8[mol_ids]),
        torch.from_numpy(r3_pk[mol_ids]),
        torch.from_numpy(ap_pk[mol_ids]),
        torch.from_numpy(md_fp16[mol_ids]),
        torch.from_numpy(atom_u8[mol_ids]),
        torch.from_numpy(np.maximum(n_atoms_arr[mol_ids], 1)),
        torch.from_numpy(pair_triu[mol_ids]),
        torch.from_numpy(elem_t[mol_ids]),
        torch.from_numpy(elem_b[mol_ids]),
    )
    if pin_memory:
        return tuple(t.pin_memory() for t in tensors)
    return tensors


def _backup_ckpt_to_kaggle(out_dir: Path, ckpt_name: str, ds_slug: str, epoch: int, best_score: float) -> None:
    if not ds_slug:
        return
    try:
        import shutil
        stage = out_dir / "_kaggle_backup_stage"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / ckpt_name, stage / ckpt_name)
        ema_p = out_dir / ckpt_name.replace(".pt", "_ema.pt")
        if ema_p.exists():
            shutil.copy2(ema_p, stage / ema_p.name)
        prog = out_dir / "progress.json"
        if prog.exists():
            shutil.copy2(prog, stage / "progress.json")
        title = ds_slug.split("/")[-1].replace("-", " ").title()
        meta = {"title": title, "id": ds_slug, "licenses": [{"name": "CC0-1.0"}]}
        (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
        r = subprocess.run(["kaggle", "datasets", "status", ds_slug], capture_output=True, text=True)
        if r.returncode == 0:
            cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", f"ep{epoch} best={best_score:.5f}", "--dir-mode", "zip"]
        else:
            cmd = ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "zip"]
        r2 = subprocess.run(cmd, capture_output=True, text=True)
        if r2.returncode == 0:
            print(f"[backup] OK -> {ds_slug} (ep{epoch} best={best_score:.5f})", flush=True)
        else:
            print(f"[backup] WARN rc={r2.returncode}: {(r2.stderr or r2.stdout)[-300:]}", flush=True)
        shutil.rmtree(stage, ignore_errors=True)
    except Exception as exc:
        print(f"[backup] WARN exception: {exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--graph-cache-dir", required=True)
    ap.add_argument("--v35-ckpt", required=True)
    ap.add_argument("--gnn-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--epoch-mols", type=int, default=320000)
    ap.add_argument("--max-train-mols", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--backbone-lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=6.0e-4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--no-preload-ram", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--max-peaks", type=int, default=127)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--peak-tflops", type=float, default=0.0)
    ap.add_argument("--w-group", type=float, default=1.5)
    ap.add_argument("--w-global", type=float, default=0.5)
    ap.add_argument("--w-r2", type=float, default=0.4)
    ap.add_argument("--w-elem", type=float, default=0.1)
    ap.add_argument("--formula-frac", type=float, default=0.70)
    ap.add_argument("--ce-aware-sampling", action="store_true")
    ap.add_argument("--polish-start-epoch", type=int, default=14)
    ap.add_argument("--ckpt-name", default="speccrossranker_v1_fold0.pt")
    ap.add_argument("--kaggle-backup-ds", default="")
    ap.add_argument("--backup-min-epoch", type=int, default=2)
    ap.add_argument("--bench-steps", type=int, default=0, help="If >0, run pre-flight benchmark for N steps and exit")
    ap.add_argument("--foreach-opt", action="store_true", help="Enable foreach=True on AdamW")
    ap.add_argument("--refit-full", action="store_true", help="100% refit_full training: save raw & ema deterministically at save epochs without leaky early-stop")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    cache, gcache, out_dir = Path(args.cache_dir), Path(args.graph_cache_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler = None
    peak_tflops = 1.0
    if hasattr(torch, "tpu") and torch.accelerator.is_available():
        dev_mode, device = "tpu", torch.device("tpu")
        autocast_ctx = lambda: torch.autocast("tpu", dtype=torch.bfloat16)
        tpu_name = ""
        try:
            tpu_name = str(torch.tpu.get_device_name()).lower()
        except Exception:
            pass
        peak_tflops = 918.0 if "v6" in tpu_name else 197.0
    elif torch.cuda.is_available():
        dev_mode, device = "cuda", torch.device("cuda:0")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_bf16_supported()
        autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16)
        scaler = None if use_bf16 else torch.amp.GradScaler("cuda")
        gpu_name = torch.cuda.get_device_name(0).lower()
        peak_tflops = 989.0 if "h100" in gpu_name else (312.0 if "a100" in gpu_name else (121.0 if "l4" in gpu_name else 65.0))
    else:
        dev_mode, device, autocast_ctx = "cpu", torch.device("cpu"), nullcontext
        peak_tflops = 1.0
    if args.peak_tflops > 0:
        peak_tflops = args.peak_tflops

    batch_size = args.batch_size
    group_size = args.group_size
    assert batch_size % group_size == 0
    m32 = ((int(math.ceil(batch_size * 0.75)) + 31) // 32) * 32
    m64 = ((int(math.ceil(batch_size * 0.44)) + 31) // 32) * 32
    m128 = ((int(math.ceil(batch_size * 1.1875)) + 31) // 32) * 32
    bucket_caps = (m32, m64, m128)
    bucket_specs = [(m32, 31), (m64, 63), (m128, args.max_peaks)]
    do_compile = (not args.no_compile) and (dev_mode in ("tpu", "cuda"))
    step_flops = compute_crossranker_step_flops(batch_size, bucket_specs, group_size=group_size)
    eval_bs = min(256, batch_size) if dev_mode == "cpu" else 256
    print(
        f"[xrank] mode={dev_mode} device={device} B={batch_size} G={batch_size//group_size}xK={group_size} "
        f"buckets={bucket_caps} bb_lr={args.backbone_lr} hd_lr={args.head_lr} compile={do_compile} "
        f"peak_tflops={peak_tflops:.1f} step_GFLOP={step_flops/1e9:.1f}",
        flush=True,
    )

    v3_meta = json.loads((cache / "meta.json").read_text())
    g_meta = json.loads((gcache / "graph_meta.json").read_text())
    n_mol = int(v3_meta["n_mol"])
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

    atom_u8 = np.load(gcache / "atom_u8.npy", mmap_mode=mmap_mode)
    n_atoms_arr = np.load(gcache / "n_atoms.npy")
    pair_triu = np.load(gcache / "pair_triu_u8.npy", mmap_mode=mmap_mode)

    c_r2 = np.load(cache / "val_cand_r2_u8.npy")
    c_r3 = np.load(cache / "val_cand_r3_pack.npy")
    c_ap = np.load(cache / "val_cand_ap_pack.npy")
    c_md = np.load(cache / "val_cand_md_fp16.npy")
    c_atom = np.load(gcache / "val_cand_atom_u8.npy")
    c_natoms = np.load(gcache / "val_cand_n_atoms.npy")
    c_pair = np.load(gcache / "val_cand_pair_triu_u8.npy")

    assert len(atom_u8) == len(r2_u8) == n_mol, f"Train mol mismatch: gnn={len(atom_u8)} vs v3={len(r2_u8)}"
    assert len(c_atom) == len(c_r2), f"Val cand mismatch: gnn={len(c_atom)} vs v3={len(c_r2)}"
    if "train_keys_sha256" in v3_meta and "train_keys_sha256" in g_meta:
        assert v3_meta["train_keys_sha256"] == g_meta["train_keys_sha256"], "train_keys_sha256 mismatch!"
    print(f"[xrank] Cache alignment VERIFIED: n_mol={n_mol}, n_val_cand={len(c_atom)} ({time.time()-t0:.1f}s)", flush=True)

    val_c2 = load_val_split(cache, "val_c2_fold0.npz")
    val_c3 = load_val_split(cache, "val_c3_strict.npz")

    has_ce = None
    if args.ce_aware_sampling:
        has_ce = np.array([bool(np.any(meta_arr[st : st + cnt, 3] > 0.5)) for st, cnt in zip(spec_start, spec_count)], dtype=bool)
        print(
            f"[xrank] CE-aware pools: np_ce={int(((is_np == 1) & has_ce).sum())}, "
            f"non_ce={int(((is_np == 0) & has_ce).sum())}, ext_noce={int((~has_ce).sum())}",
            flush=True,
        )

    model = SpecCrossRankerV1()
    ws_stats = model.load_pretrained_backbones(args.v35_ckpt, args.gnn_ckpt, map_location="cpu")
    print(f"[xrank] Warm-start loaded: {ws_stats}", flush=True)
    model = model.to(device)

    fwd_mod = CompiledBucketedCrossRankerStep(
        model, max_peaks=args.max_peaks, group_size=group_size,
        w_group=args.w_group, w_global=args.w_global, w_r2=args.w_r2, w_elem=args.w_elem,
    ).to(device)
    train_model = torch.compile(fwd_mod) if do_compile else fwd_mod

    ema_on_device = dev_mode in ("cuda", "tpu")
    ema_state = {
        k: (v.detach().float().clone() if ema_on_device else v.detach().float().cpu().clone())
        for k, v in model.state_dict().items()
    }
    ema_float_pairs = [(ema_state[k], v) for k, v in model.state_dict().items() if v.is_floating_point()]
    ema_model = SpecCrossRankerV1()

    epoch_mols = args.max_train_mols if args.max_train_mols > 0 else min(args.epoch_mols, n_mol)
    n_steps_est = max(1, epoch_mols // batch_size)
    total_steps = args.epochs * n_steps_est
    warmup_steps = max(1, min(2 * n_steps_est, total_steps // 8))
    param_groups = model.get_param_groups(backbone_lr=args.backbone_lr, head_lr=args.head_lr, weight_decay=0.02)
    opt = torch.optim.AdamW(param_groups, fused=(dev_mode == "cuda"), foreach=(args.foreach_opt if dev_mode != "cuda" else None))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    rng = np.random.default_rng(args.seed)
    pin_mem = dev_mode == "cuda"
    non_blocking = dev_mode == "cuda"
    prefetch_depth = 6

    def _run_eval(eval_net: SpecCrossRankerV1) -> tuple[dict[str, float], dict[str, float]]:
        cz, cs = encode_candidates_padded(eval_net, c_r2, c_r3, c_ap, c_md, c_atom, c_natoms, c_pair, device, autocast_ctx, batch_size=eval_bs)
        vc2 = evaluate_crossranker_split(eval_net, val_c2, cz, cs, device, autocast_ctx, batch_size=eval_bs)
        vc3 = evaluate_crossranker_split(eval_net, val_c3, cz, cs, device, autocast_ctx, batch_size=eval_bs)
        return vc2, vc3

    best_score = -1.0
    history = []

    if args.bench_steps == 0 and not args.refit_full:
        t_ev0 = time.time()
        v2_0, v3_0 = _run_eval(model)
        s0 = 0.5 * (v2_0["xattn_mrr25"] + v3_0["xattn_mrr25"])
        print(
            f"[xrank] Ep 00 (warm-start) | c2_cos={v2_0['cos_mrr25']:.5f} c2_xattn={v2_0['xattn_mrr25']:.5f} "
            f"| c3_cos={v3_0['cos_mrr25']:.5f} c3_xattn={v3_0['xattn_mrr25']:.5f} | mean={s0:.5f} ({time.time()-t_ev0:.1f}s)",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        for epoch in range(1, args.epochs + 1):
            model.train()
            is_polish = args.polish_start_epoch > 0 and epoch >= args.polish_start_epoch
            batches = make_hard_isomer_batches(
                n_mol, is_np, mono_mass, fhash, epoch_mols, batch_size, group_size, rng,
                has_ce=has_ce, formula_frac=args.formula_frac, is_polish=is_polish,
            )
            if args.bench_steps > 0:
                batches = batches[: args.bench_steps + 3]
            t_ep = time.time()
            steady_start_t = t_ep if epoch > 1 else None
            steady_steps = 0
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            grp_acc = torch.zeros((), dtype=torch.float32, device=device)
            glb_acc = torch.zeros((), dtype=torch.float32, device=device)
            top1_acc = torch.zeros((), dtype=torch.float32, device=device)

            def _fetch(mids, child_seed):
                return gather_batch_crossranker(
                    mids, r2_u8, r3_pk, ap_pk, md_fp16, atom_u8, n_atoms_arr, pair_triu,
                    elem_t, elem_b, spec_start, spec_count, peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr,
                    np.random.default_rng(child_seed), bucket_caps, pin_memory=pin_mem,
                )

            q = deque()
            next_submit = 0
            while next_submit < min(prefetch_depth, len(batches)):
                q.append(ex.submit(_fetch, batches[next_submit], int(rng.integers(0, 2**31 - 1))))
                next_submit += 1

            n_b = len(batches)
            bench_t0 = None
            bench_n = 0
            for step, _ in enumerate(batches, 1):
                host_batch = q.popleft().result()
                if next_submit < n_b:
                    q.append(ex.submit(_fetch, batches[next_submit], int(rng.integers(0, 2**31 - 1))))
                    next_submit += 1
                dev_batch = tuple(t.to(device, non_blocking=non_blocking) for t in host_batch)

                opt.zero_grad(set_to_none=True)
                with autocast_ctx():
                    loss, l_grp, l_glb, g_top1 = train_model(*dev_batch)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                    opt.step()
                sched.step()

                if step % 4 == 0 or step == n_b:
                    if ema_on_device:
                        with torch.no_grad():
                            ema_d = (0.996 if epoch <= 2 else 0.9985) ** 4
                            torch._foreach_lerp_(
                                [p[0] for p in ema_float_pairs],
                                [p[1].detach().float() for p in ema_float_pairs],
                                1.0 - ema_d,
                            )
                    else:
                        with torch.no_grad():
                            ema_d = (0.996 if epoch <= 2 else 0.9985) ** 4
                            for k, v in model.state_dict().items():
                                if v.is_floating_point():
                                    ema_state[k].lerp_(v.detach().float().cpu(), 1.0 - ema_d)

                loss_acc = loss_acc + loss.detach().float()
                grp_acc = grp_acc + l_grp.detach().float()
                glb_acc = glb_acc + l_glb.detach().float()
                top1_acc = top1_acc + g_top1.detach().float()

                if args.bench_steps > 0:
                    if step == 3:
                        if dev_mode == "tpu":
                            _ = loss_acc.item()
                        elif dev_mode == "cuda":
                            torch.cuda.synchronize()
                        bench_t0 = time.time()
                    elif step > 3:
                        bench_n += 1
                    continue

                if epoch == 1 and step == 2:
                    if dev_mode == "tpu":
                        _ = loss_acc.item()
                    steady_start_t = time.time()
                    steady_steps = 0
                elif steady_start_t is not None:
                    steady_steps += 1

                if args.log_every > 0 and (step % args.log_every == 0 or step == n_b):
                    cur_l = float(loss_acc.item()) / step
                    cur_g = float(grp_acc.item()) / step
                    cur_t1 = float(top1_acc.item()) / step
                    dt = max(1e-3, time.time() - (steady_start_t or t_ep))
                    sps = max(1, steady_steps) / dt
                    mps = sps * batch_size
                    tflops = (step_flops * sps) / 1e12
                    mfu = 100.0 * tflops / max(1e-6, peak_tflops)
                    rem_steps = (args.epochs - epoch) * n_b + (n_b - step)
                    eta_m = (rem_steps / max(1e-6, sps)) / 60.0
                    print(
                        f"[xrank] ep={epoch:02d} step={step:04d}/{n_b} loss={cur_l:.4f} grp={cur_g:.4f} g_top1={cur_t1:.3f} "
                        f"| {sps:.2f} step/s ({mps:.0f} mol/s) | {tflops:.1f} TFLOP/s (MFU {mfu:.1f}%) | ETA {eta_m:.1f}m",
                        flush=True,
                    )

            if args.bench_steps > 0:
                if dev_mode == "tpu":
                    _ = loss_acc.item()
                elif dev_mode == "cuda":
                    torch.cuda.synchronize()
                dt = max(1e-3, time.time() - (bench_t0 or t_ep))
                sps = max(1, bench_n) / dt
                mps = sps * batch_size
                tflops = (step_flops * sps) / 1e12
                mfu = 100.0 * tflops / max(1e-6, peak_tflops)
                ep_min = (n_steps_est / max(1e-6, sps)) / 60.0
                print(
                    f"[BENCH] B={batch_size} G={batch_size//group_size}xK={group_size} buckets={bucket_caps} | "
                    f"{sps:.2f} step/s | {mps:.0f} mol/s | {tflops:.2f} TFLOP/s | MFU={mfu:.1f}% | "
                    f"est_ep={ep_min:.2f}m | 18ep_total={ep_min*18:.1f}m | loss={float(loss_acc.item())/n_b:.4f}",
                    flush=True,
                )
                return

            ep_loss = float(loss_acc.item()) / n_b
            ep_grp = float(grp_acc.item()) / n_b
            ep_glb = float(glb_acc.item()) / n_b
            ep_t1 = float(top1_acc.item()) / n_b
            ep_dt = time.time() - t_ep
            ep_sps = max(1, steady_steps) / max(1e-3, time.time() - (steady_start_t or t_ep))
            ep_tflops = (step_flops * ep_sps) / 1e12
            ep_mfu = 100.0 * ep_tflops / max(1e-6, peak_tflops)
            rec: dict[str, Any] = {
                "epoch": epoch,
                "loss": round(ep_loss, 5),
                "group_loss": round(ep_grp, 5),
                "global_loss": round(ep_glb, 5),
                "group_top1": round(ep_t1, 4),
                "sec": round(ep_dt, 1),
                "mol_per_sec": round(ep_sps * batch_size, 1),
                "tflops": round(ep_tflops, 2),
                "mfu_pct": round(ep_mfu, 2),
                "polish": is_polish,
            }

            if args.refit_full:
                if epoch % args.eval_every == 0 or epoch == args.epochs:
                    raw_sd = {k: v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
                    ema_sd = {k: (v.detach().cpu().to(torch.float16) if v.is_floating_point() else model.state_dict()[k].detach().cpu()) for k, v in ema_state.items()}
                    torch.save(
                        {"state_dict": raw_sd, "epoch": epoch, "use_ema": False, "refit_full": True, "loss": ep_loss, "group_top1": ep_t1, "args": vars(args)},
                        out_dir / args.ckpt_name,
                    )
                    ema_name = args.ckpt_name.replace(".pt", "_ema.pt")
                    torch.save(
                        {"state_dict": ema_sd, "epoch": epoch, "use_ema": True, "refit_full": True, "loss": ep_loss, "group_top1": ep_t1, "args": vars(args)},
                        out_dir / ema_name,
                    )
                    best_score = ep_t1
                    rec["saved_refit_full"] = True
                    if args.kaggle_backup_ds and epoch >= args.backup_min_epoch:
                        _backup_ckpt_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, epoch, ep_t1)
                print(
                    f"[xrank-full] Ep {epoch:02d}/{args.epochs} | loss={ep_loss:.4f} grp={ep_grp:.4f} g_top1={ep_t1:.3f} "
                    f"| {ep_sps*batch_size:.0f} mol/s MFU={ep_mfu:.1f}% | {ep_dt:.1f}s",
                    flush=True,
                )
            elif epoch % args.eval_every == 0 or epoch == args.epochs:
                t_ev = time.time()
                raw_c2, raw_c3 = _run_eval(model)
                ema_cpu_sd = {k: (v.detach().cpu() if v.is_floating_point() else model.state_dict()[k].detach().cpu()) for k, v in ema_state.items()}
                ema_model.load_state_dict(ema_cpu_sd, strict=True)
                ema_model.to(device)
                ema_c2, ema_c3 = _run_eval(ema_model)
                ema_model.cpu()

                raw_s = 0.5 * (raw_c2["xattn_mrr25"] + raw_c3["xattn_mrr25"])
                ema_s = 0.5 * (ema_c2["xattn_mrr25"] + ema_c3["xattn_mrr25"])
                rec.update({
                    "raw_c2": raw_c2, "raw_c3": raw_c3,
                    "ema_c2": ema_c2, "ema_c3": ema_c3,
                    "raw_mean": round(raw_s, 5), "ema_mean": round(ema_s, 5),
                    "eval_sec": round(time.time() - t_ev, 1),
                })
                use_ema = ema_s >= raw_s
                cur_best = ema_s if use_ema else raw_s
                if cur_best > best_score:
                    best_score = cur_best
                    save_sd = (
                        {k: v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu() for k, v in ema_cpu_sd.items()}
                        if use_ema else
                        {k: v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
                    )
                    torch.save(
                        {
                            "state_dict": save_sd,
                            "epoch": epoch,
                            "use_ema": use_ema,
                            "best_score": best_score,
                            "val_c2": ema_c2 if use_ema else raw_c2,
                            "val_c3": ema_c3 if use_ema else raw_c3,
                            "args": vars(args),
                        },
                        out_dir / args.ckpt_name,
                    )
                    rec["saved_best"] = True
                    if args.kaggle_backup_ds and epoch >= args.backup_min_epoch:
                        _backup_ckpt_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, epoch, best_score)

                print(
                    f"[xrank] Ep {epoch:02d}/{args.epochs} | loss={ep_loss:.4f} grp={ep_grp:.4f} g_top1={ep_t1:.3f} "
                    f"| raw=(c2:{raw_c2['xattn_mrr25']:.5f}[cos:{raw_c2['cos_mrr25']:.5f}], c3:{raw_c3['xattn_mrr25']:.5f}[cos:{raw_c3['cos_mrr25']:.5f}]) "
                    f"| ema=(c2:{ema_c2['xattn_mrr25']:.5f}, c3:{ema_c3['xattn_mrr25']:.5f}) "
                    f"| best={best_score:.5f} | {ep_sps*batch_size:.0f} mol/s MFU={ep_mfu:.1f}%",
                    flush=True,
                )
            else:
                print(
                    f"[xrank] Ep {epoch:02d}/{args.epochs} | loss={ep_loss:.4f} grp={ep_grp:.4f} g_top1={ep_t1:.3f} "
                    f"| {ep_sps*batch_size:.0f} mol/s MFU={ep_mfu:.1f}% | {ep_dt:.1f}s",
                    flush=True,
                )
            history.append(rec)
            (out_dir / "progress.json").write_text(
                json.dumps({"best_score": best_score, "last_epoch": epoch, "history": history}, indent=2)
            )

    if args.kaggle_backup_ds and (out_dir / args.ckpt_name).exists():
        _backup_ckpt_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, args.epochs, best_score)
    print(f"[xrank] DONE best={best_score:.5f} total={(time.time()-t0)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()
