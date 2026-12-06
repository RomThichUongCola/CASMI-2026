"""High-throughput TPU (v5e/v6e) / CUDA BF16 trainer for SpecMolGNN-v1 (2D Graphormer + Fourier Peak Transformer)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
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
    ELEM_BIN_DIM,
    ELEM_DIM,
    FP_R2_DIM,
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    expand_peaks_v3_torch,
)
from casmi.specmolgnn import (
    MAX_ATOMS,
    PAIR_TRIU_LEN,
    _PAIR_LUT_NP,
    SpecMolGNNV1,
    expand_graph_v1_torch,
)


def fmt_dur(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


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


def sample_epoch_batches_v3(
    n_mol: int,
    is_np: np.ndarray,
    mono_mass: np.ndarray,
    formula_hash: np.ndarray,
    epoch_mols: int,
    batch_size: int,
    rng: np.random.Generator,
    has_ce: np.ndarray | None = None,
    formula_frac: float = 0.25,
    is_polish: bool = False,
) -> list[np.ndarray]:
    if has_ce is not None:
        np_ce_idx = np.flatnonzero((is_np == 1) & has_ce)
        non_ce_idx = np.flatnonzero((is_np == 0) & has_ce)
        ext_noce_idx = np.flatnonzero(~has_ce)
        if is_polish:
            n_np = int(epoch_mols * 0.60)
            n_non = int(epoch_mols * 0.35)
            n_ext = max(0, epoch_mols - n_np - n_non)
        else:
            n_np = int(epoch_mols * 0.50)
            n_non = int(epoch_mols * 0.30)
            n_ext = max(0, epoch_mols - n_np - n_non)
        parts = []
        if len(np_ce_idx) > 0 and n_np > 0:
            parts.append(rng.choice(np_ce_idx, size=n_np, replace=True))
        if len(non_ce_idx) > 0 and n_non > 0:
            parts.append(rng.choice(non_ce_idx, size=n_non, replace=True))
        if len(ext_noce_idx) > 0 and n_ext > 0:
            parts.append(rng.choice(ext_noce_idx, size=n_ext, replace=True))
        pool = np.concatenate(parts) if parts else np.arange(n_mol)
    else:
        np_idx = np.flatnonzero(is_np == 1)
        non_idx = np.flatnonzero(is_np == 0)
        n_np = min(len(np_idx) * 4, int(epoch_mols * 0.45)) if len(np_idx) > 0 else 0
        n_non = max(0, epoch_mols - n_np)
        parts = []
        if len(np_idx) > 0 and n_np > 0:
            parts.append(rng.choice(np_idx, size=n_np, replace=True))
        if len(non_idx) > 0 and n_non > 0:
            parts.append(rng.choice(non_idx, size=n_non, replace=True))
        pool = np.concatenate(parts) if parts else np.arange(n_mol)
    rng.shuffle(pool)

    n_b = len(pool) // batch_size
    if n_b == 0:
        return [pool[:batch_size]] if len(pool) >= batch_size else []

    n_f = int(n_b * formula_frac)
    n_m = int(n_b * 0.25)
    n_r = n_b - n_f - n_m
    batches: list[np.ndarray] = []

    f_pool = pool[: n_f * batch_size]
    if len(f_pool) >= batch_size:
        order = np.argsort(formula_hash[f_pool], kind="mergesort")
        sf = f_pool[order]
        chunks = [sf[i * batch_size : (i + 1) * batch_size] for i in range(n_f)]
        rng.shuffle(chunks)
        batches.extend(chunks)

    m_pool = pool[n_f * batch_size : (n_f + n_m) * batch_size]
    if len(m_pool) >= batch_size:
        order = np.argsort(mono_mass[m_pool] + rng.normal(0.0, 0.3, size=len(m_pool)))
        sm = m_pool[order]
        chunks = [sm[i * batch_size : (i + 1) * batch_size] for i in range(n_m)]
        rng.shuffle(chunks)
        batches.extend(chunks)

    r_pool = pool[(n_f + n_m) * batch_size : n_b * batch_size]
    for i in range(n_r):
        batches.append(r_pool[i * batch_size : (i + 1) * batch_size])
    rng.shuffle(batches)
    return batches


def compute_gnn_step_flops(
    batch_size: int,
    bucket_specs: list[tuple[int, int]],
    spec_dim: int = 512,
    peak_layers: int = 6,
    fusion_layers: int = 2,
    mol_dim: int = 384,
    mol_layers: int = 6,
) -> float:
    """Analytical forward+backward FLOPs (6x fwd MACs) for SpecMolGNN-v1."""
    fwd = 0.0
    for m_b, p_b in bucket_specs:
        l_peak = p_b + 1
        fwd += m_b * l_peak * 264 * spec_dim * 2.0
        fwd += peak_layers * (m_b * l_peak * 12 * spec_dim * spec_dim * 2.0 + m_b * 2 * l_peak * l_peak * spec_dim * 2.0)
    l_fus = MAX_SPECTRA + 1
    fwd += fusion_layers * (batch_size * l_fus * 12 * spec_dim * spec_dim * 2.0 + batch_size * 2 * l_fus * l_fus * spec_dim * 2.0)
    fwd += batch_size * (spec_dim * 1024 + 1024 * FP_R2_DIM + spec_dim * spec_dim) * 2.0
    # MolGraphormerEncoder: L = 64 (CLS + 63 atoms), 6 layers, d=384
    l_mol = MAX_ATOMS + 1
    fwd += batch_size * MAX_ATOMS * 28 * mol_dim * 2.0
    fwd += mol_layers * (batch_size * l_mol * 12 * mol_dim * mol_dim * 2.0 + batch_size * 2 * l_mol * l_mol * mol_dim * 2.0)
    fwd += batch_size * mol_dim * spec_dim * 2.0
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
def encode_candidates_graph_padded(
    model: SpecMolGNNV1,
    c_atom: np.ndarray,
    c_natoms: np.ndarray,
    c_pair: np.ndarray,
    device: torch.device,
    autocast_ctx,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    nc = len(c_atom)
    if nc == 0:
        return np.zeros((0, 512), dtype=np.float32)
    pad_c = ((nc + batch_size - 1) // batch_size) * batch_size
    cz_l = []
    for st in range(0, pad_c, batch_size):
        ed = min(st + batch_size, nc)
        cur = ed - st
        a_b = np.zeros((batch_size, MAX_ATOMS, 6), dtype=np.uint8)
        n_b = np.ones((batch_size,), dtype=np.uint8)
        p_b = np.full((batch_size, PAIR_TRIU_LEN), 15, dtype=np.uint8)
        if cur > 0:
            a_b[:cur] = c_atom[st:ed]
            n_b[:cur] = np.maximum(c_natoms[st:ed], 1)
            p_b[:cur] = c_pair[st:ed]
        af, bm, sm = expand_graph_v1_torch(
            torch.from_numpy(a_b).to(device),
            torch.from_numpy(n_b).to(device),
            torch.from_numpy(p_b).to(device),
        )
        with autocast_ctx():
            cz_l.append(model.encode_molecules(af, torch.from_numpy(n_b).to(device).long(), bm, sm).float().cpu().numpy())
    return np.concatenate(cz_l, axis=0)[:nc]


@torch.no_grad()
def evaluate_split(
    model: SpecMolGNNV1,
    val_data: dict[str, Any],
    cand_z: np.ndarray,
    device: torch.device,
    autocast_ctx,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    nq = val_data["n_q"]
    if nq == 0:
        return {"evaluated": 0, "cos_mrr25": 0.0, "cos_top1": 0.0, "cos_rec25": 0.0}
    pad_q = ((nq + batch_size - 1) // batch_size) * batch_size
    qz_l = []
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
            out = model.encode_spectra(tpk, t_mt, t_ad, t_pl, t_sv)
        qz_l.append(out["z_spec"].float().cpu().numpy())
    qz = np.concatenate(qz_l, axis=0)[:nq]

    mrr25 = top1 = rec25 = 0.0
    evaluated = 0
    for i in range(nq):
        t_loc, win = val_data["q_true_local"][i], val_data["q_windows"][i]
        if t_loc < 0 or len(win) == 0:
            continue
        evaluated += 1
        t_pos = int(np.flatnonzero(win == t_loc)[0])
        sc = cand_z[win] @ qz[i]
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


class CompiledBucketedGNNStep(nn.Module):
    """Fused 3-bucket (L=32/64/128) spectrum + L=64 Graphormer train step for torch.compile."""

    def __init__(self, base: SpecMolGNNV1, max_peaks: int = 127, w_r2: float = 0.8, w_elem: float = 0.2) -> None:
        super().__init__()
        self.base = base
        self.max_peaks = max_peaks
        self.w_r2 = w_r2
        self.w_elem = w_elem
        self.register_buffer("pair_lut", torch.from_numpy(_PAIR_LUT_NP.copy()), persistent=False)

    def forward(
        self,
        mz0, it0, mt0, ad0, pl0,
        mz1, it1, mt1, ad1, pl1,
        mz2, it2, mt2, ad2, pl2,
        slot_idx, b_sv,
        b_atom, b_natoms, b_pair,
        b_r2, b_et, b_eb,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        buckets = []
        for mz, it, mt, ad, pl in ((mz0, it0, mt0, ad0, pl0), (mz1, it1, mt1, ad1, pl1), (mz2, it2, mt2, ad2, pl2)):
            if mz.shape[-1] > self.max_peaks:
                mz, it, pl = mz[..., : self.max_peaks], it[..., : self.max_peaks], torch.clamp(pl, max=self.max_peaks)
            mz, it, mt = augment_spectra_v3(mz, it, mt, pl)
            pk = expand_peaks_v3_torch(mz.unsqueeze(1), it.unsqueeze(1), mt.unsqueeze(1), pl.unsqueeze(1)).squeeze(1)
            buckets.append((pk, mt, ad, pl))
        af, _, _ = expand_graph_v1_torch(b_atom, b_natoms, b_pair, pair_lut=self.pair_lut)
        out = self.base.encode_spectra_bucketed(buckets, slot_idx, b_sv)
        out["z_mol"] = self.base.mol_encoder.forward_triu(af, b_natoms, b_pair)
        r2_bin = (b_r2 > 0).float()
        losses = self.base.compute_losses(out, r2_bin, b_et, b_eb, w_r2=self.w_r2, w_elem=self.w_elem)
        return losses["total"], losses["clip"], losses["r2_tan"]


def gather_batch_bucketed_gnn(
    mol_ids, atom_u8, n_atoms_arr, pair_triu, r2_u8, elem_t, elem_b,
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
        torch.from_numpy(slot_idx), torch.from_numpy(b_sv),
        torch.from_numpy(np.array(atom_u8[mol_ids], dtype=np.uint8)),
        torch.from_numpy(np.maximum(np.array(n_atoms_arr[mol_ids], dtype=np.uint8), 1)),
        torch.from_numpy(np.array(pair_triu[mol_ids], dtype=np.uint8)),
        torch.from_numpy(np.array(r2_u8[mol_ids], dtype=np.uint8)),
        torch.from_numpy(np.array(elem_t[mol_ids], dtype=np.float32)),
        torch.from_numpy(np.array(elem_b[mol_ids], dtype=np.float32)),
    )
    if pin_memory:
        return tuple(t.pin_memory() for t in tensors)
    return tensors


def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float, on_device: bool = False) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                src = v.detach().float() if on_device else v.detach().float().cpu()
                ema_state[k].lerp_(src, 1.0 - decay)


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
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--epoch-mols", type=int, default=300000)
    ap.add_argument("--max-train-mols", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--no-preload-ram", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--max-peaks", type=int, default=127)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--peak-tflops", type=float, default=0.0)
    ap.add_argument("--w-r2", type=float, default=0.8)
    ap.add_argument("--w-elem", type=float, default=0.2)
    ap.add_argument("--formula-frac", type=float, default=0.25)
    ap.add_argument("--ce-aware-sampling", action="store_true")
    ap.add_argument("--polish-start-epoch", type=int, default=22)
    ap.add_argument("--ckpt-name", default="specmolgnn_v1_fold0.pt")
    ap.add_argument("--kaggle-backup-ds", default="")
    ap.add_argument("--backup-min-epoch", type=int, default=8)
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
        peak_tflops = 989.0 if "h100" in gpu_name else (312.0 if "a100" in gpu_name else 57.5)
    else:
        dev_mode, device, autocast_ctx = "cpu", torch.device("cpu"), nullcontext
        peak_tflops = 1.0
    if args.peak_tflops > 0:
        peak_tflops = args.peak_tflops

    batch_size = args.batch_size
    lr = args.lr
    m32 = ((int(math.ceil(batch_size * 0.75)) + 31) // 32) * 32
    m64 = ((int(math.ceil(batch_size * 0.44)) + 31) // 32) * 32
    m128 = ((int(math.ceil(batch_size * 1.1875)) + 31) // 32) * 32
    bucket_caps = (m32, m64, m128)
    bucket_specs = [(m32, 31), (m64, 63), (m128, args.max_peaks)]
    do_compile = (not args.no_compile) and (dev_mode in ("tpu", "cuda"))
    step_flops = compute_gnn_step_flops(batch_size, bucket_specs)
    eval_bs = min(256, batch_size) if dev_mode == "cpu" else 256
    print(
        f"[gnn] mode={dev_mode} device={device} B={batch_size} buckets={bucket_caps} max_peaks={args.max_peaks} "
        f"lr={lr} compile={do_compile} peak_tflops={peak_tflops:.1f} step_GFLOP={step_flops/1e9:.1f}",
        flush=True,
    )

    v3_meta = json.loads((cache / "meta.json").read_text())
    g_meta = json.loads((gcache / "graph_meta.json").read_text())
    n_mol = int(v3_meta["n_mol"])
    mmap_mode = "r" if args.no_preload_ram else None

    r2_u8 = np.load(cache / "fp_r2_u8.npy", mmap_mode=mmap_mode)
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

    c_r2_ref = np.load(cache / "val_cand_r2_u8.npy", mmap_mode="r")
    c_atom = np.load(gcache / "val_cand_atom_u8.npy")
    c_natoms = np.load(gcache / "val_cand_n_atoms.npy")
    c_pair = np.load(gcache / "val_cand_pair_triu_u8.npy")

    # Strict 1-to-1 cache alignment assertions
    assert len(atom_u8) == len(r2_u8) == n_mol, f"Train mol mismatch: gnn={len(atom_u8)} vs v3={len(r2_u8)} meta={n_mol}"
    assert len(c_atom) == len(c_r2_ref), f"Val cand mismatch: gnn={len(c_atom)} vs v3={len(c_r2_ref)}"
    if "train_keys_sha256" in v3_meta and "train_keys_sha256" in g_meta:
        assert v3_meta["train_keys_sha256"] == g_meta["train_keys_sha256"], "train_keys_sha256 mismatch!"
    print(f"[gnn] Cache alignment VERIFIED: n_mol={n_mol}, n_val_cand={len(c_atom)}", flush=True)

    val_c2 = load_val_split(cache, "val_c2_fold0.npz")
    val_c3 = load_val_split(cache, "val_c3_strict.npz")

    has_ce = None
    if args.ce_aware_sampling:
        has_ce = np.array([bool(np.any(meta_arr[st : st + cnt, 3] > 0.5)) for st, cnt in zip(spec_start, spec_count)], dtype=bool)
        print(
            f"[gnn] CE-aware pools: np_ce={int(((is_np == 1) & has_ce).sum())}, "
            f"non_ce={int(((is_np == 0) & has_ce).sum())}, ext_noce={int((~has_ce).sum())}",
            flush=True,
        )

    model = SpecMolGNNV1().to(device)
    fwd_mod = CompiledBucketedGNNStep(model, max_peaks=args.max_peaks, w_r2=args.w_r2, w_elem=args.w_elem).to(device)
    train_model = torch.compile(fwd_mod) if do_compile else fwd_mod
    ema_on_device = dev_mode in ("cuda", "tpu")
    ema_state = {
        k: (v.detach().float().clone() if ema_on_device else v.detach().float().cpu().clone())
        for k, v in model.state_dict().items()
    }
    ema_float_pairs = [(ema_state[k], v) for k, v in model.state_dict().items() if v.is_floating_point()]
    ema_model = SpecMolGNNV1()

    epoch_mols = args.max_train_mols if args.max_train_mols > 0 else min(args.epoch_mols, n_mol)
    n_steps_est = max(1, epoch_mols // batch_size)
    total_steps = args.epochs * n_steps_est
    warmup_steps = max(1, min(2 * n_steps_est, total_steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=(dev_mode == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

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
                return gather_batch_bucketed_gnn(
                    mids, atom_u8, n_atoms_arr, pair_triu, r2_u8, elem_t, elem_b,
                    spec_start, spec_count, peaks_mz, peaks_it, meta_arr, add_arr, plen_arr, pol_arr,
                    np.random.default_rng(child_seed), bucket_caps, pin_memory=pin_mem,
                )

            q = deque()
            next_submit = 0
            while next_submit < len(batches) and len(q) < prefetch_depth:
                q.append(ex.submit(_fetch, batches[next_submit], int(rng.integers(0, 2**63 - 1))))
                next_submit += 1

            last_tflops = last_mfu = last_step_s = last_mol_s = 0.0
            for si in range(len(batches)):
                ten = q.popleft().result()
                while next_submit < len(batches) and len(q) < prefetch_depth:
                    q.append(ex.submit(_fetch, batches[next_submit], int(rng.integers(0, 2**63 - 1))))
                    next_submit += 1

                d_ten = [t.to(device, non_blocking=non_blocking) for t in ten]
                opt.zero_grad(set_to_none=True)
                with autocast_ctx():
                    loss, clip_val, r2_val = train_model(*d_ten)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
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
                else:
                    ema_every = 16 if dev_mode == "tpu" else 8
                    if (si + 1) % ema_every == 0 or (si + 1) == len(batches):
                        update_ema(ema_state, model, decay=0.9985 ** ema_every, on_device=ema_on_device)

                if epoch == 1 and si == 2:
                    if dev_mode == "tpu":
                        torch.accelerator.synchronize()
                    elif dev_mode == "cuda":
                        torch.cuda.synchronize()
                    steady_start_t = time.time()
                elif steady_start_t is not None:
                    steady_steps += 1

                if args.log_every > 0 and ((si + 1) % args.log_every == 0 or (si + 1) == len(batches) or (epoch == 1 and si + 1 == 10)):
                    if dev_mode == "tpu":
                        torch.accelerator.synchronize()
                    elif dev_mode == "cuda":
                        torch.cuda.synchronize()
                    dt_s = max(1e-3, time.time() - (steady_start_t if steady_start_t is not None else t_ep))
                    n_s = max(1, steady_steps if steady_start_t is not None else (si + 1))
                    last_step_s = n_s / dt_s
                    last_mol_s = last_step_s * batch_size
                    last_tflops = (step_flops * last_step_s) / 1e12
                    last_mfu = 100.0 * last_tflops / max(1e-6, peak_tflops)
                    rem_ep = (len(batches) - (si + 1)) / max(1e-6, last_step_s)
                    rem_tot = rem_ep + (args.epochs - epoch) * (len(batches) / max(1e-6, last_step_s))
                    cur_lr = float(opt.param_groups[0]["lr"])
                    print(
                        f"[gnn ep {epoch}/{args.epochs} step {si+1}/{len(batches)}] "
                        f"loss={loss_acc.item()/(si+1):.4f} clip={clip_acc.item()/(si+1):.4f} "
                        f"r2_tan={r2_tan_acc.item()/(si+1):.4f} lr={cur_lr:.2e} | "
                        f"TFLOP/s={last_tflops:.1f} MFU={last_mfu:.1f}% | "
                        f"step/s={last_step_s:.2f} mol/s={last_mol_s:.0f} | "
                        f"ep_eta={fmt_dur(rem_ep)} total_eta={fmt_dur(rem_tot)}",
                        flush=True,
                    )

            if dev_mode == "tpu":
                torch.accelerator.synchronize()
            elif dev_mode == "cuda":
                torch.cuda.synchronize()
            ep_sec = time.time() - t_ep
            elapsed = time.time() - t0
            eta_sec = (elapsed / epoch) * (args.epochs - epoch)
            rec: dict[str, Any] = {
                "epoch": epoch,
                "steps": len(batches),
                "sec": round(ep_sec, 2),
                "loss": round(float(loss_acc.item() / max(1, len(batches))), 4),
                "clip_loss": round(float(clip_acc.item() / max(1, len(batches))), 4),
                "r2_tan": round(float(r2_tan_acc.item() / max(1, len(batches))), 4),
                "lr": round(float(opt.param_groups[0]["lr"]), 8),
                "logit_scale": round(float(torch.clamp(model.logit_scale.detach().float(), min=-0.5, max=math.log(50.0)).exp().item()), 2),
                "tflops": round(last_tflops, 2),
                "mfu_pct": round(last_mfu, 2),
                "step_per_s": round(last_step_s, 3),
                "mol_per_s": round(last_mol_s, 1),
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(eta_sec, 1),
                "total_eta": fmt_dur(eta_sec),
            }
            if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
                cand_z = encode_candidates_graph_padded(model, c_atom, c_natoms, c_pair, device, autocast_ctx, batch_size=eval_bs)
                rec["raw_c2"] = evaluate_split(model, val_c2, cand_z, device, autocast_ctx, batch_size=eval_bs)
                rec["raw_c3"] = evaluate_split(model, val_c3, cand_z, device, autocast_ctx, batch_size=eval_bs)
                ema_cpu = {k: v.detach().cpu() for k, v in ema_state.items()}
                ema_model.load_state_dict(ema_cpu, strict=True)
                ema_model.to(device)
                cand_ze = encode_candidates_graph_padded(ema_model, c_atom, c_natoms, c_pair, device, autocast_ctx, batch_size=eval_bs)
                rec["ema_c2"] = evaluate_split(ema_model, val_c2, cand_ze, device, autocast_ctx, batch_size=eval_bs)
                rec["ema_c3"] = evaluate_split(ema_model, val_c3, cand_ze, device, autocast_ctx, batch_size=eval_bs)
                ema_model.to("cpu")

                raw_avg = 0.5 * (rec["raw_c2"]["cos_mrr25"] + rec["raw_c3"]["cos_mrr25"])
                ema_avg = 0.5 * (rec["ema_c2"]["cos_mrr25"] + rec["ema_c3"]["cos_mrr25"])
                use_ema = ema_avg >= raw_avg
                score = max(raw_avg, ema_avg)
                if score > best_score:
                    best_score = score
                    best_sd = (
                        {k: v.to(torch.float16) for k, v in ema_cpu.items()}
                        if use_ema
                        else {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
                    )
                    torch.save(
                        {
                            "arch": "SpecMolGNNV1",
                            "epoch": epoch,
                            "use_ema": use_ema,
                            "best_score": round(best_score, 5),
                            "state_dict": best_sd,
                        },
                        out_dir / args.ckpt_name,
                    )
                    if args.kaggle_backup_ds and epoch >= args.backup_min_epoch:
                        _backup_ckpt_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, epoch, best_score)
                elif args.kaggle_backup_ds and epoch == args.epochs and (out_dir / args.ckpt_name).exists():
                    _backup_ckpt_to_kaggle(out_dir, args.ckpt_name, args.kaggle_backup_ds, epoch, best_score)

            history.append(rec)
            print(f"[gnn ep {epoch}/{args.epochs}] {json.dumps(rec)}", flush=True)
            (out_dir / "progress.json").write_text(json.dumps({"best_score": best_score, "last": rec}, indent=2))
            (out_dir / "specmolgnn_v1_eval.json").write_text(
                json.dumps({"best_score": best_score, "elapsed_sec": round(elapsed, 1), "history": history}, indent=2)
            )


if __name__ == "__main__":
    main()
