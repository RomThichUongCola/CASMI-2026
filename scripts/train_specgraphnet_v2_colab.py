"""SpecGraphNet-v2 Colab TPU trainer: 25 epochs, MS/MS augmentations, tight hard negatives, EMA."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

MAX_PEAKS = 128
MAX_SPECTRA = 4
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


def expand_peaks_torch(peaks_mz_it: torch.Tensor, meta: torch.Tensor, peak_len: torch.Tensor) -> torch.Tensor:
    mz, it = peaks_mz_it[..., 0].float(), peaks_mz_it[..., 1].float()
    prec = meta[..., 1:2].float() * 1000.0
    denom_prec = torch.clamp(prec, min=1.0)
    log101 = math.log(101.0)
    out = torch.stack([
        mz / 1000.0,
        torch.sqrt(torch.clamp(it, min=0.0)),
        torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101,
        (prec - mz) / 1000.0,
        mz / denom_prec,
        it,
    ], dim=-1)
    pos = torch.arange(MAX_PEAKS, device=out.device).view(1, 1, MAX_PEAKS)
    return torch.where((pos < peak_len.unsqueeze(-1)).unsqueeze(-1), out, torch.zeros_like(out))


def augment_spectra_gpu(b_mz_it: torch.Tensor, b_meta: torch.Tensor, b_plen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mz, it = b_mz_it[..., 0].float(), b_mz_it[..., 1].float()
    pos = torch.arange(MAX_PEAKS, device=mz.device).view(1, 1, MAX_PEAKS)
    valid = pos < b_plen.unsqueeze(-1)
    it = torch.where(valid, it * torch.exp(torch.randn_like(it) * 0.25), torch.zeros_like(it))
    max_it = it.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    aug_mz_it = torch.stack([mz, (it / max_it).clamp(0.0, 1.0)], dim=-1)
    ppm_scale = 1.0 + torch.randn(b_meta.shape[0], b_meta.shape[1], 1, device=b_meta.device) * 5e-6
    aug_meta = b_meta.clone()
    aug_meta[..., 0:2] = aug_meta[..., 0:2] * ppm_scale
    return aug_mz_it, aug_meta


def expand_mol_feat_torch(fp_count_u8: torch.Tensor, maccs_desc_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cat([torch.log1p(fp_count_u8.float()), maccs_desc_fp16.float()], dim=-1), (fp_count_u8 > 0).float()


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
        qkv = self.qkv(self.norm1(x)).view(b, l, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if q.device.type == "tpu":
            attn_scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            if attn_mask is not None:
                attn_scores = attn_scores + attn_mask
            attn_probs = F.softmax(attn_scores, dim=-1)
            if self.training and self.dropout > 0.0:
                attn_probs = F.dropout(attn_probs, p=self.dropout)
            attn_out = attn_probs @ v
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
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


def soft_tanimoto(pred_probs: torch.Tensor, target_bin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_probs * target_bin).sum(dim=-1)
    return inter / (pred_probs.sum(dim=-1) + target_bin.sum(dim=-1) - inter + eps)


class SpecGraphNet(nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, peak_layers: int = 6, fusion_layers: int = 2, mol_hidden: int = 1024, mol_blocks: int = 3, dropout: float = 0.1, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.grad_checkpoint = grad_checkpoint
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

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        mz_s, nl_s = peaks[..., 0:1], peaks[..., 3:4]
        ang_mz, ang_nl = mz_s * self.fourier_freqs, nl_s * self.fourier_freqs
        return self.peak_in(torch.cat([peaks, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))

    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        peak_emb = self._encode_peaks(peaks.view(bs, p, PEAK_RAW_DIM))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        peak_valid = pos < peak_len.view(bs).unsqueeze(1)
        if self.training:
            peak_valid = peak_valid & ((torch.rand_like(peak_valid.float()) > 0.10) | (pos < 3))
        tok_valid = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), peak_valid], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            if self.training and self.grad_checkpoint:
                x = ckpt_utils.checkpoint(blk, x, attn_mask, use_reentrant=False, preserve_rng_state=(x.device.type != "tpu"))
            else:
                x = blk(x, attn_mask=attn_mask)
        h_spec = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        fusion_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        fusion_mask = torch.where(fusion_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fusion_mask)
        h_mol = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_mol)
        return {
            "h_mol": h_mol, "z_spec": F.normalize(self.spec_proj(h_mol.float()), dim=-1),
            "fp_logits": self.fp_head(h_mol), "elem_pred": self.elem_head(eh), "elem_bin_logits": self.elem_bin_head(eh),
        }

    def encode_molecules(self, mol_feat):
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)

    def forward(self, peaks, meta, adduct_id, peak_len, spec_valid, mol_feat):
        out = self.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)
        out["z_mol"] = self.encode_molecules(mol_feat)
        return out

    def compute_losses(self, out, fp_bin, elem_target, elem_bin):
        z_spec, z_mol = out["z_spec"].float(), out["z_mol"].float()
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits = (z_spec @ z_mol.t()) * scale
        labels = torch.arange(logits.shape[0], device=logits.device)
        clip_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        fp_logits, fp_tgt = out["fp_logits"].float(), fp_bin.float()
        fp_tan = soft_tanimoto(torch.sigmoid(fp_logits), fp_tgt).mean()
        fp_loss = F.binary_cross_entropy_with_logits(fp_logits, fp_tgt) + (1.0 - fp_tan)
        elem_diff = (out["elem_pred"].float() - elem_target.float()).abs()
        smooth_l1 = torch.where(elem_diff < 1.0, 0.5 * elem_diff * elem_diff, elem_diff - 0.5).mean()
        elem_loss = smooth_l1 + 0.5 * F.binary_cross_entropy_with_logits(out["elem_bin_logits"].float(), elem_bin.float())
        return {"total": clip_loss + 2.0 * fp_loss + 0.3 * elem_loss, "clip": clip_loss, "fp_tan": fp_tan}


def load_val_benchmark(cache: Path) -> dict[str, Any]:
    vq = np.load(cache / "val_q.npz", allow_pickle=False)
    vc = np.load(cache / "val_cand_meta.npz", allow_pickle=False)
    c_fp_u8 = np.load(cache / "val_cand_fp_u8.npy")
    c_md_fp16 = np.load(cache / "val_cand_maccs_desc_fp16.npy")
    n_q = int(vq["n_q"])
    win_flat, win_offsets = vq["win_flat"], vq["win_offsets"]
    return {
        "n_q": n_q, "q_masses": vq["q_masses"],
        "q_peaks_mz_it": vq["q_peaks_mz_it"].astype(np.float32), "q_meta": vq["q_meta"].astype(np.float32),
        "q_add": vq["q_add"].astype(np.int64), "q_plen": vq["q_plen"].astype(np.int64),
        "q_svalid": vq["q_svalid"].astype(bool), "q_fp_bin": (vq["q_fp_u8"] > 0).astype(np.float32),
        "q_windows": [win_flat[win_offsets[i] : win_offsets[i + 1]] for i in range(n_q)],
        "q_true_local": vq["q_true_local"].tolist(),
        "c_fp_u8": c_fp_u8, "c_md_fp16": c_md_fp16, "c_fp_bin": (c_fp_u8 > 0).astype(np.float32),
        "c_elem_t": vc["c_elem_t"].astype(np.float32), "c_elem_b": vc["c_elem_b"].astype(np.float32),
    }


@torch.no_grad()
def evaluate_benchmark(model: SpecGraphNet, val_data: dict[str, Any], device: torch.device, autocast_ctx, batch_size: int = 256) -> dict[str, float]:
    model.eval()
    n_q = val_data["n_q"]
    z_spec_l, fp_p_l, el_p_l, el_b_l = [], [], [], []
    for st in range(0, n_q, batch_size):
        ed = min(st + batch_size, n_q)
        t_mz_it = torch.from_numpy(val_data["q_peaks_mz_it"][st:ed]).to(device)
        t_meta = torch.from_numpy(val_data["q_meta"][st:ed]).to(device)
        t_add = torch.from_numpy(val_data["q_add"][st:ed]).to(device)
        t_plen = torch.from_numpy(val_data["q_plen"][st:ed]).to(device)
        t_sv = torch.from_numpy(val_data["q_svalid"][st:ed]).to(device)
        t_p = expand_peaks_torch(t_mz_it, t_meta, t_plen)
        with autocast_ctx():
            out = model.encode_spectra(t_p, t_meta, t_add, t_plen, t_sv)
        z_spec_l.append(out["z_spec"].cpu().numpy())
        fp_p_l.append(torch.sigmoid(out["fp_logits"].float()).cpu().numpy())
        el_p_l.append(out["elem_pred"].float().cpu().numpy())
        el_b_l.append(torch.sigmoid(out["elem_bin_logits"].float()).cpu().numpy())

    z_spec, fp_prob = np.concatenate(z_spec_l), np.concatenate(fp_p_l)
    elem_p, elem_b = np.concatenate(el_p_l), np.concatenate(el_b_l)
    true_fp = val_data["q_fp_bin"]
    inter_s = (fp_prob * true_fp).sum(axis=1)
    soft_tan = float(np.mean(inter_s / (fp_prob.sum(axis=1) + true_fp.sum(axis=1) - inter_s + 1e-6)))
    pred_bin = (fp_prob >= 0.5).astype(np.float32)
    inter_b = (pred_bin * true_fp).sum(axis=1)
    bin_tan = float(np.mean(inter_b / (pred_bin.sum(axis=1) + true_fp.sum(axis=1) - inter_b + 1e-6)))

    c_fp_u8, c_md_fp16 = val_data["c_fp_u8"], val_data["c_md_fp16"]
    c_z_l = []
    for st in range(0, len(c_fp_u8), batch_size):
        ed = min(st + batch_size, len(c_fp_u8))
        t_mf, _ = expand_mol_feat_torch(torch.from_numpy(c_fp_u8[st:ed]).to(device), torch.from_numpy(c_md_fp16[st:ed]).to(device))
        with autocast_ctx():
            c_z_l.append(model.encode_molecules(t_mf).cpu().numpy())
    c_z = np.concatenate(c_z_l)

    c_fp, c_et, c_eb = val_data["c_fp_bin"], val_data["c_elem_t"], val_data["c_elem_b"]
    methods = ("cos_only", "fp_only", "combined")
    mrr25, top1, rec25 = {m: 0.0 for m in methods}, {m: 0.0 for m in methods}, {m: 0.0 for m in methods}
    for qi in range(n_q):
        t_loc, win = val_data["q_true_local"][qi], val_data["q_windows"][qi]
        if t_loc < 0 or len(win) == 0:
            continue
        t_pos = int(np.flatnonzero(win == t_loc)[0])
        s_cos = c_z[win] @ z_spec[qi]
        iw = c_fp[win] @ fp_prob[qi]
        s_fp = iw / (c_fp[win].sum(axis=1) + fp_prob[qi].sum() - iw + 1e-6)
        s_el = -np.mean(np.abs(c_et[win] - elem_p[qi]), axis=1) - 0.5 * np.mean(np.abs(c_eb[win] - elem_b[qi]), axis=1)
        s_comb = s_cos + 0.5 * s_fp + 0.1 * s_el
        for m, scores in zip(methods, (s_cos, s_fp, s_comb)):
            rank = int(np.sum(scores > scores[t_pos])) + 1
            if rank == 1:
                top1[m] += 1.0
            if rank <= 25:
                rec25[m] += 1.0
                mrr25[m] += 1.0 / rank

    res = {"val_soft_tanimoto": soft_tan, "val_bin_tanimoto": bin_tan}
    for m in methods:
        res[f"{m}_mrr25"] = mrr25[m] / n_q
        res[f"{m}_top1"] = top1[m] / n_q
        res[f"{m}_rec25"] = rec25[m] / n_q
    return res


def sample_epoch_batches(n_mol: int, is_np: np.ndarray, mono_mass: np.ndarray, epoch_mols: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    np_idx, non_idx = np.flatnonzero(is_np == 1), np.flatnonzero(is_np == 0)
    n_np = int(epoch_mols * 0.6)
    pool = np.concatenate([
        rng.choice(np_idx, size=n_np, replace=(len(np_idx) < n_np)),
        rng.choice(non_idx, size=epoch_mols - n_np, replace=(len(non_idx) < epoch_mols - n_np)),
    ])
    rng.shuffle(pool)
    n_rand = int(len(pool) * 0.35)
    rand_part, hard_part = pool[:n_rand], pool[n_rand:]
    hard_sorted = hard_part[np.argsort(mono_mass[hard_part] + rng.normal(0.0, 0.5, size=len(hard_part)))]
    batches = [part[b * batch_size : (b + 1) * batch_size] for part in (rand_part, hard_sorted) for b in range(len(part) // batch_size)]
    rng.shuffle(batches)
    return batches


def gather_batch_tensors(mol_ids, fp_u8_arr, md_fp16_arr, elem_t_arr, elem_b_arr, spec_start, spec_count, peaks_mz_it_arr, meta_arr, add_arr, plen_arr, pol_arr, rng):
    b = len(mol_ids)
    b_mz_it = np.zeros((b, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    b_meta = np.zeros((b, MAX_SPECTRA, META_DIM), dtype=np.float32)
    b_add = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_plen = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_svalid = np.zeros((b, MAX_SPECTRA), dtype=bool)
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
                    rest = np.setdiff1d(all_s, np.array(chosen_l))
                    chosen_l.extend(int(x) for x in rng.choice(rest, size=k - 2, replace=False))
                chosen = np.array(chosen_l, dtype=np.int64)
            else:
                chosen = rng.choice(all_s, size=k, replace=False)
        n_sel = len(chosen)
        b_mz_it[bi, :n_sel] = peaks_mz_it_arr[chosen].astype(np.float32)
        b_meta[bi, :n_sel] = meta_arr[chosen].astype(np.float32)
        b_add[bi, :n_sel] = add_arr[chosen]
        b_plen[bi, :n_sel] = plen_arr[chosen]
        b_svalid[bi, :n_sel] = True
    return (
        torch.from_numpy(b_mz_it), torch.from_numpy(b_meta), torch.from_numpy(b_add),
        torch.from_numpy(b_plen), torch.from_numpy(b_svalid),
        torch.from_numpy(fp_u8_arr[mol_ids]), torch.from_numpy(md_fp16_arr[mol_ids]),
        torch.from_numpy(elem_t_arr[mol_ids]), torch.from_numpy(elem_b_arr[mol_ids]),
    )


def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.998) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach().float().cpu(), alpha=1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="/content/cache")
    ap.add_argument("--out-dir", default="/content/out")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--epoch-mols", type=int, default=180000)
    ap.add_argument("--max-train-mols", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    t0 = time.time()
    cache = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(torch, "tpu") and torch.accelerator.is_available():
        dev_mode = "tpu"
        device = torch.device("tpu")
        autocast_ctx = nullcontext
        scaler = None
        hw_name = "TPU"
        batch_size = args.batch_size if args.batch_size > 0 else 256
        lr = args.lr if args.lr > 0 else 6e-4
    elif torch.cuda.is_available():
        dev_mode = "cuda"
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        autocast_ctx = lambda: torch.autocast("cuda", dtype=amp_dtype)
        scaler = None if use_bf16 else torch.amp.GradScaler("cuda")
        hw_name = f"{props.name} ({vram_gb:.1f}GB)"
        batch_size = args.batch_size if args.batch_size > 0 else (512 if vram_gb >= 35.0 else 256)
        lr = args.lr if args.lr > 0 else (8e-4 if vram_gb >= 35.0 else 6e-4)
    else:
        dev_mode = "cpu"
        device = torch.device("cpu")
        autocast_ctx = nullcontext
        scaler = None
        hw_name = "CPU"
        batch_size = args.batch_size if args.batch_size > 0 else 128
        lr = args.lr if args.lr > 0 else 4e-4
    use_ckpt = args.grad_checkpoint or (dev_mode == "tpu")
    print(f"[v2] mode={dev_mode} hw={hw_name} B={batch_size} lr={lr} ckpt={use_ckpt}", flush=True)

    with open(cache / "meta.json") as f:
        n_mol = int(json.load(f)["n_mol"])
    val_data = load_val_benchmark(cache)

    fp_u8_arr = np.load(cache / "fp_count_u8.npy")
    md_fp16_arr = np.load(cache / "maccs_desc_fp16.npy")
    elem_t_arr = np.load(cache / "elem_target.npy")
    elem_b_arr = np.load(cache / "elem_bin.npy")
    mono_mass = np.load(cache / "mono_mass.npy")
    is_np = np.load(cache / "is_np.npy")
    spec_start = np.load(cache / "mol_spec_start.npy")
    spec_count = np.load(cache / "mol_spec_count.npy")
    peaks_mz_it_arr = np.load(cache / "peaks_mz_it_fp16.npy")
    meta_arr = np.load(cache / "meta_fp16.npy")
    add_arr = np.load(cache / "adduct_id.npy")
    plen_arr = np.load(cache / "peak_len.npy")
    pol_arr = np.load(cache / "polarity.npy")

    model = SpecGraphNet(grad_checkpoint=use_ckpt).to(device)
    ema_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    ema_model = SpecGraphNet()

    epoch_mols = args.max_train_mols if args.max_train_mols > 0 else min(args.epoch_mols, n_mol)
    steps_per_epoch = max(1, (int(epoch_mols * 0.35) // batch_size) + (int(epoch_mols * 0.65) // batch_size))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, min(2 * steps_per_epoch, total_steps // 10))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    rng = np.random.default_rng(args.seed)
    best_mrr = -1.0
    history: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
        for epoch in range(1, args.epochs + 1):
            model.train()
            batches = sample_epoch_batches(n_mol, is_np, mono_mass, epoch_mols, batch_size, rng)
            t_ep = time.time()
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            clip_acc = torch.zeros((), dtype=torch.float32, device=device)
            tan_acc = torch.zeros((), dtype=torch.float32, device=device)

            def _fetch(m_ids: np.ndarray):
                return gather_batch_tensors(m_ids, fp_u8_arr, md_fp16_arr, elem_t_arr, elem_b_arr, spec_start, spec_count, peaks_mz_it_arr, meta_arr, add_arr, plen_arr, pol_arr, rng)

            fut = prefetch_ex.submit(_fetch, batches[0])
            for step_i in range(len(batches)):
                tensors = fut.result()
                if step_i + 1 < len(batches):
                    fut = prefetch_ex.submit(_fetch, batches[step_i + 1])
                b_mz_it, b_meta, b_add, b_plen, b_svalid, b_fp_u8, b_md_fp16, b_et, b_eb = [t.to(device) for t in tensors]
                b_mz_it, b_meta = augment_spectra_gpu(b_mz_it, b_meta, b_plen)
                b_peaks = expand_peaks_torch(b_mz_it, b_meta, b_plen)
                b_mfeat, b_fp = expand_mol_feat_torch(b_fp_u8, b_md_fp16)

                opt.zero_grad(set_to_none=True)
                with autocast_ctx():
                    out = model(b_peaks, b_meta, b_add, b_plen, b_svalid, b_mfeat)
                    losses = model.compute_losses(out, b_fp, b_et, b_eb)
                    loss = losses["total"]
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                loss_acc = loss_acc + loss.detach().float()
                clip_acc = clip_acc + losses["clip"].detach().float()
                tan_acc = tan_acc + losses["fp_tan"].detach().float()

                if dev_mode == "tpu" and (step_i + 1) % 32 == 0:
                    torch.accelerator.synchronize()
                ema_every = 64 if dev_mode == "tpu" else 8
                ema_decay = 0.998 ** ema_every
                if (step_i + 1) % ema_every == 0 or (step_i + 1) == len(batches):
                    update_ema(ema_state, model, decay=ema_decay)
                if (step_i + 1) % 200 == 0:
                    print(f"[v2 ep {epoch} step {step_i+1}/{len(batches)}] dt={time.time()-t_ep:.1f}s sps={(step_i+1)/max(time.time()-t_ep,1e-6):.2f}", flush=True)

            if dev_mode == "tpu":
                torch.accelerator.synchronize()
            elif dev_mode == "cuda":
                torch.cuda.synchronize()
            loss_val = float(loss_acc.cpu().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {loss_val}")

            dt = time.time() - t_ep
            n_b = len(batches)
            rec: dict[str, Any] = {
                "epoch": epoch, "steps": n_b, "sec": round(dt, 2),
                "steps_per_sec": round(n_b / max(dt, 1e-6), 2),
                "train_loss": round(loss_val / n_b, 4),
                "train_clip": round(float(clip_acc.cpu().item()) / n_b, 4),
                "train_soft_tan": round(float(tan_acc.cpu().item()) / n_b, 4),
            }

            if epoch % 3 == 0 or epoch == args.epochs:
                raw_m = evaluate_benchmark(model, val_data, device, autocast_ctx, batch_size=min(256, batch_size))
                ema_model.to(device)
                ema_model.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
                ema_m = evaluate_benchmark(ema_model, val_data, device, autocast_ctx, batch_size=min(256, batch_size))
                ema_model.cpu()
                rec.update({f"raw_{k}": round(v, 4) for k, v in raw_m.items()})
                rec.update({f"ema_{k}": round(v, 4) for k, v in ema_m.items()})
                if ema_m["combined_mrr25"] > best_mrr:
                    best_mrr = ema_m["combined_mrr25"]
                    torch.save({"epoch": epoch, "val_metrics": ema_m, "state_dict": {k: v.half() for k, v in ema_state.items()}}, out_dir / "specgraphnet_v2_fold0.pt")
                if raw_m["combined_mrr25"] > best_mrr:
                    best_mrr = raw_m["combined_mrr25"]
                    torch.save({"epoch": epoch, "val_metrics": raw_m, "state_dict": {k: v.detach().cpu().half() for k, v in model.state_dict().items()}}, out_dir / "specgraphnet_v2_fold0.pt")

            history.append(rec)
            with open(out_dir / "progress.json", "w") as pf:
                json.dump({"epoch": epoch, "best_combined_mrr25": best_mrr, "last": rec}, pf, indent=2)
            print(f"[v2 epoch {epoch}/{args.epochs}] {json.dumps(rec)}", flush=True)

    with open(out_dir / "specgraphnet_v2_eval.json", "w") as f:
        json.dump({"hw": hw_name, "batch_size": batch_size, "lr": lr, "total_sec": round(time.time() - t0, 1), "best_combined_mrr25": best_mrr, "history": history}, f, indent=2)
    print(f"[v2 done] Best combined_mrr25={best_mrr:.4f}", flush=True)


if __name__ == "__main__":
    main()
