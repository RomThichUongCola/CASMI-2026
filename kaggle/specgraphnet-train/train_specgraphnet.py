"""Self-contained SpecGraphNet-v1 training & Fold-0 Class-2 validation on Kaggle GPU."""

from __future__ import annotations

import glob
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PEAKS = 128
MAX_SPECTRA = 4
PEAK_RAW_DIM = 6
META_DIM = 6
FP_DIM = 4096
MACCS_DIM = 167
DESC_DIM = 20
MOL_FEAT_DIM = FP_DIM + MACCS_DIM + DESC_DIM  # 4283
ELEM_DIM = 11
ELEM_BIN_DIM = 6

ADDUCT_VOCAB = [
    "<unk>",
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+C2H4O2-H]-",
    "[M+CH3COO]-",
    "[M]+",
    "[M]-",
]


def expand_peaks_torch(
    peaks_mz_it: torch.Tensor,
    meta: torch.Tensor,
    peak_len: torch.Tensor,
) -> torch.Tensor:
    mz = peaks_mz_it[..., 0].float()
    it = peaks_mz_it[..., 1].float()
    prec = meta[..., 1:2].float() * 1000.0
    denom_prec = torch.clamp(prec, min=1.0)

    log101 = math.log(101.0)
    f0 = mz / 1000.0
    f1 = torch.sqrt(torch.clamp(it, min=0.0))
    f2 = torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101
    f3 = (prec - mz) / 1000.0
    f4 = mz / denom_prec
    f5 = it

    out = torch.stack([f0, f1, f2, f3, f4, f5], dim=-1)
    pos = torch.arange(MAX_PEAKS, device=out.device).view(1, 1, MAX_PEAKS)
    valid = (pos < peak_len.unsqueeze(-1)).unsqueeze(-1)
    return torch.where(valid, out, torch.zeros_like(out))


def expand_mol_feat_torch(
    fp_count_u8: torch.Tensor,
    maccs_desc_fp16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    counts = fp_count_u8.float()
    fp_log = torch.log1p(counts)
    fp_bin = (fp_count_u8 > 0).float()
    mol_feat = torch.cat([fp_log, maccs_desc_fp16.float()], dim=-1)
    return mol_feat, fp_bin


class PreLNBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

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
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, l, d)
        x = x + self.drop(self.out_proj(attn_out))

        h2 = self.norm2(x)
        ff = self.ff2(self.drop(F.gelu(self.ff1(h2))))
        x = x + self.drop(ff)
        return x


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


def soft_tanimoto(pred_probs: torch.Tensor, target_bin: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_probs * target_bin).sum(dim=-1)
    union = pred_probs.sum(dim=-1) + target_bin.sum(dim=-1) - inter
    return inter / (union + eps)


class SpecGraphNet(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        peak_layers: int = 6,
        fusion_layers: int = 2,
        mol_hidden: int = 1024,
        mol_blocks: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        freqs = (2.0 ** torch.linspace(-2.0, 7.0, 16)) * math.pi
        self.register_buffer("fourier_freqs", freqs, persistent=True)

        self.peak_in = nn.Linear(PEAK_RAW_DIM + 64, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.peak_blocks = nn.ModuleList(
            [PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)]
        )
        self.peak_norm = nn.LayerNorm(d_model)

        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList(
            [PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)]
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_head = nn.Sequential(
            nn.Linear(d_model, 1024),
            nn.GELU(),
            nn.Linear(1024, FP_DIM),
        )
        self.elem_trunk = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
        )
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)

        self.mol_in = nn.Sequential(
            nn.Linear(MOL_FEAT_DIM, mol_hidden),
            nn.LayerNorm(mol_hidden),
            nn.GELU(),
        )
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        mz_scaled = peaks[..., 0:1]
        nl_scaled = peaks[..., 3:4]
        ang_mz = mz_scaled * self.fourier_freqs
        ang_nl = nl_scaled * self.fourier_freqs
        feat = torch.cat(
            [peaks, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)],
            dim=-1,
        )
        return self.peak_in(feat)

    def encode_spectra(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, s, p, _ = peaks.shape
        bs = b * s

        peaks_flat = peaks.view(bs, p, PEAK_RAW_DIM)
        meta_flat = meta.view(bs, META_DIM)
        add_flat = adduct_id.view(bs)
        plen_flat = peak_len.view(bs)

        peak_emb = self._encode_peaks(peaks_flat)
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model)
        cls_tok = cls_tok + self.meta_proj(meta_flat).unsqueeze(1) + self.adduct_emb(add_flat).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)

        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        peak_valid = pos < plen_flat.unsqueeze(1)
        cls_valid = torch.ones((bs, 1), dtype=torch.bool, device=peaks.device)
        tok_valid = torch.cat([cls_valid, peak_valid], dim=1)

        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.peak_norm(x)
        h_spec = x[:, 0, :].view(b, s, self.d_model)

        cls_mol = self.cls_mol.expand(b, 1, self.d_model)
        y = torch.cat([cls_mol, h_spec], dim=1)
        cls_m_valid = torch.ones((b, 1), dtype=torch.bool, device=peaks.device)
        fusion_valid = torch.cat([cls_m_valid, spec_valid.bool()], dim=1)
        fusion_mask = torch.where(fusion_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)

        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fusion_mask)
        y = self.fusion_norm(y)
        h_mol = y[:, 0, :]

        z_spec = F.normalize(self.spec_proj(h_mol.float()), dim=-1)
        fp_logits = self.fp_head(h_mol)
        elem_h = self.elem_trunk(h_mol)
        elem_pred = self.elem_head(elem_h)
        elem_bin_logits = self.elem_bin_head(elem_h)

        return {
            "h_mol": h_mol,
            "z_spec": z_spec,
            "fp_logits": fp_logits,
            "elem_pred": elem_pred,
            "elem_bin_logits": elem_bin_logits,
        }

    def encode_molecules(self, mol_feat: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)

    def forward(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
        mol_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)
        out["z_mol"] = self.encode_molecules(mol_feat)
        return out

    def compute_losses(
        self,
        out: dict[str, torch.Tensor],
        fp_bin: torch.Tensor,
        elem_target: torch.Tensor,
        elem_bin: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_spec = out["z_spec"].float()
        z_mol = out["z_mol"].float()
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits = (z_spec @ z_mol.t()) * scale
        labels = torch.arange(logits.shape[0], device=logits.device)
        clip_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))

        fp_logits = out["fp_logits"].float()
        fp_tgt = fp_bin.float()
        fp_bce = F.binary_cross_entropy_with_logits(fp_logits, fp_tgt)
        fp_tan = soft_tanimoto(torch.sigmoid(fp_logits), fp_tgt).mean()
        fp_loss = fp_bce + (1.0 - fp_tan)

        elem_pred = out["elem_pred"].float()
        elem_bin_logits = out["elem_bin_logits"].float()
        elem_diff = (elem_pred - elem_target.float()).abs()
        smooth_l1 = torch.where(elem_diff < 1.0, 0.5 * elem_diff * elem_diff, elem_diff - 0.5).mean()
        elem_loss = smooth_l1 + 0.5 * F.binary_cross_entropy_with_logits(elem_bin_logits, elem_bin.float())

        total = clip_loss + 2.0 * fp_loss + 0.3 * elem_loss
        return {
            "total": total,
            "clip": clip_loss,
            "fp": fp_loss,
            "fp_tan": fp_tan,
            "elem": elem_loss,
        }


def load_val_benchmark(cache: Path) -> dict[str, Any]:
    vq = np.load(cache / "val_q.npz", allow_pickle=False)
    vc = np.load(cache / "val_cand_meta.npz", allow_pickle=False)
    c_fp_u8 = np.load(cache / "val_cand_fp_u8.npy")
    c_md_fp16 = np.load(cache / "val_cand_maccs_desc_fp16.npy")

    n_q = int(vq["n_q"])
    win_flat = vq["win_flat"]
    win_offsets = vq["win_offsets"]
    q_windows = [win_flat[win_offsets[i] : win_offsets[i + 1]] for i in range(n_q)]

    return {
        "n_q": n_q,
        "q_masses": vq["q_masses"],
        "q_peaks_mz_it": vq["q_peaks_mz_it"].astype(np.float32),
        "q_meta": vq["q_meta"].astype(np.float32),
        "q_add": vq["q_add"].astype(np.int64),
        "q_plen": vq["q_plen"].astype(np.int64),
        "q_svalid": vq["q_svalid"].astype(bool),
        "q_fp_bin": (vq["q_fp_u8"] > 0).astype(np.float32),
        "q_windows": q_windows,
        "q_true_local": vq["q_true_local"].tolist(),
        "c_fp_u8": c_fp_u8,
        "c_md_fp16": c_md_fp16,
        "c_fp_bin": (c_fp_u8 > 0).astype(np.float32),
        "c_elem_t": vc["c_elem_t"].astype(np.float32),
        "c_elem_b": vc["c_elem_b"].astype(np.float32),
        "c_masses": vc["c_masses"].astype(np.float64),
    }


@torch.no_grad()
def evaluate_benchmark(
    model: SpecGraphNet,
    val_data: dict[str, Any],
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    n_q = val_data["n_q"]
    z_spec_list, fp_prob_list, elem_p_list, elem_b_list = [], [], [], []
    for st in range(0, n_q, batch_size):
        ed = min(st + batch_size, n_q)
        t_mz_it = torch.from_numpy(val_data["q_peaks_mz_it"][st:ed]).to(device)
        t_meta = torch.from_numpy(val_data["q_meta"][st:ed]).to(device)
        t_add = torch.from_numpy(val_data["q_add"][st:ed]).to(device)
        t_plen = torch.from_numpy(val_data["q_plen"][st:ed]).to(device)
        t_svalid = torch.from_numpy(val_data["q_svalid"][st:ed]).to(device)
        t_peaks = expand_peaks_torch(t_mz_it, t_meta, t_plen)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.encode_spectra(t_peaks, t_meta, t_add, t_plen, t_svalid)
        z_spec_list.append(out["z_spec"].cpu().numpy())
        fp_prob_list.append(torch.sigmoid(out["fp_logits"].float()).cpu().numpy())
        elem_p_list.append(out["elem_pred"].float().cpu().numpy())
        elem_b_list.append(torch.sigmoid(out["elem_bin_logits"].float()).cpu().numpy())

    z_spec = np.concatenate(z_spec_list, axis=0)
    fp_prob = np.concatenate(fp_prob_list, axis=0)
    elem_p = np.concatenate(elem_p_list, axis=0)
    elem_b = np.concatenate(elem_b_list, axis=0)

    true_fp = val_data["q_fp_bin"]
    inter_s = (fp_prob * true_fp).sum(axis=1)
    union_s = fp_prob.sum(axis=1) + true_fp.sum(axis=1) - inter_s
    soft_tan = float(np.mean(inter_s / (union_s + 1e-6)))

    pred_bin = (fp_prob >= 0.5).astype(np.float32)
    inter_b = (pred_bin * true_fp).sum(axis=1)
    union_b = pred_bin.sum(axis=1) + true_fp.sum(axis=1) - inter_b
    bin_tan = float(np.mean(inter_b / (union_b + 1e-6)))

    c_fp_u8 = val_data["c_fp_u8"]
    c_md_fp16 = val_data["c_md_fp16"]
    n_c = len(c_fp_u8)
    c_z_list = []
    for st in range(0, n_c, batch_size):
        ed = min(st + batch_size, n_c)
        t_fp = torch.from_numpy(c_fp_u8[st:ed]).to(device)
        t_md = torch.from_numpy(c_md_fp16[st:ed]).to(device)
        t_mfeat, _ = expand_mol_feat_torch(t_fp, t_md)
        with torch.autocast("cuda", dtype=torch.float16):
            cz = model.encode_molecules(t_mfeat)
        c_z_list.append(cz.cpu().numpy())
    c_z = np.concatenate(c_z_list, axis=0)

    c_fp = val_data["c_fp_bin"]
    c_et = val_data["c_elem_t"]
    c_eb = val_data["c_elem_b"]
    c_masses = val_data["c_masses"]

    methods = ("mass_only", "cos_only", "fp_only", "combined")
    mrr25 = {m: 0.0 for m in methods}
    top1 = {m: 0.0 for m in methods}
    rec25 = {m: 0.0 for m in methods}

    for qi in range(n_q):
        t_loc = val_data["q_true_local"][qi]
        win = val_data["q_windows"][qi]
        if t_loc < 0 or len(win) == 0:
            continue
        t_pos = int(np.flatnonzero(win == t_loc)[0])

        s_mass = -np.abs(c_masses[win] - val_data["q_masses"][qi])
        s_cos = c_z[win] @ z_spec[qi]
        inter_w = c_fp[win] @ fp_prob[qi]
        union_w = c_fp[win].sum(axis=1) + fp_prob[qi].sum() - inter_w
        s_fp = inter_w / (union_w + 1e-6)
        s_elem = -np.mean(np.abs(c_et[win] - elem_p[qi]), axis=1) - 0.5 * np.mean(
            np.abs(c_eb[win] - elem_b[qi]), axis=1
        )
        s_comb = s_cos + 0.5 * s_fp + 0.1 * s_elem

        for m, scores in zip(methods, (s_mass, s_cos, s_fp, s_comb)):
            rank = int(np.sum(scores > scores[t_pos])) + 1
            if rank == 1:
                top1[m] += 1.0
            if rank <= 25:
                rec25[m] += 1.0
                mrr25[m] += 1.0 / rank

    res: dict[str, float] = {
        "val_soft_tanimoto": soft_tan,
        "val_bin_tanimoto": bin_tan,
        "coverage_10ppm": sum(1 for t in val_data["q_true_local"] if t >= 0) / n_q,
    }
    for m in methods:
        res[f"{m}_mrr25"] = mrr25[m] / n_q
        res[f"{m}_top1"] = top1[m] / n_q
        res[f"{m}_rec25"] = rec25[m] / n_q
    return res


def sample_epoch_batches(
    n_mol: int,
    is_np: np.ndarray,
    mono_mass: np.ndarray,
    epoch_mols: int,
    batch_size: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    np_idx = np.flatnonzero(is_np == 1)
    non_idx = np.flatnonzero(is_np == 0)
    n_np = int(epoch_mols * 0.6)
    n_non = epoch_mols - n_np

    sel_np = rng.choice(np_idx, size=n_np, replace=(len(np_idx) < n_np))
    sel_non = rng.choice(non_idx, size=n_non, replace=(len(non_idx) < n_non))
    pool = np.concatenate([sel_np, sel_non])
    rng.shuffle(pool)

    half = len(pool) // 2
    rand_part = pool[:half]
    hard_part = pool[half:]

    noisy_mass = mono_mass[hard_part] + rng.normal(0.0, 2.0, size=len(hard_part))
    hard_sorted = hard_part[np.argsort(noisy_mass)]

    batches: list[np.ndarray] = []
    for part in (rand_part, hard_sorted):
        n_b = len(part) // batch_size
        for b in range(n_b):
            batches.append(part[b * batch_size : (b + 1) * batch_size])
    rng.shuffle(batches)
    return batches


def gather_batch_tensors(
    mol_ids: np.ndarray,
    fp_u8_arr: np.ndarray,
    md_fp16_arr: np.ndarray,
    elem_t_arr: np.ndarray,
    elem_b_arr: np.ndarray,
    spec_start: np.ndarray,
    spec_count: np.ndarray,
    peaks_mz_it_arr: np.ndarray,
    meta_arr: np.ndarray,
    add_arr: np.ndarray,
    plen_arr: np.ndarray,
    pol_arr: np.ndarray,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, ...]:
    b = len(mol_ids)
    b_mz_it = np.zeros((b, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    b_meta = np.zeros((b, MAX_SPECTRA, META_DIM), dtype=np.float32)
    b_add = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_plen = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_svalid = np.zeros((b, MAX_SPECTRA), dtype=bool)

    for bi, mid in enumerate(mol_ids):
        st = int(spec_start[mid])
        cnt = int(spec_count[mid])
        k = int(rng.integers(1, min(MAX_SPECTRA, cnt) + 1))
        if cnt <= MAX_SPECTRA:
            chosen = np.arange(st, st + cnt)
            if k < cnt:
                chosen = rng.choice(chosen, size=k, replace=False)
        else:
            all_s = np.arange(st, st + cnt)
            pols = pol_arr[st : st + cnt]
            pos_s = all_s[pols > 0]
            neg_s = all_s[pols < 0]
            if k >= 2 and len(pos_s) > 0 and len(neg_s) > 0:
                c1 = int(rng.choice(pos_s))
                c2 = int(rng.choice(neg_s))
                chosen_l = [c1, c2]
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
        torch.from_numpy(b_mz_it),
        torch.from_numpy(b_meta),
        torch.from_numpy(b_add),
        torch.from_numpy(b_plen),
        torch.from_numpy(b_svalid),
        torch.from_numpy(fp_u8_arr[mol_ids]),
        torch.from_numpy(md_fp16_arr[mol_ids]),
        torch.from_numpy(elem_t_arr[mol_ids]),
        torch.from_numpy(elem_b_arr[mol_ids]),
    )


def main() -> None:
    t0 = time.time()
    meta_hits = sorted(glob.glob("/kaggle/input/**/meta.json", recursive=True))
    assert meta_hits, "Cache meta.json not found under /kaggle/input!"
    cache = Path(meta_hits[0]).parent
    out_dir = Path("/kaggle/working")

    assert torch.cuda.is_available(), "CUDA GPU required!"
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    device = torch.device("cuda:0")
    batch_size = 256
    lr = 6e-4
    epochs = 15
    epoch_mols = 180000
    print(f"[init] GPUs={n_gpus} {gpu_names}, batch_size={batch_size}, lr={lr}, cache={cache}", flush=True)

    with open(cache / "meta.json") as f:
        meta_info = json.load(f)
    n_mol, n_spec = int(meta_info["n_mol"]), int(meta_info["n_spec"])
    print(f"[cache] Loaded meta: n_mol={n_mol}, n_spec={n_spec}", flush=True)

    val_data = load_val_benchmark(cache)
    print(f"[val] Loaded {val_data['n_q']} Fold-0 queries", flush=True)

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

    base_model = SpecGraphNet().to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    model: nn.Module = nn.DataParallel(base_model) if n_gpus >= 2 else base_model
    print(f"[model] SpecGraphNet params: {n_params:,}", flush=True)

    steps_per_epoch = (epoch_mols // 2 // batch_size) * 2
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.05 * total_steps))

    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=0.02)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    rng = np.random.default_rng(20261123)
    best_mrr = -1.0
    history: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
        for epoch in range(1, epochs + 1):
            model.train()
            batches = sample_epoch_batches(n_mol, is_np, mono_mass, epoch_mols, batch_size, rng)
            t_ep = time.time()
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            clip_acc = torch.zeros((), dtype=torch.float32, device=device)
            fp_acc = torch.zeros((), dtype=torch.float32, device=device)
            tan_acc = torch.zeros((), dtype=torch.float32, device=device)

            def _fetch(m_ids: np.ndarray) -> tuple[torch.Tensor, ...]:
                return gather_batch_tensors(
                    m_ids, fp_u8_arr, md_fp16_arr, elem_t_arr, elem_b_arr,
                    spec_start, spec_count, peaks_mz_it_arr, meta_arr, add_arr, plen_arr, pol_arr, rng,
                )

            fut = prefetch_ex.submit(_fetch, batches[0])
            for step_i in range(len(batches)):
                tensors = fut.result()
                if step_i + 1 < len(batches):
                    fut = prefetch_ex.submit(_fetch, batches[step_i + 1])

                b_mz_it, b_meta, b_add, b_plen, b_svalid, b_fp_u8, b_md_fp16, b_et, b_eb = [
                    t.to(device, non_blocking=True) for t in tensors
                ]
                b_peaks = expand_peaks_torch(b_mz_it, b_meta, b_plen)
                b_mfeat, b_fp = expand_mol_feat_torch(b_fp_u8, b_md_fp16)

                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(b_peaks, b_meta, b_add, b_plen, b_svalid, b_mfeat)
                    losses = base_model.compute_losses(out, b_fp, b_et, b_eb)
                    loss = losses["total"]
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

                loss_acc = loss_acc + loss.detach().float()
                clip_acc = clip_acc + losses["clip"].detach().float()
                fp_acc = fp_acc + losses["fp"].detach().float()
                tan_acc = tan_acc + losses["fp_tan"].detach().float()

            torch.cuda.synchronize()
            loss_val = float(loss_acc.cpu().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite epoch loss at epoch {epoch}: {loss_val}")

            dt = time.time() - t_ep
            n_b = len(batches)
            rec: dict[str, Any] = {
                "epoch": epoch,
                "steps": n_b,
                "sec": round(dt, 2),
                "steps_per_sec": round(n_b / max(dt, 1e-6), 2),
                "train_loss": round(loss_val / n_b, 4),
                "train_clip": round(float(clip_acc.cpu().item()) / n_b, 4),
                "train_fp": round(float(fp_acc.cpu().item()) / n_b, 4),
                "train_soft_tan": round(float(tan_acc.cpu().item()) / n_b, 4),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
            }

            if epoch % 3 == 0 or epoch == epochs:
                val_metrics = evaluate_benchmark(base_model, val_data, device, batch_size=256)
                rec.update({k: round(v, 4) for k, v in val_metrics.items()})
                if val_metrics["combined_mrr25"] > best_mrr:
                    best_mrr = val_metrics["combined_mrr25"]
                    fp16_sd = {k: v.detach().cpu().half() for k, v in base_model.state_dict().items()}
                    torch.save(
                        {"epoch": epoch, "val_metrics": val_metrics, "state_dict": fp16_sd},
                        out_dir / "specgraphnet_v1_fold0.pt",
                    )

            history.append(rec)
            print(f"[epoch {epoch}/{epochs}] {json.dumps(rec)}", flush=True)

    summary = {
        "gpus": gpu_names,
        "batch_size": batch_size,
        "lr": lr,
        "total_sec": round(time.time() - t0, 1),
        "best_combined_mrr25": best_mrr,
        "history": history,
    }
    with open(out_dir / "specgraphnet_v1_eval.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] Best combined_mrr25={best_mrr:.4f}, total_sec={summary['total_sec']}", flush=True)


if __name__ == "__main__":
    main()
