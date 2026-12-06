"""SpecGraphNet-v3 Standalone Kaggle 2x T4 GPU Trainer (10h time-budgeted)."""

from __future__ import annotations

import argparse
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
import torch.utils.checkpoint as ckpt_utils

MAX_PEAKS = 128
MAX_SPECTRA = 6
PEAK_RAW_DIM = 8
META_DIM = 6
FP_R2_DIM = 4096
FP_R3_DIM = 2048
FP_AP_DIM = 2048
MACCS_DESC_DIM = 186
MOL_FEAT_DIM = FP_R2_DIM + FP_R3_DIM + FP_AP_DIM + MACCS_DESC_DIM  # 8378
ELEM_DIM = 11
ELEM_BIN_DIM = 6
N_FOURIER = 24
N_ADDUCTS = 14
TIME_BUDGET_S = 36000.0  # 10.0h safe cap inside Kaggle 12h GPU limit


def expand_peaks_v3_torch(peaks_mz: torch.Tensor, peaks_it_u16: torch.Tensor, meta: torch.Tensor, peak_len: torch.Tensor) -> torch.Tensor:
    mz = peaks_mz.float()
    it = peaks_it_u16.float() / 65535.0
    prec = torch.clamp(meta[..., 1:2].float() * 1000.0, min=1.0)
    nl = prec - mz
    log101 = math.log(101.0)
    out = torch.stack([
        mz / 1000.0,
        torch.sqrt(torch.clamp(it, min=0.0)),
        torch.log1p(100.0 * torch.clamp(it, min=0.0)) / log101,
        nl / 1000.0,
        mz / prec,
        it,
        mz - torch.round(mz),
        nl - torch.round(nl),
    ], dim=-1)
    pos = torch.arange(MAX_PEAKS, device=out.device).view(1, 1, MAX_PEAKS)
    return torch.where((pos < peak_len.unsqueeze(-1)).unsqueeze(-1), out, torch.zeros_like(out))


def augment_spectra_v3(b_mz: torch.Tensor, b_it: torch.Tensor, b_mt: torch.Tensor, b_pl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos = torch.arange(MAX_PEAKS, device=b_mz.device).view(1, 1, MAX_PEAKS)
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


def expand_mol_feat_v3_torch(fp_r2_u8: torch.Tensor, fp_r3_in: torch.Tensor, fp_ap_in: torch.Tensor, maccs_desc_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r3_bin = fp_r3_in.float() if fp_r3_in.shape[-1] == FP_R3_DIM else ((fp_r3_in.unsqueeze(-1) >> torch.arange(7, -1, -1, device=fp_r3_in.device, dtype=torch.uint8)) & 1).reshape(fp_r3_in.shape[0], FP_R3_DIM).float()
    ap_bin = fp_ap_in.float() if fp_ap_in.shape[-1] == FP_AP_DIM else ((fp_ap_in.unsqueeze(-1) >> torch.arange(7, -1, -1, device=fp_ap_in.device, dtype=torch.uint8)) & 1).reshape(fp_ap_in.shape[0], FP_AP_DIM).float()
    mol_feat = torch.cat([torch.log1p(fp_r2_u8.float()), r3_bin, ap_bin, maccs_desc_fp16.float()], dim=-1)
    return mol_feat, (fp_r2_u8 > 0).float(), r3_bin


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
        attn_out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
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


class SpecGraphNetV3(nn.Module):
    def __init__(self, d_model: int = 512, nhead: int = 8, peak_layers: int = 6, fusion_layers: int = 2, mol_hidden: int = 1024, mol_blocks: int = 4, dropout: float = 0.1, grad_checkpoint: bool = True) -> None:
        super().__init__()
        self.d_model, self.grad_checkpoint = d_model, grad_checkpoint
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, N_FOURIER)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 4 * N_FOURIER, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(N_ADDUCTS, d_model)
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

    def encode_spectra(self, peaks: torch.Tensor, meta: torch.Tensor, adduct_id: torch.Tensor, peak_len: torch.Tensor, spec_valid: torch.Tensor) -> dict[str, torch.Tensor]:
        b, s, p, _ = peaks.shape
        bs = b * s
        pk = peaks.view(bs, p, PEAK_RAW_DIM)
        ang_mz, ang_nl = pk[..., 0:1] * self.fourier_freqs, pk[..., 3:4] * self.fourier_freqs
        peak_emb = self.peak_in(torch.cat([pk, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        pv = pos < peak_len.view(bs).unsqueeze(1)
        if self.training:
            pv = pv & ((torch.rand_like(pv.float()) > 0.10) | (pos < 3))
        tv = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), pv], dim=1)
        attn_mask = torch.where(tv, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = ckpt_utils.checkpoint(blk, x, attn_mask, use_reentrant=False) if (self.training and self.grad_checkpoint) else blk(x, attn_mask=attn_mask)
        h_spec = self.peak_norm(x)[:, 0, :].view(b, s, self.d_model)
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        fv = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        fm = torch.where(fv, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=fm)
        h_mol = self.fusion_norm(y)[:, 0, :]
        eh = self.elem_trunk(h_mol)
        return {
            "z_spec": F.normalize(self.spec_proj(h_mol.float()), dim=-1),
            "fp_r2_logits": self.fp_r2_head(h_mol),
            "fp_r3_logits": self.fp_r3_head(h_mol),
            "elem_pred": self.elem_head(eh),
            "elem_bin_logits": self.elem_bin_head(eh),
        }

    def encode_molecules(self, mol_feat: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h = blk(h)
        return F.normalize(self.mol_out(h).float(), dim=-1)

    def forward(self, peaks: torch.Tensor, meta: torch.Tensor, adduct_id: torch.Tensor, peak_len: torch.Tensor, spec_valid: torch.Tensor, mol_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)
        out["z_mol"] = self.encode_molecules(mol_feat)
        return out

    def compute_losses(self, out: dict[str, torch.Tensor], fp_r2_bin: torch.Tensor, fp_r3_bin: torch.Tensor, elem_target: torch.Tensor, elem_bin: torch.Tensor, formula_hash: torch.Tensor, hard_margin: float = 0.15) -> dict[str, torch.Tensor]:
        z_spec, z_mol = out["z_spec"].float(), out["z_mol"].float()
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits = (z_spec @ z_mol.t()) * scale
        n = logits.shape[0]
        labels = torch.arange(n, device=logits.device)
        eye = torch.eye(n, dtype=torch.bool, device=logits.device)
        same_f = (formula_hash.unsqueeze(1) == formula_hash.unsqueeze(0)) & (~eye)
        logits_h = logits + same_f.float() * (hard_margin * scale)
        clip_loss = 0.5 * (F.cross_entropy(logits_h, labels) + F.cross_entropy(logits_h.t(), labels))
        r2_l, r2_t = out["fp_r2_logits"].float(), fp_r2_bin.float()
        r2_tan = soft_tanimoto(torch.sigmoid(r2_l), r2_t).mean()
        r2_loss = F.binary_cross_entropy_with_logits(r2_l, r2_t) + (1.0 - r2_tan)
        r3_l, r3_t = out["fp_r3_logits"].float(), fp_r3_bin.float()
        r3_tan = soft_tanimoto(torch.sigmoid(r3_l), r3_t).mean()
        r3_loss = F.binary_cross_entropy_with_logits(r3_l, r3_t) + (1.0 - r3_tan)
        ed = (out["elem_pred"].float() - elem_target.float()).abs()
        el_loss = torch.where(ed < 1.0, 0.5 * ed * ed, ed - 0.5).mean() + 0.5 * F.binary_cross_entropy_with_logits(out["elem_bin_logits"].float(), elem_bin.float())
        return {"total": clip_loss + 1.5 * r2_loss + 1.0 * r3_loss + 0.3 * el_loss, "clip": clip_loss, "r2_tan": r2_tan}


def load_val_split(cache: Path, npz_name: str) -> dict[str, Any]:
    vq = np.load(cache / npz_name, allow_pickle=False)
    nq = int(vq["n_q"])
    wf, wo = vq["win_flat"], vq["win_offsets"]
    return {
        "n_q": nq, "q_mz": vq["q_peaks_mz"].astype(np.float32), "q_it": vq["q_peaks_it_u16"],
        "q_meta": vq["q_meta"].astype(np.float32), "q_add": vq["q_add"].astype(np.int64),
        "q_plen": vq["q_plen"].astype(np.int64), "q_svalid": vq["q_svalid"].astype(bool),
        "q_windows": [wf[wo[i] : wo[i + 1]] for i in range(nq)],
        "q_true_local": vq["q_true_local"].tolist(),
    }


@torch.no_grad()
def encode_candidates_gpu(model: SpecGraphNetV3, c_r2: np.ndarray, c_r3: np.ndarray, c_ap: np.ndarray, c_md: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    cz_l = []
    for st in range(0, len(c_r2), batch_size):
        ed = min(st + batch_size, len(c_r2))
        mf, _, _ = expand_mol_feat_v3_torch(
            torch.from_numpy(c_r2[st:ed]).to(device),
            torch.from_numpy(np.unpackbits(c_r3[st:ed], axis=-1)).to(device),
            torch.from_numpy(np.unpackbits(c_ap[st:ed], axis=-1)).to(device),
            torch.from_numpy(c_md[st:ed]).to(device),
        )
        with torch.autocast("cuda", dtype=torch.float16):
            cz_l.append(model.encode_molecules(mf).cpu().numpy())
    return np.concatenate(cz_l, axis=0)


@torch.no_grad()
def evaluate_split(model: SpecGraphNetV3, val_data: dict[str, Any], cand_z: np.ndarray, device: torch.device, batch_size: int = 128) -> dict[str, float]:
    model.eval()
    nq = val_data["n_q"]
    zs = []
    for st in range(0, nq, batch_size):
        ed = min(st + batch_size, nq)
        tm = torch.from_numpy(val_data["q_mz"][st:ed]).to(device)
        ti = torch.from_numpy(val_data["q_it"][st:ed].astype(np.int32)).to(device)
        tmt = torch.from_numpy(val_data["q_meta"][st:ed]).to(device)
        tad = torch.from_numpy(val_data["q_add"][st:ed]).to(device)
        tpl = torch.from_numpy(val_data["q_plen"][st:ed]).to(device)
        tsv = torch.from_numpy(val_data["q_svalid"][st:ed]).to(device)
        tpk = expand_peaks_v3_torch(tm, ti, tmt, tpl)
        with torch.autocast("cuda", dtype=torch.float16):
            zs.append(model.encode_spectra(tpk, tmt, tad, tpl, tsv)["z_spec"].cpu().numpy())
    z_spec = np.concatenate(zs, axis=0)
    mrr25 = top1 = rec25 = 0.0
    ev = 0
    for qi in range(nq):
        tl, win = val_data["q_true_local"][qi], val_data["q_windows"][qi]
        if tl < 0 or len(win) == 0:
            continue
        ev += 1
        tp = int(np.flatnonzero(win == tl)[0])
        sc = cand_z[win] @ z_spec[qi]
        rank = int(np.sum(sc > sc[tp])) + 1
        if rank == 1:
            top1 += 1.0
        if rank <= 25:
            rec25 += 1.0
            mrr25 += 1.0 / rank
    d = max(1, ev)
    return {"evaluated": ev, "cos_mrr25": round(mrr25 / d, 5), "cos_top1": round(top1 / d, 5), "cos_rec25": round(rec25 / d, 5)}


def sample_epoch_batches_v3(n_mol: int, is_np: np.ndarray, mono_mass: np.ndarray, fhash: np.ndarray, epoch_mols: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    np_idx, non_idx = np.flatnonzero(is_np == 1), np.flatnonzero(is_np == 0)
    n_np = int(epoch_mols * 0.65)
    pool = np.concatenate([rng.choice(np_idx, size=n_np, replace=(len(np_idx) < n_np)), rng.choice(non_idx, size=epoch_mols - n_np, replace=(len(non_idx) < epoch_mols - n_np))])
    rng.shuffle(pool)
    nf, nm = int(len(pool) * 0.40), int(len(pool) * 0.40)
    pf, pm, pr = pool[:nf], pool[nf : nf + nm], pool[nf + nm :]
    pf = pf[np.lexsort((mono_mass[pf] + rng.normal(0.0, 0.01, size=len(pf)), fhash[pf]))]
    pm = pm[np.argsort(mono_mass[pm] + rng.normal(0.0, 0.5, size=len(pm)))]
    batches = [p[b * batch_size : (b + 1) * batch_size] for p in (pf, pm, pr) for b in range(len(p) // batch_size)]
    rng.shuffle(batches)
    return batches


def gather_batch_v3(mids, r2, r3, ap, md, et, eb, fh, ss, sc, pmz, pit, mt, ad, pl, po, rng):
    b = len(mids)
    bmz = np.zeros((b, MAX_SPECTRA, MAX_PEAKS), dtype=np.float32)
    bit = np.zeros((b, MAX_SPECTRA, MAX_PEAKS), dtype=np.int32)
    bmt = np.zeros((b, MAX_SPECTRA, META_DIM), dtype=np.float32)
    bad = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    bpl = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    bsv = np.zeros((b, MAX_SPECTRA), dtype=bool)
    for bi, mid in enumerate(mids):
        st, cnt = int(ss[mid]), int(sc[mid])
        k = int(rng.integers(1, min(MAX_SPECTRA, cnt) + 1))
        if cnt <= MAX_SPECTRA:
            ch = np.arange(st, st + cnt) if k == cnt else rng.choice(np.arange(st, st + cnt), size=k, replace=False)
        else:
            alls, pols = np.arange(st, st + cnt), po[st : st + cnt]
            ps, ns_ = alls[pols > 0], alls[pols < 0]
            if k >= 2 and len(ps) > 0 and len(ns_) > 0:
                chl = [int(rng.choice(ps)), int(rng.choice(ns_))]
                if k > 2:
                    chl.extend(int(x) for x in rng.choice(np.setdiff1d(alls, np.array(chl)), size=k - 2, replace=False))
                ch = np.array(chl, dtype=np.int64)
            else:
                ch = rng.choice(alls, size=k, replace=False)
        ns = len(ch)
        bmz[bi, :ns], bit[bi, :ns], bmt[bi, :ns], bad[bi, :ns], bpl[bi, :ns], bsv[bi, :ns] = pmz[ch], pit[ch].astype(np.int32), mt[ch], ad[ch], pl[ch], True
    return (
        torch.from_numpy(bmz), torch.from_numpy(bit), torch.from_numpy(bmt), torch.from_numpy(bad), torch.from_numpy(bpl), torch.from_numpy(bsv),
        torch.from_numpy(np.array(r2[mids], dtype=np.uint8)), torch.from_numpy(np.unpackbits(r3[mids], axis=-1)),
        torch.from_numpy(np.unpackbits(ap[mids], axis=-1)), torch.from_numpy(np.array(md[mids], dtype=np.float16)),
        torch.from_numpy(np.array(et[mids], dtype=np.float32)), torch.from_numpy(np.array(eb[mids], dtype=np.float32)), torch.from_numpy(fh[mids]),
    )


def update_ema(ema_state: dict[str, torch.Tensor], model: nn.Module, decay: float = 0.9985) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach().float().cpu(), alpha=1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-compile", action="store_true")
    args = ap.parse_args()
    if args.dry_compile:
        print("train_specgraphnet_v3.py syntax OK")
        return

    t0 = time.time()
    torch.manual_seed(20261126)
    hits = sorted(glob.glob("/kaggle/input/**/meta.json", recursive=True), key=len)
    assert hits, "v3 cache meta.json not found under /kaggle/input"
    cache = Path(hits[0]).parent
    out_dir = Path("/kaggle/working")
    n_gpus = torch.cuda.device_count()
    device = torch.device("cuda:0")
    batch_size = 256 if n_gpus >= 2 else 192
    lr = 6e-4
    epochs = 40
    epoch_mols = 220000
    print(f"[v3-kaggle] cache={cache} gpus={n_gpus} B={batch_size} lr={lr}", flush=True)

    n_mol = int(json.loads((cache / "meta.json").read_text())["n_mol"])
    c_r2, c_r3, c_ap, c_md = np.load(cache / "val_cand_r2_u8.npy"), np.load(cache / "val_cand_r3_pack.npy"), np.load(cache / "val_cand_ap_pack.npy"), np.load(cache / "val_cand_md_fp16.npy")
    val_c2, val_c3 = load_val_split(cache, "val_c2_fold0.npz"), load_val_split(cache, "val_c3_strict.npz")

    r2_u8 = np.load(cache / "fp_r2_u8.npy", mmap_mode="r")
    r3_pk = np.load(cache / "fp_r3_pack.npy", mmap_mode="r")
    ap_pk = np.load(cache / "fp_ap_pack.npy", mmap_mode="r")
    md_fp16 = np.load(cache / "maccs_desc_fp16.npy", mmap_mode="r")
    elem_t = np.load(cache / "elem_target.npy", mmap_mode="r")
    elem_b = np.load(cache / "elem_bin.npy", mmap_mode="r")
    fhash = np.load(cache / "formula_hash.npy")
    mono_mass = np.load(cache / "mono_mass.npy")
    is_np = np.load(cache / "is_np.npy")
    ss = np.load(cache / "mol_spec_start.npy")
    sc = np.load(cache / "mol_spec_count.npy")
    pmz = np.load(cache / "peaks_mz_fp32.npy", mmap_mode="r")
    pit = np.load(cache / "peaks_it_u16.npy", mmap_mode="r")
    mt = np.load(cache / "meta_fp32.npy", mmap_mode="r")
    ad = np.load(cache / "adduct_id.npy")
    pl = np.load(cache / "peak_len.npy")
    po = np.load(cache / "polarity.npy")

    base_model = SpecGraphNetV3(grad_checkpoint=True).to(device)
    model: nn.Module = nn.DataParallel(base_model) if n_gpus >= 2 else base_model
    ema_state = {k: v.detach().float().cpu().clone() for k, v in base_model.state_dict().items()}
    ema_model = SpecGraphNetV3(grad_checkpoint=False).to(device)

    steps_est = max(1, epoch_mols // batch_size)
    total_steps = epochs * steps_est
    warmup_steps = min(2 * steps_est, total_steps // 10)
    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / float(warmup_steps) if s < warmup_steps else max(0.03, 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(20261126)
    best_score = -1.0
    history = []

    with ThreadPoolExecutor(max_workers=1) as ex:
        for epoch in range(1, epochs + 1):
            if time.time() - t0 > TIME_BUDGET_S:
                print(f"[v3-kaggle] Time budget reached before epoch {epoch}, stopping cleanly.", flush=True)
                break
            model.train()
            batches = sample_epoch_batches_v3(n_mol, is_np, mono_mass, fhash, epoch_mols, batch_size, rng)
            t_ep = time.time()
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)

            def _fetch(mids):
                return gather_batch_v3(mids, r2_u8, r3_pk, ap_pk, md_fp16, elem_t, elem_b, fhash, ss, sc, pmz, pit, mt, ad, pl, po, rng)

            fut = ex.submit(_fetch, batches[0])
            for si in range(len(batches)):
                ten = fut.result()
                if si + 1 < len(batches):
                    fut = ex.submit(_fetch, batches[si + 1])
                bmz, bit, bmt, bad, bpl, bsv, br2, br3, bap, bmd, bet, beb, bfh = [t.to(device, non_blocking=True) for t in ten]
                bmz, bit, bmt = augment_spectra_v3(bmz, bit, bmt, bpl)
                bpk = expand_peaks_v3_torch(bmz, bit, bmt, bpl)
                bmf, br2b, br3b = expand_mol_feat_v3_torch(br2, br3, bap, bmd)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(bpk, bmt, bad, bpl, bsv, bmf)
                    losses = base_model.compute_losses(out, br2b, br3b, bet, beb, bfh)
                    loss = losses["total"]
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                update_ema(ema_state, base_model, decay=0.9985)
                loss_acc = loss_acc + loss.detach().float()

            torch.cuda.synchronize()
            rec: dict[str, Any] = {"epoch": epoch, "steps": len(batches), "sec": round(time.time() - t_ep, 2), "loss": round(float(loss_acc.cpu().item()) / len(batches), 4)}
            if epoch == 1 or epoch % 4 == 0 or epoch == epochs or (time.time() - t0 > TIME_BUDGET_S):
                cz_raw = encode_candidates_gpu(base_model, c_r2, c_r3, c_ap, c_md, device)
                r_c2, r_c3 = evaluate_split(base_model, val_c2, cz_raw, device), evaluate_split(base_model, val_c3, cz_raw, device)
                ema_model.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
                cz_ema = encode_candidates_gpu(ema_model, c_r2, c_r3, c_ap, c_md, device)
                e_c2, e_c3 = evaluate_split(ema_model, val_c2, cz_ema, device), evaluate_split(ema_model, val_c3, cz_ema, device)
                rec["raw_c2"], rec["raw_c3"] = r_c2, r_c3
                rec["ema_c2"], rec["ema_c3"] = e_c2, e_c3
                r_sc, e_sc = 0.5 * r_c2["cos_mrr25"] + 0.5 * r_c3["cos_mrr25"], 0.5 * e_c2["cos_mrr25"] + 0.5 * e_c3["cos_mrr25"]
                if e_sc > best_score:
                    best_score = e_sc
                    torch.save({"epoch": epoch, "val_c2": e_c2, "val_c3": e_c3, "state_dict": {k: v.half() for k, v in ema_state.items()}}, out_dir / "specgraphnet_v3_fold0.pt")
                if r_sc > best_score:
                    best_score = r_sc
                    torch.save({"epoch": epoch, "val_c2": r_c2, "val_c3": r_c3, "state_dict": {k: v.detach().cpu().half() for k, v in base_model.state_dict().items()}}, out_dir / "specgraphnet_v3_fold0.pt")
            history.append(rec)
            (out_dir / "progress.json").write_text(json.dumps({"epoch": epoch, "best_score": best_score, "last": rec}, indent=2))
            print(f"[v3-kaggle ep {epoch}/{epochs}] {json.dumps(rec)}", flush=True)

    (out_dir / "specgraphnet_v3_eval.json").write_text(json.dumps({"best_score": best_score, "total_sec": round(time.time() - t0, 1), "history": history}, indent=2))
    print(f"[v3-kaggle done] best_score={best_score:.5f}", flush=True)


if __name__ == "__main__":
    main()
