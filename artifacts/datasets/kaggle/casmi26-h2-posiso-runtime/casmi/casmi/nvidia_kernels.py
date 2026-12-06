"""NVIDIA Ampere/Ada (sm_80+) Kernel Utilities & timsTOF Domain Augmentation.

Provides clean runtime dispatch for:
  - FlashAttention-2 unpadded varlen self-attention (`flash_attn_varlen_qkvpacked_func`)
  - FlashAttention-2 unpadded varlen cross-attention (`flash_attn_varlen_func`)
  - PyTorch CUDA SDPA backend pinning (`FLASH_ATTENTION` / `CUDNN_ATTENTION` / `EFFICIENT_ATTENTION`)
  - Optional PyTorch `flex_attention` detection for 2D biased attention (e.g. Graphormer)
  - Symmetric `timsTOF` noise & fragmentation augmentation for Orbitrap/QTOF Natural Product spectra

All helpers fall back gracefully on CPU, pre-Ampere GPUs (T4/P100 Kaggle inference), or TPU.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_varlen_qkvpacked_func

    _HAS_FLASH_ATTN = True
except Exception:
    flash_attn_varlen_func = None  # type: ignore[assignment]
    flash_attn_varlen_qkvpacked_func = None  # type: ignore[assignment]
    _HAS_FLASH_ATTN = False

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    _HAS_SDPA_CTX = True
except Exception:
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]
    _HAS_SDPA_CTX = False

try:
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention_fn

    _HAS_FLEX_ATTN = True
except Exception:
    _flex_attention_fn = None  # type: ignore[assignment]
    _HAS_FLEX_ATTN = False


# Ranked peak-power NVIDIA BF16 Tensor Core peak TFLOP/s reference (for honest MFU logging)
_GPU_BF16_PEAK_TFLOPS = (
    ("h100", 989.0),
    ("a100", 312.0),
    ("4090", 330.0),
    ("l40", 362.0),
    ("4080s", 208.0),
    ("4080 super", 208.0),
    ("4080", 195.0),
    ("4070 ti super", 176.0),
    ("4070s", 142.0),
    ("3090", 142.0),
    ("3080 ti", 136.0),
    ("3080", 119.0),
    ("l4", 121.0),
    ("3060", 51.0),
    ("t4", 65.0),  # FP16 peak on Turing
)

NON_DIMER_ADDUCT_PRIORITY = {
    "[M+H]+": 0,
    "[M-H]-": 0,
    "[M+CH2O2-H]-": 1,
    "[M+NH4]+": 1,
    "[M+Na]+": 2,
    "[M-H2O+H]+": 2,
    "[M+Cl]-": 3,
    "[M+K]+": 3,
}


def adduct_priority(adduct: str) -> int:
    """Rank monomer physiological adducts (0..3) strictly ahead of dimers like [2M+Na]+ (9)."""
    return NON_DIMER_ADDUCT_PRIORITY.get(str(adduct).strip(), 9 if "2M" in str(adduct) else 5)


def has_flash_attn(device: torch.device | None = None) -> bool:
    if not _HAS_FLASH_ATTN or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    major, _ = torch.cuda.get_device_capability(idx)
    return major >= 8


def detect_nvidia_caps(device: torch.device | None = None) -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {
            "cuda": False, "name": "cpu", "sm": (0, 0), "vram_gb": 0.0,
            "bf16": False, "flash_attn_2": False, "flex_attention": False,
            "peak_tflops": 1.0, "rec_gen_batch": 64, "rec_rank_batch": 64,
        }
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    name = props.name
    lname = name.lower()
    vram_gb = float(props.total_memory) / (1024.0 ** 3)
    sm = (int(props.major), int(props.minor))
    bf16 = sm[0] >= 8
    peak = 100.0
    for key, val in _GPU_BF16_PEAK_TFLOPS:
        if key in lname:
            peak = val
            break
    # Leave generous headroom for optimizer + EMA + compiled graphs + activations
    rec_gen_batch = 512 if vram_gb >= 20.0 else (256 if vram_gb >= 10.5 else 128)
    rec_rank_batch = 256 if vram_gb >= 20.0 else (128 if vram_gb >= 10.5 else 64)
    return {
        "cuda": True,
        "name": name,
        "sm": sm,
        "vram_gb": round(vram_gb, 2),
        "bf16": bf16,
        "flash_attn_2": has_flash_attn(torch.device("cuda", idx)),
        "flex_attention": bool(_HAS_FLEX_ATTN and sm[0] >= 8),
        "peak_tflops": peak,
        "rec_gen_batch": rec_gen_batch,
        "rec_rank_batch": rec_rank_batch,
    }


def preferred_sdpa_ctx(device: torch.device, allow_math_fallback: bool = True):
    """Pin safe fast NVIDIA SDPA kernels (FlashAttention-2 / Efficient) on CUDA.

    Note: CUDNN_ATTENTION is intentionally omitted because PyTorch 2.5.0+cu124 cuDNN SDPA
    backward with broadcast 4D additive attn_mask can emit NaN gradients on Ada/Ampere.
    """
    if device.type != "cuda" or not _HAS_SDPA_CTX:
        return nullcontext()
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    if allow_math_fallback:
        backends.append(SDPBackend.MATH)
    return sdpa_kernel(backends)


def make_cu_seqlens(lengths: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Build int32 cumulative sequence lengths [B+1] starting at 0 + python int max_len."""
    l_i32 = lengths.to(torch.int32)
    cu = F.pad(torch.cumsum(l_i32, dim=0, dtype=torch.int32), (1, 0), value=0)
    return cu, int(l_i32.max().item())


def varlen_qkvpacked_self_attn(
    qkv_packed: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    causal: bool = False,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """qkv_packed: [T, 3, H, Dh] in fp16/bf16 -> [T, H, Dh]."""
    assert flash_attn_varlen_qkvpacked_func is not None
    return flash_attn_varlen_qkvpacked_func(
        qkv_packed,
        cu_seqlens,
        max_seqlen,
        dropout_p=dropout_p,
        causal=causal,
    )


def varlen_cross_attn(
    q_packed: torch.Tensor,
    k_packed: torch.Tensor,
    v_packed: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    causal: bool = False,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Packed cross-attention: q [Tq, H, Dh], k/v [Tk, H, Dh] -> [Tq, H, Dh]."""
    assert flash_attn_varlen_func is not None
    dt = torch.bfloat16 if k_packed.dtype == torch.bfloat16 else torch.float16
    return flash_attn_varlen_func(
        q_packed.to(dtype=dt),
        k_packed.to(dtype=dt),
        v_packed.to(dtype=dt),
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=dropout_p,
        causal=causal,
    )


def augment_peaks_timstof_np(
    p_mz: torch.Tensor,
    p_it: torch.Tensor,
    p_mt: torch.Tensor,
    p_pl: torch.Tensor,
    is_clean_non_e180: torch.Tensor | None = None,
    noise_prob: float = 0.50,
    max_noise_peaks: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric timsTOF domain augmentation for MS2 encoders.

    - Applies m/z ±12 ppm jitter + intensity scaling (0.65x..1.45x) + 20% CE metadata dropout.
    - For clean Orbitrap/QTOF/GNPS/MassBank spectra (where median peaks ~10-40 vs timsTOF ~140),
      appends realistic low-intensity timsTOF background grass peaks (0.05%..1.2% of base peak)
      into free trailing peak slots, closing the Orbitrap -> timsTOF instrument gap!
    """
    dev = p_mz.device
    b_mz = p_mz * (1.0 + (torch.rand_like(p_mz) * 2.0 - 1.0) * 1.2e-5)
    it_scale = torch.empty_like(p_mz).uniform_(0.65, 1.45)
    b_it = torch.clamp(p_it.float() * it_scale, 0.0, 65535.0)
    b_pl = p_pl.clone()

    # Drop CE 20% of the time (remember GNPS & some test scans vary CE reporting)
    if p_mt.ndim == 3:
        ce_drop = (torch.rand((p_mt.shape[0], p_mt.shape[1]), device=dev) < 0.20) & (p_mt[..., 3] > 0.5)
    else:
        ce_drop = (torch.rand((p_mt.shape[0],), device=dev) < 0.20) & (p_mt[..., 3] > 0.5)
    zero = torch.zeros_like(p_mt[..., 2])
    c2 = torch.where(ce_drop, zero, p_mt[..., 2])
    c3 = torch.where(ce_drop, zero, p_mt[..., 3])
    b_mt = torch.cat([p_mt[..., :2], c2.unsqueeze(-1), c3.unsqueeze(-1), p_mt[..., 4:]], dim=-1)

    # Low-intensity timsTOF background peak injection into unused slots
    if noise_prob > 0.0 and max_noise_peaks > 0:
        l_max = b_mz.shape[-1]
        pos = torch.arange(l_max, device=dev).view(*([1] * p_pl.ndim), l_max)
        # p_mt[..., 0] holds precursor_mz / 1000.0; clamp safely to [80, 1100] Da
        prec_da = (b_mt[..., 0:1] * 1000.0).clamp(min=80.0, max=1100.0)
        apply_mask = torch.rand(p_pl.shape, device=dev) < noise_prob
        if is_clean_non_e180 is not None:
            apply_mask = apply_mask | is_clean_non_e180.bool().view(p_pl.shape[0], *([1] * (p_pl.ndim - 1)))
        # Never inject noise peaks into empty/padding spectrum slots (p_pl == 0)
        apply_mask = apply_mask & (b_pl > 0)
        add_n = torch.where(
            apply_mask,
            torch.randint(4, max_noise_peaks + 1, p_pl.shape, device=dev, dtype=p_pl.dtype),
            torch.zeros_like(p_pl),
        )
        new_pl = torch.clamp(b_pl + add_n, max=l_max)
        is_noise_slot = (pos >= b_pl.unsqueeze(-1)) & (pos < new_pl.unsqueeze(-1))
        if is_noise_slot.any():
            rand_mz = 50.0 + torch.rand_like(b_mz) * (prec_da - 50.0)
            # Low intensity: 0.05%..1.2% of base peak -> u16 33..786 (matches timsTOF noise)
            rand_it = torch.empty_like(b_it).uniform_(33.0, 786.0)
            b_mz = torch.where(is_noise_slot, rand_mz, b_mz)
            b_it = torch.where(is_noise_slot, rand_it, b_it)
            b_pl = new_pl

    return b_mz, b_it, b_mt, b_pl
