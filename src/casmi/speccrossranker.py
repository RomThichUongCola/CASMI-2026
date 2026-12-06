"""SpecCrossRanker-v1: Hard-Isomer Peak<->Substructure Cross-Attention + MaxSim Reranker.

Combines:
  1. Pretrained SpecGraphNet-v3.5 exact-m/z Fourier Peak + Multi-Spectrum Fusion Transformer
     + Perceiver Fragment-Slot Pooling over unpooled peak tokens -> Q_slots [B, 16, 128] + z_spec [B, 512].
  2. Pretrained SpecMolGNN-v1 2D Molecular Graphormer (atom tokens [B, 63, 384] via exact forward_triu)
     + Perceiver Substructure-Slot Pooling -> 12 graph substructure slots [B, 12, 128].
  3. Pretrained SpecGraphNet-v3.5 multi-scale FP+MACCS+Desc ResMLP -> 4 FP context slots [B, 4, 128] + z_mol_fp [B, 512].
  4. Multi-Head Cross-Attention + Bidirectional ColBERT MaxSim Interaction Head over (Q_slots, C_slots),
     trained with Hard-Isomer Group Listwise Cross-Entropy (16 same-formula/isobaric isomers/group)
     + Global Deduplicated InfoNCE + Auxiliary FP/Element supervision.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from casmi.nvidia_kernels import has_flash_attn, preferred_sdpa_ctx, varlen_cross_attn
from casmi.specgraphnet_v3 import (
    ADDUCT_VOCAB,
    ELEM_BIN_DIM,
    ELEM_DIM,
    FP_R2_DIM,
    META_DIM,
    MOL_FEAT_DIM,
    N_FOURIER,
    PEAK_RAW_DIM,
    FP32LayerNorm,
    PreLNBlock,
    ResMLPBlock,
    soft_tanimoto,
)
from casmi.specmolgnn import (
    MAX_ATOMS,
    MolGraphormerEncoder,
)

N_FRAG_SLOTS = 16
N_GRAPH_SLOTS = 12
N_FP_SLOTS = 4
N_CAND_SLOTS = N_GRAPH_SLOTS + N_FP_SLOTS  # 16
SLOT_DIM = 128
XATTN_HEADS = 4


class SlotCrossPool(nn.Module):
    """Lightweight 1-layer Perceiver cross-attention pooling from token sequence -> M L2-normalized slots."""

    def __init__(self, in_dim: int, n_slots: int, slot_dim: int = SLOT_DIM, nhead: int = 4) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.slot_dim = slot_dim
        self.nhead = nhead
        self.head_dim = slot_dim // nhead
        self.queries = nn.Parameter(torch.randn(1, n_slots, slot_dim) * 0.02)
        self.norm_kv = FP32LayerNorm(in_dim)
        self.k_proj = nn.Linear(in_dim, slot_dim)
        self.v_proj = nn.Linear(in_dim, slot_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(slot_dim, slot_dim),
            FP32LayerNorm(slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
        )

    def forward(self, tokens: torch.Tensor, tok_valid: torch.Tensor) -> torch.Tensor:
        """tokens: [B, L, in_dim], tok_valid: [B, L] bool -> [B, n_slots, slot_dim]."""
        b, l, _ = tokens.shape
        h = self.norm_kv(tokens)
        q = self.queries.expand(b, self.n_slots, self.slot_dim).view(b, self.n_slots, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, l, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, l, self.nhead, self.head_dim).transpose(1, 2)
        # Pure functional safe mask (no in-place slice assignment -> zero XLA graph breaks)
        any_valid = tok_valid.any(dim=1, keepdim=True)
        safe_valid = torch.cat([tok_valid[:, 0:1] | (~any_valid), tok_valid[:, 1:]], dim=1)
        mask = torch.where(safe_valid, 0.0, -1e4).to(dtype=q.dtype).view(b, 1, 1, l)
        if q.device.type in ("tpu", "xla"):
            scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5) + mask
            out = F.softmax(scores, dim=-1) @ v
        else:
            with preferred_sdpa_ctx(q.device):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, self.n_slots, self.slot_dim)
        out = out + self.out_proj(out)
        # Zero out completely empty rows
        out = torch.where(any_valid.unsqueeze(-1), out, torch.zeros_like(out))
        return out

    def forward_varlen(self, tokens_packed: torch.Tensor, cu_seqlens_k: torch.Tensor, max_k: int) -> torch.Tensor:
        """Varlen FlashAttention-2 Perceiver pooling over packed [T_valid, in_dim] tokens -> [B, n_slots, slot_dim]."""
        b = int(cu_seqlens_k.shape[0] - 1)
        dev = tokens_packed.device
        h = self.norm_kv(tokens_packed)
        k = self.k_proj(h).view(-1, self.nhead, self.head_dim)
        v = self.v_proj(h).view(-1, self.nhead, self.head_dim)
        q = self.queries.expand(b, self.n_slots, self.slot_dim).to(dtype=k.dtype).reshape(b * self.n_slots, self.nhead, self.head_dim)
        cu_q = torch.arange(0, (b + 1) * self.n_slots, self.n_slots, device=dev, dtype=torch.int32)
        out = varlen_cross_attn(q, k, v, cu_q, cu_seqlens_k, self.n_slots, max_k, causal=False)
        out = out.reshape(b, self.n_slots, self.slot_dim)
        out = out + self.out_proj(out)
        non_empty = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]) > 0
        return torch.where(non_empty.view(b, 1, 1), out, torch.zeros_like(out))


class PairCrossInteractionHead(nn.Module):
    """Multi-head Fragment<->Substructure Cross-Attention + Bidirectional MaxSim scorer.

    Designed for BOTH:
      - TPU hard-isomer group training: [G, K, 16, 128] x [G, K, 16, 128] -> [G, K, K]
      - Kaggle/val window inference:    [16, 128] x [N_cand, 16, 128] -> [N_cand]
    Exact parity guaranteed by sharing `_score_flat_pairs`.
    """

    def __init__(self, slot_dim: int = SLOT_DIM, nhead: int = XATTN_HEADS) -> None:
        super().__init__()
        self.slot_dim = slot_dim
        self.nhead = nhead
        self.head_dim = slot_dim // nhead
        self.q_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.c_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        # Per-head affinity stats: (row_max_mean, row_lse_mean, col_max_mean, col_lse_mean, mean, std) * nhead
        # Plus bidirectional cross-attended summary vector: [q_att_c, c_att_q, q_att_c * c_att_q, |q_att_c - c_att_q|] -> 4 * slot_dim
        in_mlp = 6 * nhead + 4 * slot_dim + 4
        self.mlp = nn.Sequential(
            nn.Linear(in_mlp, 256),
            FP32LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # Zero-init final MLP layer so Epoch 0 starts cleanly from bi-encoder + MaxSim
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # Learnable fusion weights (in raw logit space; scaled by logit_scale outside)
        self.w_cos = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))
        self.w_q2c = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.w_c2q = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.w_xattn = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def _score_from_preproj(
        self,
        q_slots: torch.Tensor,  # [N, P, D] or broadcastable
        c_slots: torch.Tensor,  # [N, M, D]
        qh: torch.Tensor,       # [N, H, P, Dh]
        ch: torch.Tensor,       # [N, H, M, Dh]
        cos_sim: torch.Tensor,  # [N]
    ) -> torch.Tensor:
        """Exact pairwise interaction score using pre-projected qh/ch and exact mean-weight contraction."""
        sim_raw = torch.bmm(q_slots, c_slots.transpose(1, 2))  # [N, P, M]
        maxsim_q2c = sim_raw.max(dim=-1).values.mean(dim=-1).float()
        maxsim_c2q = sim_raw.max(dim=-2).values.mean(dim=-1).float()
        sim_mean = sim_raw.mean(dim=(-2, -1)).float()
        sim_max = sim_raw.amax(dim=(-2, -1)).float()

        attn_logits = torch.matmul(qh, ch.transpose(-2, -1)) * (self.head_dim**-0.5)  # [N, H, P, M]
        r_max = attn_logits.max(dim=-1).values.mean(dim=-1)
        r_lse = torch.logsumexp(attn_logits, dim=-1).mean(dim=-1)
        c_max = attn_logits.max(dim=-2).values.mean(dim=-1)
        c_lse = torch.logsumexp(attn_logits, dim=-2).mean(dim=-1)
        a_mean = attn_logits.mean(dim=(-2, -1))
        a_std = attn_logits.float().std(dim=(-2, -1), unbiased=False).to(dtype=attn_logits.dtype)

        # Exact algebraic identity: mean_p(softmax(A)_{p,m} @ ch_m) == mean_p(softmax(A)_{p,m}) @ ch_m (16x less mem/FLOPs!)
        w_m = F.softmax(attn_logits, dim=-1).mean(dim=-2)  # [N, H, M]
        c_att = torch.einsum("nhm,nhmd->nhd", w_m, ch).reshape(-1, self.slot_dim)
        w_p = F.softmax(attn_logits.transpose(-2, -1), dim=-1).mean(dim=-2)  # [N, H, P]
        q_att = torch.einsum("nhp,nhpd->nhd", w_p, qh).reshape(-1, self.slot_dim)

        q_vec = q_slots.mean(dim=1)
        c_vec = c_slots.mean(dim=1)
        x_feat = torch.cat(
            [
                r_max, r_lse, c_max, c_lse, a_mean, a_std,
                (q_vec * c_att),
                (c_vec * q_att),
                (q_vec - c_att).abs(),
                (c_vec - q_att).abs(),
                cos_sim.to(dtype=q_slots.dtype).unsqueeze(-1),
                maxsim_q2c.to(dtype=q_slots.dtype).unsqueeze(-1),
                maxsim_c2q.to(dtype=q_slots.dtype).unsqueeze(-1),
                (sim_max - sim_mean).to(dtype=q_slots.dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        xattn_delta = self.mlp(x_feat).squeeze(-1).float()
        return (
            self.w_cos * cos_sim.float()
            + self.w_q2c * maxsim_q2c
            + self.w_c2q * maxsim_c2q
            + self.w_xattn * xattn_delta
        )

    def score_groups(
        self,
        q_slots: torch.Tensor,  # [B, P, D]
        c_slots: torch.Tensor,  # [B, M, D]
        z_spec: torch.Tensor,   # [B, 512]
        z_mol: torch.Tensor,    # [B, 512]
        group_size: int = 16,
    ) -> torch.Tensor:
        """Zero-redundancy TPU-fast group scoring: project q/c ONCE on [B], contract in group dims -> [G, K, K]."""
        b, p, d = q_slots.shape
        m = c_slots.shape[1]
        k = group_size
        g = b // k
        # Project ONCE on B (not G*K*K = 16x redundant!)
        qh_b = self.q_proj(q_slots).view(g, k, p, self.nhead, self.head_dim).permute(0, 1, 3, 2, 4)  # [G, K, H, P, Dh]
        ch_b = self.c_proj(c_slots).view(g, k, m, self.nhead, self.head_dim).permute(0, 1, 3, 2, 4)  # [G, K, H, M, Dh]
        qs = q_slots.view(g, k, p, d)
        cs = c_slots.view(g, k, m, d)
        zs = z_spec.float().view(g, k, -1)
        zm = z_mol.float().view(g, k, -1)
        cos_g = torch.bmm(zs, zm.transpose(1, 2))  # [G, K, K]

        # Dense MXU contractions without expanding [B, P, D] to [G*K*K, P, D]!
        sim_raw = torch.einsum("gkpd,gjmd->gkjpm", qs, cs)  # [G, K, K, P, M]
        maxsim_q2c = sim_raw.max(dim=-1).values.mean(dim=-1).float()  # [G, K, K]
        maxsim_c2q = sim_raw.max(dim=-2).values.mean(dim=-1).float()
        sim_mean = sim_raw.mean(dim=(-2, -1)).float()
        sim_max = sim_raw.amax(dim=(-2, -1)).float()

        attn_logits = torch.einsum("gkhpd,gjhmd->gkjhpm", qh_b, ch_b) * (self.head_dim**-0.5)  # [G, K, K, H, P, M]
        r_max = attn_logits.max(dim=-1).values.mean(dim=-1)  # [G, K, K, H]
        r_lse = torch.logsumexp(attn_logits, dim=-1).mean(dim=-1)
        c_max = attn_logits.max(dim=-2).values.mean(dim=-1)
        c_lse = torch.logsumexp(attn_logits, dim=-2).mean(dim=-1)
        a_mean = attn_logits.mean(dim=(-2, -1))
        a_std = attn_logits.float().std(dim=(-2, -1), unbiased=False).to(dtype=attn_logits.dtype)

        w_m = F.softmax(attn_logits, dim=-1).mean(dim=-2)  # [G, K, K, H, M]
        c_att = torch.einsum("gkjhm,gjhmd->gkjhd", w_m, ch_b).reshape(g, k, k, d)
        w_p = F.softmax(attn_logits.transpose(-2, -1), dim=-1).mean(dim=-2)  # [G, K, K, H, P]
        q_att = torch.einsum("gkjhp,gkhpd->gkjhd", w_p, qh_b).reshape(g, k, k, d)

        q_vec = qs.mean(dim=2).unsqueeze(2).expand(g, k, k, d)
        c_vec = cs.mean(dim=2).unsqueeze(1).expand(g, k, k, d)
        x_feat = torch.cat(
            [
                r_max, r_lse, c_max, c_lse, a_mean, a_std,
                (q_vec * c_att),
                (c_vec * q_att),
                (q_vec - c_att).abs(),
                (c_vec - q_att).abs(),
                cos_g.to(dtype=q_slots.dtype).unsqueeze(-1),
                maxsim_q2c.to(dtype=q_slots.dtype).unsqueeze(-1),
                maxsim_c2q.to(dtype=q_slots.dtype).unsqueeze(-1),
                (sim_max - sim_mean).to(dtype=q_slots.dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        xattn_delta = self.mlp(x_feat).squeeze(-1).float()
        return (
            self.w_cos * cos_g
            + self.w_q2c * maxsim_q2c
            + self.w_c2q * maxsim_c2q
            + self.w_xattn * xattn_delta
        )

    def score_query_candidates(
        self,
        q_slot: torch.Tensor,   # [1, P, D] or [P, D]
        c_slots: torch.Tensor,  # [N_cand, M, D]
        z_spec: torch.Tensor,   # [1, 512] or [512]
        z_mols: torch.Tensor,   # [N_cand, 512]
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        """Score one query against N_cand candidates -> [N_cand] float32."""
        if q_slot.ndim == 2:
            q_slot = q_slot.unsqueeze(0)
        if z_spec.ndim == 1:
            z_spec = z_spec.unsqueeze(0)
        nc = c_slots.shape[0]
        if nc == 0:
            return torch.zeros((0,), dtype=torch.float32, device=c_slots.device)
        cos_all = (z_mols.float() @ z_spec.float().squeeze(0))
        p, m = q_slot.shape[1], c_slots.shape[1]
        qh1 = self.q_proj(q_slot).view(1, p, self.nhead, self.head_dim).transpose(1, 2)  # [1, H, P, Dh]
        out = []
        for st in range(0, nc, chunk_size):
            ed = min(st + chunk_size, nc)
            cur = ed - st
            cs = c_slots[st:ed]
            ch = self.c_proj(cs).view(cur, m, self.nhead, self.head_dim).transpose(1, 2)
            out.append(self._score_from_preproj(q_slot.expand(cur, -1, -1), cs, qh1.expand(cur, -1, -1, -1), ch, cos_all[st:ed]))
        return torch.cat(out, dim=0)


class SpecCrossRankerV1(nn.Module):
    """Hard-Isomer Peak<->Substructure Cross-Attention Reranker."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        peak_layers: int = 6,
        fusion_layers: int = 2,
        mol_hidden: int = 1024,
        mol_blocks: int = 4,
        gnn_dim: int = 384,
        gnn_layers: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # --- Spectrum Encoder (exact SpecGraphNetV3 keys for 100% clean warm-start) ---
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, N_FOURIER)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(PEAK_RAW_DIM + 4 * N_FOURIER, d_model)
        self.meta_proj = nn.Linear(META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = FP32LayerNorm(d_model)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList([PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = FP32LayerNorm(d_model)
        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_r2_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, FP_R2_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(d_model, 256), nn.GELU())
        self.elem_head = nn.Linear(256, ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, ELEM_BIN_DIM)

        # Peak-level + fused fragment slot extractor -> 16 slots [B, 16, 128]
        self.peak_slot_pool = SlotCrossPool(d_model, n_slots=8, slot_dim=SLOT_DIM, nhead=4)
        self.spec_global_slots = nn.Sequential(
            FP32LayerNorm(d_model),
            nn.Linear(d_model, 8 * SLOT_DIM),
        )
        self.spec_pool_gate = nn.Linear(d_model, 1)

        # --- Molecule Stream 1: Pretrained FP+MACCS+Desc ResMLP (exact SpecGraphNetV3 keys) ---
        self.mol_in = nn.Sequential(nn.Linear(MOL_FEAT_DIM, mol_hidden), FP32LayerNorm(mol_hidden), nn.GELU())
        self.mol_blocks = nn.ModuleList([ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)
        self.fp_slot_proj = nn.Sequential(
            FP32LayerNorm(mol_hidden),
            nn.Linear(mol_hidden, N_FP_SLOTS * SLOT_DIM),
        )

        # --- Molecule Stream 2: Pretrained 2D Molecular Graphormer (exact SpecMolGNNV1 keys) ---
        self.mol_encoder = MolGraphormerEncoder(
            d_model=gnn_dim, out_dim=d_model, nhead=nhead, layers=gnn_layers, dropout=dropout
        )
        self.graph_slot_pool = SlotCrossPool(gnn_dim, n_slots=N_GRAPH_SLOTS, slot_dim=SLOT_DIM, nhead=4)

        # Learnable global fusion between FP embedding and 2D Graphormer embedding
        self.mol_fuse_gate = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))

        # --- Pairwise Cross-Attention + MaxSim Reranker Head ---
        self.pair_head = PairCrossInteractionHead(slot_dim=SLOT_DIM, nhead=XATTN_HEADS)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))
        self.group_logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def load_pretrained_backbones(
        self,
        v35_ckpt_path: str | Path,
        gnn_ckpt_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, int]:
        """Warm-start spectrum + FP branches from SpecGraphNet-v3.5 and 2D Graphormer from SpecMolGNN-v1."""
        sd_v35 = torch.load(v35_ckpt_path, map_location=map_location, weights_only=True)["state_dict"]
        sd_gnn = torch.load(gnn_ckpt_path, map_location=map_location, weights_only=True)["state_dict"]
        own = self.state_dict()
        loaded_v35 = 0
        loaded_gnn = 0
        for k, v in sd_v35.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v.float())
                loaded_v35 += 1
        for k, v in sd_gnn.items():
            if k.startswith("mol_encoder.") and k in own and own[k].shape == v.shape:
                own[k].copy_(v.float())
                loaded_gnn += 1
        self.load_state_dict(own, strict=True)
        return {"loaded_v35": loaded_v35, "loaded_gnn": loaded_gnn, "total_keys": len(own)}

    def get_param_groups(
        self,
        backbone_lr: float = 1.5e-4,
        head_lr: float = 6.0e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Differential LR: gentle fine-tuning on pretrained backbones, faster learning on new cross-attention heads."""
        new_prefixes = ("peak_slot_pool.", "spec_global_slots.", "spec_pool_gate.", "fp_slot_proj.", "graph_slot_pool.", "mol_fuse_gate", "pair_head.", "group_logit_scale")
        bb_decay, bb_no, hd_decay, hd_no = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_new = name.startswith(new_prefixes)
            no_wd = (p.ndim < 2) or ("norm" in name) or ("bias" in name) or ("logit_scale" in name) or ("emb" in name)
            if is_new:
                (hd_no if no_wd else hd_decay).append(p)
            else:
                (bb_no if no_wd else bb_decay).append(p)
        return [
            {"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": bb_no, "lr": backbone_lr, "weight_decay": 0.0},
            {"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay},
            {"params": hd_no, "lr": head_lr, "weight_decay": 0.0},
        ]

    def _encode_peaks(self, peaks: torch.Tensor) -> torch.Tensor:
        ang_mz = peaks[..., 0:1] * self.fourier_freqs
        ang_nl = peaks[..., 3:4] * self.fourier_freqs
        feat = torch.cat([peaks, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1)
        return self.peak_in(feat)

    def _encode_peak_bucket(
        self,
        peaks_flat: torch.Tensor,
        meta_flat: torch.Tensor,
        adduct_flat: torch.Tensor,
        peak_len_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, p, _ = peaks_flat.shape
        peak_emb = self._encode_peaks(peaks_flat)
        cls_tok = (
            self.cls_spec.expand(m, 1, self.d_model)
            + self.meta_proj(meta_flat).unsqueeze(1)
            + self.adduct_emb(adduct_flat).unsqueeze(1)
        )
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks_flat.device).unsqueeze(0)
        peak_valid = pos < peak_len_flat.unsqueeze(1)
        if self.training:
            peak_valid = peak_valid & ((torch.rand_like(peak_valid.float()) > 0.10) | (pos < 3))
        tok_valid = torch.cat([torch.ones((m, 1), dtype=torch.bool, device=peaks_flat.device), peak_valid], dim=1)
        if has_flash_attn(x.device) and torch.is_autocast_enabled():
            # Unpad [CLS + valid peaks] once -> true zero-pad FlashAttention-2 across peak_blocks & peak_slot_pool!
            lens_tok = tok_valid.sum(dim=1, dtype=torch.int32)
            max_tok = int(lens_tok.max().item())
            cu_tok = F.pad(torch.cumsum(lens_tok, dim=0, dtype=torch.int32), (1, 0), value=0)
            x_packed = x[tok_valid]
            for blk in self.peak_blocks:
                x_packed = blk.forward_varlen(x_packed, cu_tok, max_tok)
            x_norm_p = self.peak_norm(x_packed)
            cls_idx = cu_tok[:-1].long()
            h_spec = x_norm_p[cls_idx]
            # Extract non-CLS peak tokens cleanly using shifted mask on packed sequence
            is_peak_in_packed = torch.ones(x_norm_p.shape[0], dtype=torch.bool, device=x.device)
            is_peak_in_packed[cls_idx] = False
            lens_pk = torch.clamp(lens_tok - 1, min=0)
            max_pk = max(1, max_tok - 1)
            cu_pk = F.pad(torch.cumsum(lens_pk, dim=0, dtype=torch.int32), (1, 0), value=0)
            p_slots = self.peak_slot_pool.forward_varlen(x_norm_p[is_peak_in_packed], cu_pk, max_pk)
            return h_spec, p_slots

        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(m, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        x_norm = self.peak_norm(x)
        h_spec = x_norm[:, 0, :]
        # Perceiver fragment slots pooled directly from unpooled exact-m/z peak tokens!
        p_slots = self.peak_slot_pool(x_norm[:, 1:, :], peak_valid)  # [M, 8, 128]
        return h_spec, p_slots

    def _fuse_and_head(
        self,
        h_spec: torch.Tensor,    # [B, S, 512]
        p_slots: torch.Tensor,   # [B, S, 8, 128]
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, s, _ = h_spec.shape
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=h_spec.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        y_norm = self.fusion_norm(y)
        h_mol = y_norm[:, 0, :]
        h_spec_ctx = y_norm[:, 1:, :]  # [B, S, 512]

        # Attention-weighted pooling of peak fragment slots across valid spectra of the molecule
        gate_logits = self.spec_pool_gate(h_spec_ctx).squeeze(-1)  # [B, S]
        sv_b = spec_valid.bool()
        any_sv = sv_b.any(dim=1, keepdim=True)
        safe_sv = torch.cat([sv_b[:, 0:1] | (~any_sv), sv_b[:, 1:]], dim=1)
        gate_logits = torch.where(safe_sv, gate_logits, torch.full_like(gate_logits, -1e4))
        gate_w = F.softmax(gate_logits.float(), dim=-1).to(dtype=p_slots.dtype)  # [B, S]
        peak_slots_mol = torch.einsum("bs,bskd->bkd", gate_w, p_slots)  # [B, 8, 128]
        global_slots_mol = self.spec_global_slots(h_mol).view(b, 8, SLOT_DIM)  # [B, 8, 128]
        q_slots = F.normalize(torch.cat([peak_slots_mol, global_slots_mol], dim=1).float(), dim=-1).to(dtype=h_mol.dtype)

        eh = self.elem_trunk(h_mol)
        return {
            "h_mol": h_mol,
            "z_spec": F.normalize(self.spec_proj(h_mol.float()), dim=-1),
            "q_slots": q_slots,
            "fp_r2_logits": self.fp_r2_head(h_mol),
            "elem_pred": self.elem_head(eh),
            "elem_bin_logits": self.elem_bin_head(eh),
        }

    def encode_spectra(
        self,
        peaks: torch.Tensor,
        meta: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_len: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, s, p, _ = peaks.shape
        h_flat, ps_flat = self._encode_peak_bucket(
            peaks.view(b * s, p, PEAK_RAW_DIM),
            meta.view(b * s, META_DIM),
            adduct_id.view(b * s),
            peak_len.view(b * s),
        )
        return self._fuse_and_head(
            h_flat.view(b, s, self.d_model),
            ps_flat.view(b, s, 8, SLOT_DIM),
            spec_valid,
        )

    def encode_spectra_bucketed(
        self,
        buckets: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...],
        slot_idx: torch.Tensor,
        spec_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_list, ps_list = [], []
        for pk, mt, ad, pl in buckets:
            hi, psi = self._encode_peak_bucket(pk, mt, ad, pl)
            h_list.append(hi)
            ps_list.append(psi)
        h_list.append(torch.zeros((1, self.d_model), dtype=h_list[0].dtype, device=h_list[0].device))
        ps_list.append(torch.zeros((1, 8, SLOT_DIM), dtype=ps_list[0].dtype, device=ps_list[0].device))
        h_pad = torch.cat(h_list, dim=0)
        ps_pad = torch.cat(ps_list, dim=0)
        return self._fuse_and_head(h_pad[slot_idx], ps_pad[slot_idx], spec_valid)

    def _graph_forward_tokens(
        self,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        pair_triu_u8: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact forward_triu returning (z_gnn [B, 512], atom_tokens [B, 63, 384], atom_valid [B, 63])."""
        me = self.mol_encoder
        b = atom_feat.shape[0]
        h_atoms = me.atom_in(atom_feat)
        x = torch.cat([me.cls_tok.expand(b, 1, me.d_model), h_atoms], dim=1)

        w80 = (me.spd_emb.weight[me.spd_lut80] + me.bond_emb.weight[me.bond_lut80]).to(dtype=x.dtype)
        if x.device.type in ("tpu", "xla"):
            p_oh = (pair_triu_u8.to(torch.int32).clamp(0, 79).unsqueeze(-1) == me.c80).to(dtype=x.dtype)
            p_bias_triu = p_oh @ w80
        else:
            p_bias_triu = F.embedding(pair_triu_u8.to(torch.long).clamp(0, 79), w80)
        p_bias_pad = torch.cat([p_bias_triu, w80[0:1].unsqueeze(0).expand(b, 1, me.nhead)], dim=1)
        pair_bias = p_bias_pad[:, me.pair_lut].permute(0, 3, 1, 2)
        attn_bias = F.pad(pair_bias, (1, 0, 1, 0), value=0.0)
        attn_bias = torch.where(me.cls_mask, me.cls_bias.to(dtype=x.dtype), attn_bias)

        atom_valid = me.pos63 < n_atoms.to(torch.int32).unsqueeze(1)
        tok_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), atom_valid], dim=1)
        key_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(b, 1, 1, MAX_ATOMS + 1)
        attn_bias = attn_bias + key_mask

        for blk in me.blocks:
            x = blk(x, attn_bias)
        x_norm = me.norm(x)
        z_gnn = F.normalize(me.mol_out(x_norm[:, 0, :]).float(), dim=-1)
        return z_gnn, x_norm[:, 1:, :], atom_valid

    def encode_molecules(
        self,
        mol_feat: torch.Tensor,
        atom_feat: torch.Tensor,
        n_atoms: torch.Tensor,
        pair_triu_u8: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode candidate molecules into fused global z_mol [B, 512] + 16 substructure slots [B, 16, 128]."""
        h_fp = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h_fp = blk(h_fp)
        z_fp = F.normalize(self.mol_out(h_fp).float(), dim=-1)
        fp_slots = self.fp_slot_proj(h_fp).view(h_fp.shape[0], N_FP_SLOTS, SLOT_DIM)

        z_gnn, atom_tokens, atom_valid = self._graph_forward_tokens(atom_feat, n_atoms, pair_triu_u8)
        g_slots = self.graph_slot_pool(atom_tokens, atom_valid)  # [B, 12, 128]

        alpha_g = torch.sigmoid(self.mol_fuse_gate).clamp(0.05, 0.95)
        z_mol = F.normalize((1.0 - alpha_g) * z_fp + alpha_g * z_gnn, dim=-1)
        c_slots = F.normalize(torch.cat([g_slots, fp_slots], dim=1).float(), dim=-1).to(dtype=atom_tokens.dtype)
        return {"z_mol": z_mol, "z_fp": z_fp, "z_gnn": z_gnn, "c_slots": c_slots}

    def compute_losses(
        self,
        spec_out: dict[str, torch.Tensor],
        mol_out: dict[str, torch.Tensor],
        mol_ids: torch.Tensor,
        fp_r2_bin: torch.Tensor,
        elem_target: torch.Tensor,
        elem_bin: torch.Tensor,
        group_size: int = 16,
        w_group: float = 1.5,
        w_global: float = 0.5,
        w_r2: float = 0.4,
        w_elem: float = 0.1,
    ) -> dict[str, torch.Tensor]:
        z_spec = spec_out["z_spec"].float()
        z_mol = mol_out["z_mol"].float()
        q_slots = spec_out["q_slots"]
        c_slots = mol_out["c_slots"]
        b = z_spec.shape[0]
        dev = z_spec.device

        # 1. Hard-Isomer Group Cross-Attention Listwise Loss (16 same-formula/isobaric isomers/group!)
        g = b // group_size
        group_scores = self.pair_head.score_groups(q_slots, c_slots, z_spec, z_mol, group_size=group_size)  # [G, K, K]
        g_scale = torch.clamp(self.group_logit_scale, min=0.0, max=math.log(50.0)).exp()
        g_logits = group_scores * g_scale
        # Mask any accidental duplicate mol_ids within the same group (off-diagonal only!)
        mids_g = mol_ids.view(g, group_size)
        eye_k = torch.eye(group_size, dtype=torch.bool, device=dev).unsqueeze(0)
        dup_g = (mids_g.unsqueeze(2) == mids_g.unsqueeze(1)) & (~eye_k)
        g_logits_q = torch.where(dup_g, torch.full_like(g_logits, -1e4), g_logits)
        g_logits_c = torch.where(dup_g, torch.full_like(g_logits, -1e4), g_logits).transpose(1, 2)
        g_labels = torch.arange(group_size, device=dev).unsqueeze(0).expand(g, group_size).reshape(-1)
        group_loss = 0.5 * (
            F.cross_entropy(g_logits_q.reshape(-1, group_size), g_labels)
            + F.cross_entropy(g_logits_c.reshape(-1, group_size), g_labels)
        )
        # Hard-isomer group accuracy metric (MRR proxy on exact-mass/formula isomers!)
        with torch.no_grad():
            g_top1 = (g_logits_q.argmax(dim=-1) == torch.arange(group_size, device=dev).unsqueeze(0)).float().mean()

        # 2. Global Deduplicated In-Batch InfoNCE (keeps global embedding space calibrated)
        scale = torch.clamp(self.logit_scale, min=-0.5, max=math.log(50.0)).exp()
        logits_all = (z_spec @ z_mol.t()) * scale
        eye_b = torch.eye(b, dtype=torch.bool, device=dev)
        dup_b = (mol_ids.unsqueeze(1) == mol_ids.unsqueeze(0)) & (~eye_b)
        logits_q = torch.where(dup_b, torch.full_like(logits_all, -1e4), logits_all)
        logits_c = torch.where(dup_b, torch.full_like(logits_all, -1e4), logits_all).t()
        labels_b = torch.arange(b, device=dev)
        global_loss = 0.5 * (F.cross_entropy(logits_q, labels_b) + F.cross_entropy(logits_c, labels_b))

        # 3. Auxiliary FP & Element losses (regularize spectrum encoder during fine-tuning)
        r2_logits, r2_tgt = spec_out["fp_r2_logits"].float(), fp_r2_bin.float()
        r2_tan = soft_tanimoto(torch.sigmoid(r2_logits), r2_tgt).mean()
        r2_loss = F.binary_cross_entropy_with_logits(r2_logits, r2_tgt) + (1.0 - r2_tan)

        elem_diff = (spec_out["elem_pred"].float() - elem_target.float()).abs()
        smooth_l1 = torch.where(elem_diff < 1.0, 0.5 * elem_diff * elem_diff, elem_diff - 0.5).mean()
        elem_loss = smooth_l1 + 0.5 * F.binary_cross_entropy_with_logits(
            spec_out["elem_bin_logits"].float(), elem_bin.float()
        )

        total = w_group * group_loss + w_global * global_loss + w_r2 * r2_loss + w_elem * elem_loss
        return {
            "total": total,
            "group": group_loss,
            "global": global_loss,
            "g_top1": g_top1,
            "r2_tan": r2_tan,
        }
