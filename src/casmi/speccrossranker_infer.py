"""Compact, self-contained SpecCrossRanker-v1 inference module for Kaggle Stage 4."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import sgn_v3_infer as _s3
import specmolgnn_infer as _sg

N_FRAG_SLOTS = 16
N_GRAPH_SLOTS = 12
N_FP_SLOTS = 4
N_CAND_SLOTS = 16
SLOT_DIM = 128
XATTN_HEADS = 4


class SlotCrossPool(nn.Module):
    def __init__(self, in_dim, n_slots, slot_dim=SLOT_DIM, nhead=4):
        super().__init__()
        self.n_slots, self.slot_dim, self.nhead, self.head_dim = n_slots, slot_dim, nhead, slot_dim // nhead
        self.queries = nn.Parameter(torch.randn(1, n_slots, slot_dim) * 0.02)
        self.norm_kv = nn.LayerNorm(in_dim)
        self.k_proj = nn.Linear(in_dim, slot_dim)
        self.v_proj = nn.Linear(in_dim, slot_dim)
        self.out_proj = nn.Sequential(nn.Linear(slot_dim, slot_dim), nn.LayerNorm(slot_dim), nn.GELU(), nn.Linear(slot_dim, slot_dim))

    def forward(self, tokens, tok_valid):
        b, l, _ = tokens.shape
        h = self.norm_kv(tokens)
        q = self.queries.expand(b, self.n_slots, self.slot_dim).view(b, self.n_slots, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, l, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, l, self.nhead, self.head_dim).transpose(1, 2)
        any_valid = tok_valid.any(dim=1, keepdim=True)
        safe_valid = torch.cat([tok_valid[:, 0:1] | (~any_valid), tok_valid[:, 1:]], dim=1)
        mask = torch.where(safe_valid, 0.0, -1e4).to(dtype=q.dtype).view(b, 1, 1, l)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, self.n_slots, self.slot_dim)
        out = out + self.out_proj(out)
        return torch.where(any_valid.unsqueeze(-1), out, torch.zeros_like(out))


class PairCrossInteractionHead(nn.Module):
    def __init__(self, slot_dim=SLOT_DIM, nhead=XATTN_HEADS):
        super().__init__()
        self.slot_dim, self.nhead, self.head_dim = slot_dim, nhead, slot_dim // nhead
        self.q_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.c_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        in_mlp = 6 * nhead + 4 * slot_dim + 4
        self.mlp = nn.Sequential(nn.Linear(in_mlp, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        self.w_cos = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))
        self.w_q2c = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.w_c2q = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.w_xattn = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def _score_from_preproj(self, q_slots, c_slots, qh, ch, cos_sim):
        sim_raw = torch.bmm(q_slots, c_slots.transpose(1, 2))
        maxsim_q2c = sim_raw.max(dim=-1).values.mean(dim=-1).float()
        maxsim_c2q = sim_raw.max(dim=-2).values.mean(dim=-1).float()
        sim_mean = sim_raw.mean(dim=(-2, -1)).float()
        sim_max = sim_raw.amax(dim=(-2, -1)).float()

        attn_logits = torch.matmul(qh, ch.transpose(-2, -1)) * (self.head_dim**-0.5)
        r_max = attn_logits.max(dim=-1).values.mean(dim=-1)
        r_lse = torch.logsumexp(attn_logits, dim=-1).mean(dim=-1)
        c_max = attn_logits.max(dim=-2).values.mean(dim=-1)
        c_lse = torch.logsumexp(attn_logits, dim=-2).mean(dim=-1)
        a_mean = attn_logits.mean(dim=(-2, -1))
        a_std = attn_logits.float().std(dim=(-2, -1), unbiased=False).to(dtype=attn_logits.dtype)

        w_m = F.softmax(attn_logits, dim=-1).mean(dim=-2)
        c_att = torch.einsum("nhm,nhmd->nhd", w_m, ch).reshape(-1, self.slot_dim)
        w_p = F.softmax(attn_logits.transpose(-2, -1), dim=-1).mean(dim=-2)
        q_att = torch.einsum("nhp,nhpd->nhd", w_p, qh).reshape(-1, self.slot_dim)

        q_vec, c_vec = q_slots.mean(dim=1), c_slots.mean(dim=1)
        x_feat = torch.cat([
            r_max, r_lse, c_max, c_lse, a_mean, a_std,
            q_vec * c_att, c_vec * q_att, (q_vec - c_att).abs(), (c_vec - q_att).abs(),
            cos_sim.to(dtype=q_slots.dtype).unsqueeze(-1), maxsim_q2c.to(dtype=q_slots.dtype).unsqueeze(-1),
            maxsim_c2q.to(dtype=q_slots.dtype).unsqueeze(-1), (sim_max - sim_mean).to(dtype=q_slots.dtype).unsqueeze(-1),
        ], dim=-1)
        xattn_delta = self.mlp(x_feat).squeeze(-1).float()
        return self.w_cos * cos_sim.float() + self.w_q2c * maxsim_q2c + self.w_c2q * maxsim_c2q + self.w_xattn * xattn_delta

    def score_query_candidates(self, q_slot, c_slots, z_spec, z_mols, chunk_size=1024):
        if q_slot.ndim == 2: q_slot = q_slot.unsqueeze(0)
        if z_spec.ndim == 1: z_spec = z_spec.unsqueeze(0)
        nc = c_slots.shape[0]
        if nc == 0:
            return torch.zeros((0,), dtype=torch.float32, device=c_slots.device)
        cos_all = z_mols.float() @ z_spec.float().squeeze(0)
        p, m = q_slot.shape[1], c_slots.shape[1]
        qh1 = self.q_proj(q_slot).view(1, p, self.nhead, self.head_dim).transpose(1, 2)
        out = []
        for st in range(0, nc, chunk_size):
            ed = min(st + chunk_size, nc)
            cur = ed - st
            cs = c_slots[st:ed]
            ch = self.c_proj(cs).view(cur, m, self.nhead, self.head_dim).transpose(1, 2)
            out.append(self._score_from_preproj(q_slot.expand(cur, -1, -1), cs, qh1.expand(cur, -1, -1, -1), ch, cos_all[st:ed]))
        return torch.cat(out, dim=0)


class SpecCrossRankerV1(nn.Module):
    def __init__(self, d_model=512, nhead=8, peak_layers=6, fusion_layers=2, mol_hidden=1024, mol_blocks=4, gnn_dim=384, gnn_layers=6, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("fourier_freqs", (2.0 ** torch.linspace(-2.0, 13.0, _s3.N_FOURIER)) * math.pi, persistent=True)
        self.peak_in = nn.Linear(_s3.PEAK_RAW_DIM + 4 * _s3.N_FOURIER, d_model)
        self.meta_proj = nn.Linear(_s3.META_DIM, d_model)
        self.adduct_emb = nn.Embedding(len(_s3.ADDUCT_VOCAB), d_model)
        self.cls_spec = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.peak_blocks = nn.ModuleList([_s3.PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(peak_layers)])
        self.peak_norm = nn.LayerNorm(d_model)
        self.cls_mol = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_blocks = nn.ModuleList([_s3.PreLNBlock(d_model, nhead, d_model * 4, dropout=dropout) for _ in range(fusion_layers)])
        self.fusion_norm = nn.LayerNorm(d_model)
        self.spec_proj = nn.Linear(d_model, d_model)
        self.fp_r2_head = nn.Sequential(nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, _s3.FP_R2_DIM))
        self.elem_trunk = nn.Sequential(nn.Linear(d_model, 256), nn.GELU())
        self.elem_head = nn.Linear(256, _s3.ELEM_DIM)
        self.elem_bin_head = nn.Linear(256, _s3.ELEM_BIN_DIM)
        self.peak_slot_pool = SlotCrossPool(d_model, n_slots=8, slot_dim=SLOT_DIM, nhead=4)
        self.spec_global_slots = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 8 * SLOT_DIM))
        self.spec_pool_gate = nn.Linear(d_model, 1)
        self.mol_in = nn.Sequential(nn.Linear(_s3.MOL_FEAT_DIM, mol_hidden), nn.LayerNorm(mol_hidden), nn.GELU())
        self.mol_blocks = nn.ModuleList([_s3.ResMLPBlock(mol_hidden, dropout=dropout) for _ in range(mol_blocks)])
        self.mol_out = nn.Linear(mol_hidden, d_model)
        self.fp_slot_proj = nn.Sequential(nn.LayerNorm(mol_hidden), nn.Linear(mol_hidden, N_FP_SLOTS * SLOT_DIM))
        self.mol_encoder = _sg.MolGraphormerEncoder(d_model=gnn_dim, out_dim=d_model, nhead=nhead, layers=gnn_layers, dropout=dropout)
        self.graph_slot_pool = SlotCrossPool(gnn_dim, n_slots=N_GRAPH_SLOTS, slot_dim=SLOT_DIM, nhead=4)
        self.mol_fuse_gate = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))
        self.pair_head = PairCrossInteractionHead(slot_dim=SLOT_DIM, nhead=XATTN_HEADS)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))
        self.group_logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectra(self, peaks, meta, adduct_id, peak_len, spec_valid):
        b, s, p, _ = peaks.shape
        bs = b * s
        pk = peaks.view(bs, p, _s3.PEAK_RAW_DIM)
        ang_mz, ang_nl = pk[..., 0:1] * self.fourier_freqs, pk[..., 3:4] * self.fourier_freqs
        peak_emb = self.peak_in(torch.cat([pk, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, _s3.META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        peak_valid = pos < peak_len.view(bs).unsqueeze(1)
        tok_valid = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), peak_valid], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        x_norm = self.peak_norm(x)
        h_spec = x_norm[:, 0, :].view(b, s, self.d_model)
        p_slots = self.peak_slot_pool(x_norm[:, 1:, :], peak_valid).view(b, s, 8, SLOT_DIM)
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        y_norm = self.fusion_norm(y)
        h_mol = y_norm[:, 0, :]
        gate_logits = self.spec_pool_gate(y_norm[:, 1:, :]).squeeze(-1)
        sv_b = spec_valid.bool()
        any_sv = sv_b.any(dim=1, keepdim=True)
        safe_sv = torch.cat([sv_b[:, 0:1] | (~any_sv), sv_b[:, 1:]], dim=1)
        gate_w = F.softmax(torch.where(safe_sv, gate_logits, torch.full_like(gate_logits, -1e4)).float(), dim=-1).to(dtype=p_slots.dtype)
        peak_slots_mol = torch.einsum("bs,bskd->bkd", gate_w, p_slots)
        global_slots_mol = self.spec_global_slots(h_mol).view(b, 8, SLOT_DIM)
        q_slots = F.normalize(torch.cat([peak_slots_mol, global_slots_mol], dim=1).float(), dim=-1)
        return F.normalize(self.spec_proj(h_mol.float()), dim=-1), q_slots

    def encode_spectra_with_cond(self, peaks, meta, adduct_id, peak_len, spec_valid):
        """Return (z_spec, q_slots, fp_r2_probs, elem_pred17) for joint Stage-5 rerank + Spec2MolGen conditioning."""
        b, s, p, _ = peaks.shape
        bs = b * s
        pk = peaks.view(bs, p, _s3.PEAK_RAW_DIM)
        ang_mz, ang_nl = pk[..., 0:1] * self.fourier_freqs, pk[..., 3:4] * self.fourier_freqs
        peak_emb = self.peak_in(torch.cat([pk, torch.sin(ang_mz), torch.cos(ang_mz), torch.sin(ang_nl), torch.cos(ang_nl)], dim=-1))
        cls_tok = self.cls_spec.expand(bs, 1, self.d_model) + self.meta_proj(meta.view(bs, _s3.META_DIM)).unsqueeze(1) + self.adduct_emb(adduct_id.view(bs)).unsqueeze(1)
        x = torch.cat([cls_tok, peak_emb], dim=1)
        pos = torch.arange(p, device=peaks.device).unsqueeze(0)
        peak_valid = pos < peak_len.view(bs).unsqueeze(1)
        tok_valid = torch.cat([torch.ones((bs, 1), dtype=torch.bool, device=peaks.device), peak_valid], dim=1)
        attn_mask = torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(bs, 1, 1, p + 1)
        for blk in self.peak_blocks:
            x = blk(x, attn_mask=attn_mask)
        x_norm = self.peak_norm(x)
        h_spec = x_norm[:, 0, :].view(b, s, self.d_model)
        p_slots = self.peak_slot_pool(x_norm[:, 1:, :], peak_valid).view(b, s, 8, SLOT_DIM)
        y = torch.cat([self.cls_mol.expand(b, 1, self.d_model), h_spec], dim=1)
        f_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=peaks.device), spec_valid.bool()], dim=1)
        f_mask = torch.where(f_valid, 0.0, -1e4).to(dtype=y.dtype).view(b, 1, 1, s + 1)
        for blk in self.fusion_blocks:
            y = blk(y, attn_mask=f_mask)
        y_norm = self.fusion_norm(y)
        h_mol = y_norm[:, 0, :]
        gate_logits = self.spec_pool_gate(y_norm[:, 1:, :]).squeeze(-1)
        sv_b = spec_valid.bool()
        any_sv = sv_b.any(dim=1, keepdim=True)
        safe_sv = torch.cat([sv_b[:, 0:1] | (~any_sv), sv_b[:, 1:]], dim=1)
        gate_w = F.softmax(torch.where(safe_sv, gate_logits, torch.full_like(gate_logits, -1e4)).float(), dim=-1).to(dtype=p_slots.dtype)
        peak_slots_mol = torch.einsum("bs,bskd->bkd", gate_w, p_slots)
        global_slots_mol = self.spec_global_slots(h_mol).view(b, 8, SLOT_DIM)
        q_slots = F.normalize(torch.cat([peak_slots_mol, global_slots_mol], dim=1).float(), dim=-1)
        h_f = h_mol.float()
        z_spec = F.normalize(self.spec_proj(h_f), dim=-1)
        fp_r2_probs = torch.sigmoid(self.fp_r2_head(h_f))
        el_h = self.elem_trunk(h_f)
        elem17 = torch.cat([self.elem_head(el_h), torch.sigmoid(self.elem_bin_head(el_h))], dim=-1)
        return z_spec, q_slots, fp_r2_probs, elem17

    def encode_molecules(self, mol_feat, atom_u8, n_atoms, pair_triu_u8):
        h_fp = self.mol_in(mol_feat)
        for blk in self.mol_blocks:
            h_fp = blk(h_fp)
        z_fp = F.normalize(self.mol_out(h_fp).float(), dim=-1)
        fp_slots = self.fp_slot_proj(h_fp).view(h_fp.shape[0], N_FP_SLOTS, SLOT_DIM)
        me = self.mol_encoder
        b = atom_u8.shape[0]
        atom_feat = _sg.expand_atom_feat_torch(atom_u8, n_atoms)
        x = torch.cat([me.cls_tok.expand(b, 1, me.d_model), me.atom_in(atom_feat)], dim=1)
        w80 = (me.spd_emb.weight[me.spd_lut80] + me.bond_emb.weight[me.bond_lut80]).to(dtype=x.dtype)
        p_bias_triu = (pair_triu_u8.to(torch.int32).clamp(0, 79).unsqueeze(-1) == me.c80).to(dtype=x.dtype) @ w80
        p_bias_pad = torch.cat([p_bias_triu, w80[0:1].unsqueeze(0).expand(b, 1, me.nhead)], dim=1)
        attn_bias = F.pad(p_bias_pad[:, me.pair_lut].permute(0, 3, 1, 2), (1, 0, 1, 0), value=0.0)
        attn_bias = torch.where(me.cls_mask, me.cls_bias.to(dtype=x.dtype), attn_bias)
        atom_valid = me.pos63 < n_atoms.to(torch.int32).unsqueeze(1)
        tok_valid = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=x.device), atom_valid], dim=1)
        attn_bias = attn_bias + torch.where(tok_valid, 0.0, -1e4).to(dtype=x.dtype).view(b, 1, 1, _sg.MAX_ATOMS + 1)
        for blk in me.blocks:
            x = blk(x, attn_bias)
        x_norm = me.norm(x)
        z_gnn = F.normalize(me.mol_out(x_norm[:, 0, :]).float(), dim=-1)
        g_slots = self.graph_slot_pool(x_norm[:, 1:, :], atom_valid)
        alpha_g = torch.sigmoid(self.mol_fuse_gate).clamp(0.05, 0.95)
        z_mol = F.normalize((1.0 - alpha_g) * z_fp + alpha_g * z_gnn, dim=-1)
        c_slots = F.normalize(torch.cat([g_slots, fp_slots], dim=1).float(), dim=-1)
        return z_mol, c_slots


def load_speccrossranker_v1(ckpt_path, dev):
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    net = SpecCrossRankerV1().to(dev)
    net.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    net.eval()
    return net
