"""PX v1 model (reports/px_design.md).

System A (forward): structure encoder (FF-like message passing with condition FiLM, trained from scratch) -> atom
states; peak tokens (no intensities) pass 4 blocks of [token self-attention with neutral-loss relation bias ->
token-to-atom cross-attention with fragment-match bias -> FFN]; a head gives one logit per token, softmax over the
view's tokens = predicted intensity distribution. Loss: listwise cross-entropy against the observed intensities.
System B (pairwise): per observed peak of every query spectrum, a comparator reads both candidates' token states, the
difference of their predicted log-intensities, both explanation flags and the observed intensity; per-spectrum
evidence vectors plus the forward log-likelihood difference pass a small transformer across the query's spectra
(CE / instrument embedded, missing spectra masked). z(A, B) = 0.5 (f(A, B) - f(B, A)) + beta * sum_s delta_s, so
P(A > B) + P(B > A) = 1 exactly."""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from px_data import F_TOK

# common neutral losses (monoisotopic): H2O NH3 CO CO2 HCOOH C2H4 CH3OH CH2O HCl C2H2O CH4 H2 CH3 C3H6 HCN SO3
# hexose glucuronic-acid rhamnose pentose
LOSSES = [18.010565, 17.026549, 27.994915, 43.989829, 46.005479, 28.031300, 32.026215, 30.010565, 35.976678, 42.010565,
          16.031300, 2.015650, 15.023475, 42.046950, 27.010899, 79.956815, 162.052824, 176.032088, 146.057909, 132.042259]
N_REL = 2 * len(LOSSES) + 1
NO_PEAK_ATTN = os.environ.get('PX_NO_PEAK_ATTN') == '1'   # ablation (c3_design 14.2): each unit scored without peak-peak attention
REL_TOL = 0.005


def relations(mz):
    """(U, T) m/z -> (U, T, T, N_REL): token i minus token j equals a common loss (both directions), plus self."""
    diff = mz[:, :, None] - mz[:, None, :]
    L = torch.tensor(LOSSES, device=mz.device, dtype=mz.dtype)
    fwd = (diff[..., None] - L).abs() <= REL_TOL
    bwd = (-diff[..., None] - L).abs() <= REL_TOL
    eye = torch.eye(mz.shape[1], device=mz.device, dtype=torch.bool).expand(mz.shape[0], -1, -1)[..., None]
    return torch.cat([fwd, bwd, eye], -1).float()


class Encoder(nn.Module):
    ATOM_CARD = (13, 7, 5, 3, 2, 2, 4)
    BOND_CARD = (4, 2, 2)

    def __init__(self, d=256, layers=6, n_add=64, n_inst=8):
        super().__init__()
        self.aemb = nn.ModuleList([nn.Embedding(c, d) for c in self.ATOM_CARD])
        self.bemb = nn.ModuleList([nn.Embedding(c, d) for c in self.BOND_CARD])
        self.cond_add = nn.Embedding(n_add, d)
        self.cond_inst = nn.Embedding(n_inst, d)
        self.cond_lin = nn.Linear(3, d)
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.film = nn.ModuleList([nn.Linear(d, 2 * d) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

    def cond(self, c):
        return (self.cond_add(c[:, 1].long().clamp(0, 63)) + self.cond_inst(c[:, 4].long().clamp(0, 7))
                + self.cond_lin(c[:, [0, 2, 3]]))

    def forward(self, b, cu):
        h = sum(e(b['at'][:, i]) for i, e in enumerate(self.aemb))
        e = sum(m(b['bc'][:, i]) for i, m in enumerate(self.bemb))
        src = torch.cat([b['ed'][:, 0], b['ed'][:, 1]])
        dst = torch.cat([b['ed'][:, 1], b['ed'][:, 0]])
        e2 = torch.cat([e, e])
        ca = cu[b['a_view']]
        for L in range(len(self.msg)):
            m = self.msg[L](torch.cat([h[src], e2], 1)).float()
            agg = torch.zeros(h.shape, device=h.device, dtype=torch.float32).index_add_(0, dst, m)
            g, beta = self.film[L](ca).chunk(2, 1)
            h = self.norm[L](h + self.upd[L](torch.cat([h, agg], 1)) * (1 + g) + beta).float()
        return h


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.qkv, self.o1 = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.rel = nn.Linear(N_REL, heads)
        self.n2, self.q2, self.kv2, self.o2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.mbias = nn.Linear(3, heads)
        self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))

    def attn(self, q, k, v, bias, kmask):
        s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(self.dh) + bias.float()
        s = s.masked_fill(~kmask[:, None, None, :], -1e4)
        return torch.softmax(s, -1) @ v.float()

    def forward(self, x, tmask, rel, H, amask, mb):
        U, T, d = x.shape
        A = H.shape[1]
        if not NO_PEAK_ATTN:
            y = self.n1(x)
            q, k, v = self.qkv(y).view(U, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
            x = x + self.o1(self.attn(q, k, v, self.rel(rel).permute(0, 3, 1, 2), tmask).transpose(1, 2).reshape(U, T, d))
        y = self.n2(x)
        q = self.q2(y).view(U, T, self.h, self.dh).transpose(1, 2)
        k, v = self.kv2(H).view(U, A, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        x = x + self.o2(self.attn(q, k, v, self.mbias(mb).permute(0, 3, 1, 2), amask).transpose(1, 2).reshape(U, T, d))
        return x + self.ff(self.n3(x))


class PX(nn.Module):
    def __init__(self, d=256, layers=6, blocks=4, heads=8, d_cmp=64, d_ce=128):
        super().__init__()
        self.d = d
        self.enc = Encoder(d, layers)
        self.tok = nn.Sequential(nn.Linear(F_TOK + 3, d), nn.SiLU(), nn.Linear(d, d))
        self.tok_c = nn.Linear(d, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(blocks)])
        self.nf = nn.LayerNorm(d)
        self.fwd = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.cmp = nn.Sequential(nn.Linear(3 * d + 5, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, d_cmp))
        self.ce_in = nn.Linear(d_cmp + 1 + d, d_ce)
        layer = nn.TransformerEncoderLayer(d_ce, 4, 2 * d_ce, dropout=0.0, batch_first=True, norm_first=True)
        self.ce = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_ce), nn.Linear(d_ce, 1))
        self.beta = nn.Parameter(torch.ones(()))

    def views(self, b):
        """Token states (U, T, d), forward log-probabilities over each view's tokens (U, T), condition embeddings."""
        cu = self.enc.cond(b['cond'])
        h = self.enc(b, cu)
        U, Tm = b['typ'].shape
        Am = b['amask'].shape[1]
        H = torch.zeros(U, Am, self.d, device=h.device, dtype=h.dtype)
        H[b['a_view'], b['a_pos']] = h
        x = self.tok(torch.cat([b['feats'], F.one_hot(b['typ'], 3).float()], -1)) + self.tok_c(cu)[:, None, :]
        rel = relations(b['mz'])
        for blk in self.blocks:
            x = blk(x, b['tmask'], rel, H, b['amask'], b['mb'])
        x = self.nf(x)
        logit = self.fwd(x).squeeze(-1).float().masked_fill(~b['tmask'], -1e4)
        return x, torch.log_softmax(logit, -1), cu

    @staticmethod
    def fwd_loss(lp, b, rows=None):
        w = b['lab'] if rows is None else b['lab'][rows]
        lp = lp if rows is None else lp[rows]
        return -(w * lp).sum(-1).mean()

    def pair_logit(self, b, x, lp, cu):
        iA, iB = b['iA'], b['iB']
        om = b['omask'][iA].float()
        w = b['lab'][iA]
        isp = (b['typ'][iA] == 1).float()
        hA, hB = b['expl'][iA] * om, b['expl'][iB] * om
        dl = (lp[iA] - lp[iB]) * om

        def side(a, c, dlx, ha, hc):
            return torch.cat([x[a], x[c], x[a] - x[c], dlx[..., None], ha[..., None], hc[..., None], w[..., None],
                              isp[..., None]], -1)
        v_ab = (self.cmp(side(iA, iB, dl, hA, hB)).float() * om[..., None]).sum(1)
        v_ba = (self.cmp(side(iB, iA, -dl, hB, hA)).float() * om[..., None]).sum(1)
        delta = (w * dl).sum(1)
        Q, sq, sp = b['n_query'], b['s_query'], b['s_pos']
        S = int(sp.max().item()) + 1
        qm = torch.zeros(Q, S, device=x.device, dtype=torch.bool)
        qm[sq, sp] = True

        def agg(v, dsign):
            e = self.ce_in(torch.cat([v, dsign * delta[:, None], cu[iA]], -1)).float()
            E = torch.zeros(Q, S, e.shape[1], device=x.device, dtype=e.dtype)
            E[sq, sp] = e
            y = self.ce(E, src_key_padding_mask=~qm).float()
            y = (y * qm[..., None]).sum(1) / qm.sum(1, keepdim=True).clamp_min(1)
            return self.out(y).squeeze(-1).float()
        dsum = torch.zeros(Q, device=x.device, dtype=torch.float32).index_add_(0, sq, delta.float())
        return 0.5 * (agg(v_ab, 1.0) - agg(v_ba, -1.0)) + self.beta * dsum, dsum

    @staticmethod
    def pair_loss(z):
        return F.softplus(-z).mean()
