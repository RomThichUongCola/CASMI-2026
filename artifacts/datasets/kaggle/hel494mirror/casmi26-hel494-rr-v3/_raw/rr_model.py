"""Same-formula reranker: scores a candidate structure against a query spectrum by looking at both.

  peaks      contextual peak tokens from a frozen fold-safe FPNet encoder (FPNet.encode), projected to d
  structure  GINE message passing over the candidate's heavy-atom graph (atom / bond codes from rr_graph_cache.py)
  link       every (peak, fragment) mass match from rr_frag: fragment = mean of its atom embeddings, plus the
             embeddings of the atoms on both sides of each cut bond, the cut bond itself, number of cuts, hydrogen
             shift and mass error; matches of the same peak are attention-pooled
  scoring    per candidate a transformer over [molecule token, peak tokens + their explanation] -> one score;
             trained listwise (softmax over the query's candidates, cross-entropy on the truth)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

ATOM_CARD = (13, 7, 5, 3, 2, 2, 4)
BOND_CARD = (4, 2, 2)


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class GINE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h, src, dst, eb):
        agg = torch.zeros_like(h).index_add_(0, dst, F.gelu(h[src] + eb))
        return h + self.mlp(h + agg)


class Reranker(nn.Module):
    def __init__(self, d=256, d_q=512, layers_g=4, layers_t=3, heads=8, drop=0.1, no_spec=False):
        super().__init__()
        self.d = d
        self.no_spec = no_spec   # structure-only control (D2): the candidate is scored without the spectrum
        self.atom_emb = nn.ModuleList([nn.Embedding(n, d) for n in ATOM_CARD])
        self.bond_emb = nn.ModuleList([nn.Embedding(n, d) for n in BOND_CARD])
        self.gnn = nn.ModuleList([GINE(d) for _ in range(layers_g)])
        self.q_proj = nn.Linear(d_q, d)
        self.p_frag = nn.Linear(d, d); self.p_in = nn.Linear(d, d); self.p_out = nn.Linear(d, d); self.p_bond = nn.Linear(d, d)
        self.p_ncut = nn.Embedding(3, d); self.p_d = nn.Embedding(5, d); self.p_s = nn.Linear(3, d)
        self.p_mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.p_att = nn.Linear(d, 1)
        self.expl = nn.Embedding(2, d)
        self.mol = nn.Linear(d, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers_t)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, Xq, qpad, b):
        """Xq (Bq, N+1, d_q) frozen FPNet tokens (global first), qpad (Bq, N+1) True = pad; b: dict of batch tensors."""
        dev = Xq.device
        C = b["cand_q"].shape[0]; N = Xq.shape[1] - 1
        h = sum(emb(b["a_code"][:, k].long()) for k, emb in enumerate(self.atom_emb))
        eb = sum(emb(b["e_code"][:, k].long()) for k, emb in enumerate(self.bond_emb))
        e = b["e_idx"].long()
        src = torch.cat([e[:, 0], e[:, 1]]); dst = torch.cat([e[:, 1], e[:, 0]]); eb2 = torch.cat([eb, eb])
        for layer in self.gnn:
            h = layer(h, src, dst, eb2)
        A = h.shape[0]
        a_cand = b["a_cand"].long()
        ones_a = torch.ones(A, device=dev, dtype=h.dtype)
        mol = torch.zeros(C, self.d, device=dev, dtype=h.dtype).index_add_(0, a_cand, h)
        mol = mol / torch.zeros(C, device=dev, dtype=h.dtype).index_add_(0, a_cand, ones_a).clamp(min=1).unsqueeze(-1)

        P = b["pr_cand"].shape[0]
        T = self.q_proj(Xq)[b["cand_q"].long()]                       # (C, N+1, d)
        pad = qpad[b["cand_q"].long()]
        if P:
            pa_pair = b["pa_pair"].long()
            frag = torch.zeros(P, self.d, device=dev, dtype=h.dtype).index_add_(0, pa_pair, h[b["pa_atom"].long()])
            frag = frag / torch.zeros(P, device=dev, dtype=h.dtype).index_add_(
                0, pa_pair, torch.ones(pa_pair.shape[0], device=dev, dtype=h.dtype)).clamp(min=1).unsqueeze(-1)
            hz = torch.cat([h, torch.zeros(1, self.d, device=dev, dtype=h.dtype)])
            ez = torch.cat([eb, torch.zeros(1, self.d, device=dev, dtype=eb.dtype)])
            fix = lambda t, n: torch.where(t < 0, torch.full_like(t, n), t).long()  # noqa: E731
            hin = hz[fix(b["pr_cin"], A)].sum(1); hout = hz[fix(b["pr_cout"], A)].sum(1)
            bcut = ez[fix(b["pr_cut"], eb.shape[0])].sum(1)
            sc = torch.stack([b["pr_err"].float(), b["pr_ffrac"].float(), b["pr_mfrac"].float()], -1).to(h.dtype)
            pe = (self.p_frag(frag) + self.p_in(hin) + self.p_out(hout) + self.p_bond(bcut)
                  + self.p_ncut(b["pr_ncut"].long()) + self.p_d(b["pr_d"].long() + 2) + self.p_s(sc))
            pe = pe + self.p_mlp(pe)
            key = b["pr_cand"].long() * N + b["pr_peak"].long()
            att = self.p_att(pe).squeeze(-1).float()
            amax = torch.full((C * N,), -1e30, device=dev).scatter_reduce(0, key, att, "amax", include_self=True)
            w = torch.exp(att - amax[key])
            w = w / torch.zeros(C * N, device=dev).index_add_(0, key, w)[key]
            ecp = torch.zeros(C * N, self.d, device=dev, dtype=pe.dtype).index_add_(0, key, (w.unsqueeze(-1) * pe).to(pe.dtype))
            expl = torch.zeros(C * N, device=dev).index_add_(0, key, torch.ones(P, device=dev)).clamp(max=1).long()
            tok = T[:, 1:] + ecp.view(C, N, self.d).to(T.dtype) + self.expl(expl.view(C, N)).to(T.dtype)
        else:
            tok = T[:, 1:] + self.expl(torch.zeros(C, N, dtype=torch.long, device=dev)).to(T.dtype)
        if self.no_spec:
            x = self.mol(mol).to(T.dtype).unsqueeze(1)
            pad = torch.zeros(C, 1, dtype=torch.bool, device=dev)
        else:
            x = torch.cat([(T[:, 0] + self.mol(mol).to(T.dtype)).unsqueeze(1), tok], 1)
        for blk in self.blocks:
            x = blk(x, pad)
        return self.head(self.norm(x[:, 0])).squeeze(-1).float()


def listwise_loss(s, cand_q, cand_truth, n_q):
    """Softmax over each query's candidates; cross-entropy on the true candidate (one per query)."""
    q = cand_q.long()
    smax = torch.full((n_q,), -1e30, device=s.device).scatter_reduce(0, q, s, "amax", include_self=True)
    ex = torch.exp(s - smax[q])
    Z = torch.zeros(n_q, device=s.device).index_add_(0, q, ex)
    logp = s - smax[q] - torch.log(Z[q])
    t = cand_truth.bool()
    return -logp[t].mean(), (logp[t] >= torch.log(torch.full_like(logp[t], 0.5))).float().mean()


def to_device(batch, dev):
    out = {}
    for k, v in batch.items():
        if k == "items":
            continue
        out[k] = torch.as_tensor(v, device=dev)
    return out
