"""De novo decoder v3 for the P-DENOVO probe (heliosli/casmi26-lbprobe-pdenovo; casmi26_ops reports/c3_design_v0.md 38).
FPNet logits (fold-safe model 0, the pipeline's 10,226 bits) + molecular formula -> SMILES. Trained on the out-of-fold
logits of the competition training structures (each structure scored by the fold-safe model that never saw it) and on
natural-product structures (COCONUT 2026-11, LIPID MAPS, HMDB) with their true bits; panel natural products excluded.
Self-contained copy of the training code's model and sampler (casmi26_ops/rt/denovo_train.py, denovo_train2.py,
denovo_search.py)."""
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TOK = re.compile(r"(\[[^\]]+]|Br|Cl|N|O|S|P|F|I|B|C|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")
ELEMS = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I')
PAD, BOS, EOS = 0, 1, 2
MAXLEN = 160
D, NMEM = 384, 16
NB = 10226


def fvec(f):
    c = dict.fromkeys(ELEMS, 0)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el in c:
            c[el] += int(n) if n else 1
    return np.array([c[e] for e in ELEMS], np.float32)


def std_input(z, mu, sd):
    """the decoder's view of FPNet logits: per-bit standardised against the training-set logits, clipped, scaled"""
    return (0.09 + 0.28 * np.clip((np.asarray(z, np.float32) - mu) / sd, -3, 3)).astype(np.float32)


class Model2(nn.Module):
    def __init__(self, nbits, vocab):
        super().__init__()
        self.fp = nn.Linear(nbits, NMEM * D)
        self.fo = nn.Linear(len(ELEMS), D)
        self.mpos = nn.Parameter(torch.zeros(1, NMEM + 1, D))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 6, 4 * D, 0.1, batch_first=True, norm_first=True, activation='gelu'), 2)
        self.emb = nn.Embedding(vocab, D, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, MAXLEN + 2, D))
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, 6, 4 * D, 0.1, batch_first=True, norm_first=True, activation='gelu'), 6)
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, vocab))
        self.kind = nn.Embedding(2, D)

    def memory(self, bits, form, kind):
        m = torch.cat([self.fp(bits).view(len(bits), NMEM, D), self.fo(torch.log1p(form)).unsqueeze(1)], 1) + self.mpos
        return self.enc(m + self.kind(kind)[:, None, :])

    def forward(self, mem, tok):
        L = tok.shape[1]
        x = self.emb(tok) + self.pos[:, :L]
        mask = torch.triu(torch.full((L, L), float('-inf'), device=tok.device), 1)
        return self.out(self.dec(x, mem, tgt_mask=mask, tgt_key_padding_mask=tok == PAD))


def load(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    itos = ck['itos']
    m = Model2(NB, len(itos))
    m.load_state_dict({k: v.float() for k, v in ck['model'].items()})
    return m.to(device).eval(), itos


def amp_dtype(device):
    """bf16 where the GPU has it (training precision), fp16 on older cards such as the T4"""
    if device == 'cuda' and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def sample(model, itos, x, formula, n, device, temp=1.0):
    """n sampled SMILES strings for one query (x = std_input(logits), formula string)"""
    dt = amp_dtype(device)
    with torch.autocast('cuda', dtype=dt, enabled=device == 'cuda'):
        mem = model.memory(torch.from_numpy(x[None]).to(device), torch.from_numpy(fvec(formula)[None]).to(device),
                           torch.ones(1, dtype=torch.long, device=device))
    mem = mem.repeat_interleave(n, 0)
    seq = torch.full((n, 1), BOS, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(MAXLEN + 1):
        with torch.autocast('cuda', dtype=dt, enabled=device == 'cuda'):
            logit = model(mem, seq)[:, -1].float()
        nxt = torch.multinomial(F.softmax(logit / temp, -1), 1).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        seq = torch.cat([seq, nxt[:, None]], 1)
        done |= nxt == EOS
        if bool(done.all()):
            break
    out = []
    for row in seq[:, 1:].tolist():
        s = []
        for t in row:
            if t in (EOS, PAD):
                break
            s.append(itos[t])
        out.append(''.join(s))
    return out
