"""Mô hình SINH: phổ MS2 -> SMILES, huấn luyện trên train.parquet của cuộc thi.

Vì sao đáng thử: Class 3 thật (31 cấu trúc vắng cả bể 710k lẫn PubChem) có recall@25 chỉ
0,161 — 84% phân tử không có đáp án trong danh sách 25, nên không bộ chọn nào cứu được.
Đường duy nhất còn lại là SINH ra cấu trúc đúng.

Nguyên liệu: `train.parquet` có `normalized_smiles` + 2,54 triệu phổ timsTOF — đúng miền
thiết bị của cuộc thi và hoàn toàn được phép dùng.

CỔNG ĐĂNG KÝ TRƯỚC: mô hình phải đạt recall@25 >= 0,35 trên 31 cấu trúc Class-3 thật.
Pipeline hiện tại (gen + parent-rank) đạt 0,161. Dưới 0,35 thì đóng.

Tăng cường quan trọng: phổ eval là Q-TOF MassBank (5–22 đỉnh), thưa hơn timsTOF (~183 đỉnh),
nên khi huấn luyện ta ngẫu nhiên BỎ ĐỈNH (giữ 25–100%) để mô hình quen với phổ thưa.

Dùng:
    uv run python -I scripts/build_gen_model_notebook.py
    kaggle kernels push -p kaggle/gen-model
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "gen-model")
KID = os.environ.get("GM_ID", "cngnguynhuuz/casmi26-gen-model")
N_UNIQ = int(os.environ.get("GM_N", "150000"))
EPOCHS = int(os.environ.get("GM_EPOCHS", "12"))
BATCH = int(os.environ.get("GM_BATCH", "256"))
BEAM = int(os.environ.get("GM_BEAM", "25"))
MAXLEN = 256   # eval có SMILES tới 287 ký tự (lipid lớn); 80 sẽ cắt cụt 13/31
NBINS = 2000
D = 256
LAYERS = 4

_d = pd.read_parquet(os.path.join(ROOT, "artifacts", "class3_proxy.parquet"))
_ev = []
for i, r in enumerate(_d.itertuples(index=False)):
    mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_it, float)
    mx = float(it.max()) if len(it) else 0.0
    it = it / mx if mx > 0 else it
    _ev.append(dict(mid=f"c3p{i:02d}", k=str(r.key14), p=round(float(r.precursor_mz), 5),
                    a=str(r.adduct),
                    x=np.round(mz, 4).tolist(), y=np.round(it, 5).tolist()))
print(f"eval {len(_ev)} cấu trúc Class-3 thật | SMILES trung vị {_d.smiles.astype(str).str.len().median():.0f}")

SETUP = r"""
import os, sys, glob, json, time, math, random
import numpy as np, pandas as pd
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), flush=True)
except Exception as e:
    raise SystemExit('không có torch: ' + repr(e))
# image BYOD không kèm rdkit; cài từ wheel cp312 có sẵn trong dataset
import subprocess
_w = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
      if 'cp312' in os.path.basename(w)]
if _w:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', _w[0]],
                   check=False)
import rdkit
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
print('rdkit', rdkit.__version__, flush=True)

def find(name):
    hits = glob.glob(os.path.join('/kaggle/input', '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]
COMP = None
for p in (os.path.join('/kaggle/input', 'competitions', 'enveda-CASMI26-molecule-id-mass-spectra'),
          os.path.join('/kaggle/input', 'enveda-CASMI26-molecule-id-mass-spectra')):
    if os.path.exists(os.path.join(p, 'train.parquet')):
        COMP = p; break
assert COMP, 'không thấy dữ liệu cuộc thi'
print('COMP', COMP, flush=True)
"""

RUN = r"""
EV = json.loads(__EVAL__)
NBINS, MAXLEN, D, LAYERS = __NBINS__, __MAXLEN__, __D__, __LAYERS__
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# ---------- tokenizer ----------
CHARS = ['<pad>', '<bos>', '<eos>'] + list('#()+-123456=BCFHNOS[]clnors')
# gộp hai ký tự để Cl/Br thành một token
def tok(s):
    out, i = [], 0
    while i < len(s):
        two = s[i:i+2]
        if two in ('Cl', 'Br', 'Si'):
            out.append(two); i += 2
        else:
            out.append(s[i]); i += 1
    return out
samples = tok(''.join(CHARS[3:]))
CHARS = ['<pad>', '<bos>', '<eos>'] + sorted(set(samples) | set(CHARS[3:]))
stoi = {c: i for i, c in enumerate(CHARS)}
itos = {i: c for c, i in stoi.items()}
V = len(CHARS)
print('vocab', V, ''.join(CHARS), flush=True)

def encode_smiles(s, maxlen=MAXLEN):
    t = tok(s)[:maxlen-2]
    ids = [stoi['<bos>']] + [stoi[c] for c in t if c in stoi] + [stoi['<eos>']]
    return ids

def bin_spectrum(mz, it, prec):
    v = np.zeros(NBINS, np.float32)
    b = ((np.asarray(mz, float) - 10.0) / 0.5).astype(int)
    w = np.sqrt(np.clip(np.asarray(it, float), 0, None))
    ok = (b >= 0) & (b < NBINS)
    # bincount nhanh hơn np.add.at hàng chục lần với 150k phổ
    v = np.bincount(b[ok], weights=w[ok], minlength=NBINS).astype(np.float32)
    s = v.sum()
    if s > 0: v /= s
    return v, min(prec / 1000.0, 2.0)

# ---------- dữ liệu ----------
_pf = __import__('pyarrow.parquet', fromlist=['ParquetFile']).ParquetFile(
    os.path.join(COMP, 'train.parquet'))
seen, X, Y, P = set(), [], [], []
t0 = time.time()
for rg in range(_pf.metadata.num_row_groups):
    if len(seen) >= __NUNIQ__ or time.time() - t0 > 1800:
        break
    t = _pf.read_row_group(rg, columns=['inchikey14', 'normalized_smiles', 'precursor_mz',
                                        'instrument_type', 'ms2_mzs',
                                        'ms2_normalized_intensities']).to_pandas()
    t = t[t.instrument_type.astype(str).str.contains('tims', case=False, na=False)]
    for k, s, prec, mz, it in zip(t.inchikey14.astype(str), t.normalized_smiles.astype(str),
                                  t.precursor_mz.to_numpy(float),
                                  t.ms2_mzs, t.ms2_normalized_intensities):
        if k in seen or not s or len(s) > MAXLEN - 2:
            continue
        seen.add(k)
        v, pn = bin_spectrum(mz, it, prec)
        X.append(v); P.append(pn); Y.append(encode_smiles(s))
    print(f'  rg {rg}: {len(seen):,} cấu trúc | {time.time()-t0:.0f}s', flush=True)
X = np.stack(X); P = np.asarray(P, np.float32)
print(f'dữ liệu: {len(X):,} phổ | {int(np.median([len(y) for y in Y]))} token trung vị', flush=True)

# ---------- mô hình ----------
class Seq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(NBINS, D)
        self.prec = nn.Linear(1, D)
        enc = nn.TransformerEncoderLayer(D, 8, 4 * D, dropout=0.1, batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, LAYERS)
        self.tok = nn.Embedding(V, D)
        self.pos = nn.Embedding(MAXLEN, D)
        dec = nn.TransformerDecoderLayer(D, 8, 4 * D, dropout=0.1, batch_first=True,
                                         norm_first=True)
        self.dec = nn.TransformerDecoder(dec, LAYERS)
        self.out = nn.Linear(D, V)
    def forward(self, spec, prec, tgt):
        B = spec.shape[0]
        e = self.enc((self.proj(spec) + self.prec(prec[:, None])).unsqueeze(1)).squeeze(1)
        e = e.unsqueeze(1).expand(B, tgt.shape[1], D)
        T = tgt.shape[1]
        h = self.tok(tgt) + self.pos(torch.arange(T, device=tgt.device))[None]
        mask = torch.triu(torch.ones(T, T, device=tgt.device, dtype=torch.bool), 1)
        o = self.dec(h, e, tgt_mask=mask)
        return self.out(o)

model = Seq2Seq().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
npar = sum(p.numel() for p in model.parameters())
print(f'tham số {npar/1e6:.1f}M', flush=True)

Xs = torch.tensor(X, device=dev)
Ps = torch.tensor(P, device=dev)
idx = np.arange(len(X))
rng = np.random.default_rng(0)
for ep in range(__EPOCHS__):
    rng.shuffle(idx)
    model.train(); tot = nb = 0
    for i in range(0, len(idx) - __BATCH__, __BATCH__):
        b = idx[i:i+__BATCH__]
        # tăng cường: bỏ đỉnh ngẫu nhiên để giống phổ thưa Q-TOF
        s = Xs[b].clone()
        keep = torch.rand(s.shape, device=dev) < torch.rand(len(b), 1, device=dev) * 0.75 + 0.25
        s = s * keep
        s = s / s.sum(1, keepdim=True).clamp_min(1e-9)
        seqs = [Y[j] for j in b]
        T = max(len(x) for x in seqs)
        tgt = torch.full((len(b), T), stoi['<pad>'], dtype=torch.long, device=dev)
        for r, sq in enumerate(seqs):
            tgt[r, :len(sq)] = torch.tensor(sq, device=dev)
        logits = model(s, Ps[b], tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), tgt[:, 1:].reshape(-1),
                               ignore_index=stoi['<pad>'])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += float(loss); nb += 1
    print(f'  epoch {ep+1}/{__EPOCHS__} | loss {tot/max(nb,1):.3f} | {time.time()-t0:.0f}s',
          flush=True)

torch.save(model.state_dict(), '/kaggle/working/gen_model.pt')

# ---------- beam search ----------
@torch.no_grad()
def beam(spec, prec, width=__BEAM__, maxlen=MAXLEN):
    model.eval()
    s = torch.tensor(spec, device=dev)[None]
    p = torch.tensor([prec], device=dev)
    B = s.shape[0]
    e = model.enc((model.proj(s) + model.prec(p[:, None])).unsqueeze(1)).squeeze(1)
    beams = [(0.0, [stoi['<bos>']])]
    done = []
    for _ in range(maxlen):
        cand = []
        for sc, seq in beams:
            if seq[-1] == stoi['<eos>']:
                done.append((sc, seq)); continue
            tgt = torch.tensor([seq], device=dev)
            T = tgt.shape[1]
            h = model.tok(tgt) + model.pos(torch.arange(T, device=dev))[None]
            mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), 1)
            ee = e.expand(B, T, D)
            lo = model.out(model.dec(h, ee, tgt_mask=mask))[0, -1]
            lp = torch.log_softmax(lo, -1)
            top = torch.topk(lp, width)
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((sc + v, seq + [j]))
        beams = sorted(cand, key=lambda t: -t[0])[:width]
        if all(b[1][-1] == stoi['<eos>'] for b in beams):
            break
    done.extend(beams)
    done.sort(key=lambda t: -t[0])
    return done

def to_smiles(seq):
    out = []
    for i in seq[1:]:
        c = itos.get(i, '')
        if c == '<eos>': break
        if c.startswith('<'): continue
        out.append(c)
    return ''.join(out)

def k14(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    try: v = Chem.MolToInchiKey(m)
    except Exception: return None
    return v[:14] if v else None

res = []
for c in EV:
    v, pn = bin_spectrum(c['x'], c['y'], c['p'])
    out = beam(v, pn)
    keys = []
    for _sc, seq in out:
        k = k14(to_smiles(seq))
        if k and k not in keys:
            keys.append(k)
    rk = (keys.index(c['k']) + 1) if c['k'] in keys else None
    res.append(dict(mid=c['mid'], rank=rk, n_valid=len(keys),
                    s0=to_smiles(out[0][1]) if out else ''))
    if len(res) % 5 == 0:
        vv = [r['rank'] for r in res if r['rank']]
        print(f'  eval {len(res)}/{len(EV)} | trúng {(vv.count(1))} | vào top25 '
              f'{len(vv)}/{len(res)} | {time.time()-t0:.0f}s', flush=True)

d0 = pd.DataFrame(res)
d0.to_csv('/kaggle/working/gen_rows.csv', index=False)
v = d0['rank'].dropna().values
# tách theo độ dài để biết thất bại là do mô hình hay do cấu trúc quá dài
_slen = {c['mid']: len(str(x)) for c, x in zip(_ev, _d.smiles.astype(str))}
d0['slen'] = d0.mid.map(_slen)
_short = d0[d0.slen <= 80]; _long = d0[d0.slen > 80]
rep = dict(n=int(len(d0)), generated_ok=int((d0.n_valid > 0).sum()),
           by_len=dict(short=dict(n=int(len(_short)),
                                  recall25=round(float(_short['rank'].notna().mean()), 3)),
                       long=dict(n=int(len(_long)),
                                 recall25=round(float(_long['rank'].notna().mean()), 3))),
           recall25=round(float(len(v) / len(d0)), 3),
           top1=round(float((v == 1).mean()), 3) if len(v) else 0,
           mrr=round(float((1.0 / v).mean()), 4) if len(v) else 0,
           train_n=int(len(X)), params=round(npar / 1e6, 2),
           epochs=__EPOCHS__, seconds=round(time.time() - t0, 1))
json.dump(rep, open('/kaggle/working/gen_report.json', 'w'), indent=1)
print('\n=== MÔ HÌNH SINH: PHỔ -> SMILES ===')
print(json.dumps(rep, indent=1), flush=True)
print('CỔNG: recall25 >= 0.35 | pipeline hiện tại 0.161', flush=True)
assert rep['generated_ok'] > 0, 'không sinh được SMILES hợp lệ nào — mô hình không chạy'
"""

RUN = (
    RUN.replace("__EVAL__", repr(json.dumps(_ev)))
    .replace("__NUNIQ__", str(N_UNIQ)).replace("__EPOCHS__", str(EPOCHS))
    .replace("__BATCH__", str(BATCH)).replace("__BEAM__", str(BEAM))
    .replace("__NBINS__", str(NBINS)).replace("__MAXLEN__", str(MAXLEN))
    .replace("__D__", str(D)).replace("__LAYERS__", str(LAYERS))
)


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {"cells": [
    md("# CASMI26 — sinh SMILES từ phổ MS2\n\n"
       "Huấn luyện trên 2,54 triệu phổ timsTOF của cuộc thi. Cổng: recall@25 >= 0,35 trên 31 "
       "cấu trúc Class-3 thật (pipeline hiện tại 0,161).\n"),
    code(SETUP),
    code(RUN),
], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.12"}},
   "nbformat": 4, "nbformat_minor": 5}

os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
meta = {"id": KID, "title": KID.split("/")[-1].replace("-", " "), "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
        "dataset_sources": ["metric/rdkit-2026-3-3-wheel"],
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
        # image này (py3.12) có sẵn torch 2.10 và rdkit 2025.03.6; image 9a6bcf là py3.13 KHÔNG có rdkit
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", OUT, "| N", N_UNIQ, "epochs", EPOCHS, "batch", BATCH, "beam", BEAM)
