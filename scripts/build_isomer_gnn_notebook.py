"""Huấn luyện bộ chấm ĐỒNG PHÂN bằng GNN + transformer đỉnh phổ, trên phổ timsTOF của
chính cuộc thi (đúng miền), kiểm định trên 248 cấu trúc Class-2 thật.

Khác lần thất bại trước (LGBM + đặc trưng thủ công, top-1 0,191 < f_comb 0,263):
  - đây là mô hình spectrum->structure thật, không phải GBM trên đặc trưng đếm;
  - dữ liệu huấn luyện là train.parquet (2,54 triệu phổ timsTOF) chứ không phải MassBank.

CỔNG ĐĂNG KÝ TRƯỚC (không đổi sau khi thấy kết quả):
  top-1 trên 248 ca >= 0,30  VÀ  > f_comb 0,263  VÀ  > GLACIER trên cùng tập.
  Dưới mức đó: đóng hướng, không nộp.

KỶ LUẬT: probe 50 bước trước, assert max|Δw| > 0 và đo giây/bước, rồi mới chạy dài.

Dùng:
    uv run python -I scripts/build_isomer_gnn_notebook.py
    kaggle kernels push -p kaggle/isomer-gnn -t 43200
"""

from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("IGNN_OUT") or os.path.join(ROOT, "kaggle", "isomer-gnn")
BIG = os.environ.get("IGNN_BIG", "0") == "1"
KID = os.environ.get("IGNN_ID", "cngnguynhuuz/casmi26-isomer-gnn")
NQ = int(os.environ.get("IGNN_NQ", "20000"))
NC = int(os.environ.get("IGNN_NC", "8"))
PPM = float(os.environ.get("IGNN_PPM", "10"))
MAXC = int(os.environ.get("IGNN_MAXC", "40000"))
DATA_S = int(os.environ.get("IGNN_DATA_S", "3000"))
TRAIN_S = int(os.environ.get("IGNN_TRAIN_S", "12000"))
EVAL_N = int(os.environ.get("IGNN_EVAL_N", "248"))
IMG = ("gcr.io/kaggle-private-byod/python@sha256:"
       "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")

RR = open(os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8").read()
PROTO = open(os.path.join(ROOT, "scripts", "isomer_gnn_proto.py"), encoding="utf-8").read()
LIB = PROTO.split("def batch_loss")[0].split('RDLogger.DisableLog("rdApp.*")')[1]
LIB = LIB.replace("sys.path.insert(0, \"kaggle/rrpack\")\n", "")
LIB = LIB.replace("import rr_features_runtime as RR", "")

# ---- tập kiểm định: đúng 248 ca của c2proxy (chỉ để đếm, không dùng để huấn luyện) ----
import pandas as pd  # noqa: E402

_EVAL_JSON = open(os.path.join(ROOT, "artifacts", "eval_cases.json"), encoding="utf-8").read()

_pc = pd.read_csv(os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv"))
_pc["found"] = _pc.found.astype(str).str.lower().isin(("true", "1"))
_ho = sorted({str(x) for x in pd.read_parquet(
    os.path.join(ROOT, "artifacts", "validation_external.parquet")).key14.astype(str)})

SETUP = r"""
import os, sys, glob, json, time, subprocess, random
import numpy as np, pandas as pd
WHEEL=[w for w in glob.glob('/kaggle/input/**/rdkit*.whl',recursive=True) if 'cp312' in os.path.basename(w)]
if WHEEL: subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',WHEEL[0]],check=False)
import torch, torch.nn as nn, torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as RDM
RDLogger.DisableLog('rdApp.*')
import rdkit; print('rdkit',rdkit.__version__,'| torch',torch.__version__,'| cuda',torch.cuda.is_available(),flush=True)

def find(n):
    h=sorted(glob.glob('/kaggle/input/**/'+n,recursive=True),key=len)
    if not h: raise FileNotFoundError(n)
    return h[0]

def find_comp(n):
    for p in (f'/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/{n}',
              f'/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/{n}'):
        if os.path.exists(p): return p
    return find(n)

HOLD = set(json.loads(r'''__HOLDJSON__'''))
""" + LIB + r"""

RR_SRC = r'''""" + RR.replace("'''", "\\'\\'\\'") + r"""'''
open('/kaggle/working/rr_features_runtime.py','w',encoding='utf-8').write(RR_SRC)
sys.path.insert(0,'/kaggle/working')
import rr_features_runtime as RR
print('rr_features_runtime nap xong', flush=True)

POOL = find('pool_meta.parquet')
pool = pd.read_parquet(POOL, columns=['key','smiles','formula']).dropna(subset=['smiles','formula'])
pool['formula']=pool.formula.astype(str)
pool = pool[~pool.key.astype(str).isin(HOLD)]
by_f={}
for k,s,f in zip(pool.key.astype(str),pool.smiles.astype(str),pool.formula):
    by_f.setdefault(f,[]).append((k,s))
print(f'be {len(pool):,} cau truc | {len(by_f):,} cong thuc', flush=True)

_tr = pd.read_parquet(find_comp('train.parquet'),
    columns=['normalized_smiles','inchikey14','molecular_formula','adduct','precursor_mz',
             'ionization_mode','ms2_mzs','ms2_normalized_intensities','num_peaks'])
_tr = _tr[_tr.inchikey14.notna() & _tr.normalized_smiles.notna()]
_tr = _tr[~_tr.inchikey14.astype(str).isin(HOLD)]
_tr = _tr.sort_values('num_peaks',ascending=False).drop_duplicates('inchikey14')
rng=np.random.default_rng(11)
if len(_tr)>__NQ__:
    _tr=_tr.iloc[np.sort(rng.choice(len(_tr),__NQ__,replace=False))]
print(f'truy van timsTOF: {len(_tr):,}', flush=True)
"""

DATA = r"""
t0=time.time(); PACK={}
def pack_of(s):
    p=PACK.get(s)
    if p is None:
        try: p=mol_pack(s)
        except Exception: p=None
        PACK[s]=p
    return p

def sqrtn(v):
    w=np.sqrt(np.clip(np.asarray(v,float),0,None)); t=w.sum()
    return (w/t if t>0 else w).astype(np.float32)

GROUPS=[]; ntry=0; nskip_frag=0
for r in _tr.itertuples(index=False):
    if time.time()-t0 > __DATA_S__: break
    ntry+=1
    f=str(r.molecular_formula); grp=by_f.get(f,[])
    truth=str(r.normalized_smiles)
    k=int(r.ionization_mode and str(r.ionization_mode).lower().startswith('pos'))
    if len(grp)>=1:
        k_take=min(len(grp),__NC__-1)
        pick=[grp[i] for i in np.sort(rng.choice(len(grp),k_take,replace=False))]
    else:
        pick=[]
    cands=[truth]+[s for _k,s in pick if s!=truth][:__NC__-1]
    if len(cands)<2: continue
    packs=[]
    ok=True
    for s in cands:
        p=pack_of(s)
        if p is None: ok=False; break
        packs.append(p)
    if not ok: nskip_frag+=1; continue
    mz=np.asarray(r.ms2_mzs,float); it=sqrtn(r.ms2_normalized_intensities)
    o=np.argsort(mz); mz=mz[o]; it=it[o]
    prec=float(r.precursor_mz)
    peaks=np.stack([mz, it, np.abs(mz-prec)/500.0],1).astype(np.float32)
    GROUPS.append(dict(peaks=peaks, cands=cands, y=0))
    if ntry%2000==0:
        print(f'  {ntry} truy van | {len(GROUPS)} nhom | {len(PACK)} cau truc | {time.time()-t0:.0f}s',flush=True)
print(f'[data] {len(GROUPS):,} nhom | {len(PACK):,} cau truc | bo {nskip_frag} | {time.time()-t0:.0f}s',flush=True)
assert len(GROUPS)>2000, 'qua it nhom huan luyen'
import pickle
pickle.dump(dict(GROUPS=GROUPS,PACK=PACK), open('/kaggle/working/train_data.pkl','wb'))
print('[data] da luu', flush=True)
"""

TRAIN = r"""
import pickle, torch
DEV='cuda' if torch.cuda.is_available() else 'cpu'
D=pickle.load(open('/kaggle/working/train_data.pkl','rb'))
GROUPS=D['GROUPS']; PACK=D['PACK']; print('nap', len(GROUPS),'nhom',flush=True)

def tt(p):
    return dict(x=torch.from_numpy(p['x']), ei=torch.from_numpy(p['ei']),
                eb=torch.from_numpy(p['eb']), fm=p['fm'], fz=torch.from_numpy(p['fz']))
TP={s:tt(p) for s,p in PACK.items()}
for s,p in TP.items():
    for k in ('x','ei','eb','fz'): TP[s][k]=TP[s][k].to(DEV)

model=__MODEL__().to(DEV)
print('tham so', sum(p.numel() for p in model.parameters()), flush=True)
opt=torch.optim.Adam(model.parameters(), lr=2e-3)

def step_batch(idx):
    # số ứng viên mỗi nhóm khác nhau (nhóm công thức nhỏ), nên KHÔNG gộp cả lô vào một
    # ma trận được: tính cross-entropy từng nhóm rồi lấy trung bình.
    losses = []
    for gi in idx:
        g=GROUPS[gi]
        pk=torch.from_numpy(g['peaks']).to(DEV)
        s=torch.stack([model(TP[str(c)], pk) for c in g['cands']]).unsqueeze(0)
        losses.append(F.cross_entropy(s, torch.tensor([g['y']], device=DEV)))
    return torch.stack(losses).mean()

# ---- PROBE: 50 buoc, phai chung minh trong so doi ----
snap={n:p.detach().clone() for n,p in model.named_parameters()}
B=8
t0=time.time()
for i in range(50):
    idx=[random.randrange(len(GROUPS)) for _ in range(B)]
    opt.zero_grad(); l=step_batch(idx); l.backward(); opt.step()
    if i%10==0: print(f'  probe {i:2d} loss {l.item():.4f} | {time.time()-t0:.1f}s', flush=True)
dt=(time.time()-t0)/50
moved=max(float((p.detach()-snap[n]).abs().max()) for n,p in model.named_parameters())
print(f'[probe] giay/buoc {dt:.2f} | max|dw| {moved:.3e} | loss cuoi {l.item():.4f}', flush=True)
assert moved>1e-6, f'TRONG SO KHONG DOI ({moved:.2e}) — dung lai'
est=dt*len(GROUPS)/B
print(f'[probe] uoc 1 epoch {est/60:.1f} phut | ngan sach {__TRAIN_S__}s', flush=True)

# ---- huan luyen that ----
best=None; ep=0; t1=time.time()
while time.time()-t1 < __TRAIN_S__:
    order=list(range(len(GROUPS))); random.shuffle(order)
    tot=0.0; nb=0
    for j in range(0,len(order),B*4):
        idx=order[j:j+B*4]
        if not idx: break
        opt.zero_grad(); l=step_batch(idx); l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
        opt.step(); tot+=float(l); nb+=1
    ep+=1
    print(f'[train] epoch {ep} loss {tot/max(nb,1):.4f} | {time.time()-t1:.0f}s', flush=True)
    torch.save(model.state_dict(), '/kaggle/working/isomer_gnn.pt')
print('[train] xong', ep, 'epoch', flush=True)
torch.save(model.state_dict(), '/kaggle/working/isomer_gnn.pt')
"""

EVAL = r"""
import torch, numpy as np, pandas as pd
from rdkit import Chem
DEV='cuda' if torch.cuda.is_available() else 'cpu'
model=__MODEL__().to(DEV); model.load_state_dict(torch.load('/kaggle/working/isomer_gnn.pt')); model.eval()

mass=np.load(find('pc_mass.npy'),mmap_mode='r'); off=np.load(find('pc_off.npy'),mmap_mode='r'); smi=np.load(find('pc_smiles.npy'),mmap_mode='r')
order=np.argsort(np.asarray(mass,dtype=np.float64),kind='stable'); ms=np.asarray(mass,dtype=np.float64)[order]
def smiles_at(i):
    a,b=int(off[i]),int(off[i+1])
    return bytes(np.asarray(smi[a:b])).decode('utf-8','replace') if 0<b-a<=400 else None

CASES=json.loads(open('/kaggle/working/eval_cases.json').read())[:__EVAL_N__]
def k14(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None
    try:
        v=Chem.MolToInchiKey(m); return (v or '')[:14]
    except Exception: return None

rows=[]; t0=time.time()
for ci,c in enumerate(CASES):
    mz=np.asarray(c['x'],float); it=np.asarray(c['y'],float); t=it.sum()
    it=it/t if t>0 else it
    prec=float(c['p'])
    peaks=torch.tensor(np.stack([mz,it,np.abs(mz-prec)/500.0],1),dtype=torch.float32,device=DEV)
    want=None
    try:
        m0=Chem.MolFromSmiles(c['smi'])
        want=RDM.CalcMolFormula(m0) if m0 is not None else None
    except Exception: want=None
    if want is None: continue
    seen=set(); cands=[]
    for sh in (0.0,1.007276):
        c0=c['nm']+sh
        i0=int(np.searchsorted(ms,c0*(1-__PPM__*1e-6),'left')); i1=int(np.searchsorted(ms,c0*(1+__PPM__*1e-6),'right'))
        if i1-i0>__MAXC__: i1=i0+__MAXC__
        for j in range(i0,i1):
            s=smiles_at(int(order[j]))
            if s is None or s in seen: continue
            seen.add(s)
            m=Chem.MolFromSmiles(s)
            if m is None: continue
            try:
                if RDM.CalcMolFormula(m)!=want: continue
            except Exception: continue
            cands.append(s)
    if not cands: continue
    packs=[]
    for s in cands:
        p=pack_of(s)
        if p is not None: packs.append((s,p))
    if len(packs)<2: continue
    with torch.no_grad():
        vals=[]
        for _s,_p in packs:
            _pp=tt(_p)
            _pp={k:(v.to(DEV) if torch.is_tensor(v) else v) for k,v in _pp.items()}
            vals.append(float(model(_pp,peaks)))
        sc=torch.tensor(vals)
    oi=torch.argsort(sc,descending=True).numpy()
    order_sm=[packs[i][0] for i in oi]
    rank=None
    for r_i,s in enumerate(order_sm,1):
        if k14(s)==c['k']: rank=r_i; break
    rows.append(dict(mid=c['mid'],n=len(packs),rank=rank))
    if (ci+1)%10==0: print(f'  {ci+1}/{len(CASES)} | {time.time()-t0:.0f}s',flush=True)
df=pd.DataFrame(rows); df.to_csv('/kaggle/working/gnn_rows.csv',index=False)
v=df['rank'].fillna(1e6).values
print(json.dumps(dict(n=int(len(df)),found=int(df['rank'].notna().sum()),
    top1=round(float((v==1).mean()),3),top3=round(float((v<=3).mean()),3),
    top5=round(float((v<=5).mean()),3),mrr=round(float(np.mean(1/v)),4),
    median=float(np.median(v))),indent=1))
print('[eval] XONG',flush=True)
"""


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


SETUP = SETUP.replace("__HOLDJSON__", json.dumps(_ho))
SETUP = SETUP.replace("__NQ__", str(NQ))
DATA = DATA.replace("__DATA_S__", str(DATA_S)).replace("__NC__", str(NC))
TRAIN = TRAIN.replace("__TRAIN_S__", str(TRAIN_S)).replace("__MODEL__", "ScorerBig" if BIG else "Scorer")
EVAL = EVAL.replace("__EVAL_N__", str(EVAL_N)).replace("__MODEL__", "ScorerBig" if BIG else "Scorer")
EVAL = (EVAL.replace("__PPM__", str(PPM)).replace("__MAXC__", str(MAXC))
        .replace("pack_of", "pack_of"))

HOLD_CELL = ""

EVAL_CELL = ("EVAL_JSON = r'__EVALJSON__'\n"
             "open('/kaggle/working/eval_cases.json','w').write(EVAL_JSON)\n"
             "print('eval_cases', len(json.loads(EVAL_JSON)), flush=True)\n")
EVAL_CELL = EVAL_CELL.replace("__EVALJSON__", _EVAL_JSON)

__RRB64__ = "IiIiVHLDrWNoIMSR4bq3YyB0csawbmcgcmVyYW5rZXIgY8O5bmcgY8O0bmcgdGjhu6ljIChydW50aW1lIGNobyBrZXJuZWwgbuG7mXApLiIiIgppbXBvcnQgaXRlcnRvb2xzCmZyb20gZnVuY3Rvb2xzIGltcG9ydCBscnVfY2FjaGUKCmltcG9ydCBudW1weSBhcyBucApmcm9tIHJka2l0IGltcG9ydCBDaGVtLCBSRExvZ2dlcgpmcm9tIHJka2l0LkNoZW0gaW1wb3J0IERlc2NyaXB0b3JzCmZyb20gcmRraXQuQ2hlbS5yZE1vbERlc2NyaXB0b3JzIGltcG9ydCBDYWxjTW9sRm9ybXVsYQpmcm9tIHJka2l0IGltcG9ydCBDaGVtCgpSRExvZ2dlci5EaXNhYmxlTG9nKCJyZEFwcC4qIikKQ2hlbSA9IENoZW0KUFJPVE9OID0gMS4wMDcyNzY0NjYKCgpAbHJ1X2NhY2hlKG1heHNpemU9NDAwMDAwKQpkZWYgZnJhZ19pbmZvKHNtaSk6CiAgICBtb2wgPSBDaGVtLk1vbEZyb21TbWlsZXMoc21pKQogICAgaWYgbW9sIGlzIE5vbmU6CiAgICAgICAgcmV0dXJuIE5vbmUKICAgIGJvbmRzID0gW2IuR2V0SWR4KCkgZm9yIGIgaW4gbW9sLkdldEJvbmRzKCkKICAgICAgICAgICAgIGlmIG5vdCBiLklzSW5SaW5nKCkgYW5kIGIuR2V0Qm9uZFR5cGUoKSA9PSBDaGVtLkJvbmRUeXBlLlNJTkdMRV0KICAgIG1zID0ge0Rlc2NyaXB0b3JzLkV4YWN0TW9sV3QobW9sKX0KICAgIHBhaXJzID0gW10KICAgIGZvciBrIGluICgxLCAyKToKICAgICAgICBmb3IgY29tYm8gaW4gaXRlcnRvb2xzLmNvbWJpbmF0aW9ucyhib25kcywgayk6CiAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgIGIyID0gQ2hlbS5SV01vbChtb2wpCiAgICAgICAgICAgICAgICBmb3IgaWR4IGluIHNvcnRlZChjb21ibywgcmV2ZXJzZT1UcnVlKToKICAgICAgICAgICAgICAgICAgICBiZCA9IG1vbC5HZXRCb25kV2l0aElkeChpZHgpCiAgICAgICAgICAgICAgICAgICAgYjIuUmVtb3ZlQm9uZChiZC5HZXRCZWdpbkF0b21JZHgoKSwgYmQuR2V0RW5kQXRvbUlkeCgpKQogICAgICAgICAgICAgICAgZnJzID0gQ2hlbS5HZXRNb2xGcmFncyhiMiwgYXNNb2xzPVRydWUsIHNhbml0aXplRnJhZ3M9RmFsc2UpCiAgICAgICAgICAgICAgICBmbSA9IFtdCiAgICAgICAgICAgICAgICBmb3IgZiBpbiBmcnM6CiAgICAgICAgICAgICAgICAgICAgaWYgZi5HZXROdW1BdG9tcygpIDwgMjoKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgICAgICB0cnk6CiAgICAgICAgICAgICAgICAgICAgICAgIG0gPSBEZXNjcmlwdG9ycy5FeGFjdE1vbFd0KGYpCiAgICAgICAgICAgICAgICAgICAgZXhjZXB0IEV4Y2VwdGlvbjoKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgICAgICBpZiBtID4gMDoKICAgICAgICAgICAgICAgICAgICAgICAgZm0uYXBwZW5kKG0pCiAgICAgICAgICAgICAgICAgICAgICAgIG1zLmFkZChyb3VuZChtLCA0KSkKICAgICAgICAgICAgICAgIGlmIGsgPT0gMSBhbmQgbGVuKGZtKSA9PSAyOgogICAgICAgICAgICAgICAgICAgIHBhaXJzLmFwcGVuZCgocm91bmQoZm1bMF0sIDQpLCByb3VuZChmbVsxXSwgNCkpKQogICAgICAgICAgICBleGNlcHQgRXhjZXB0aW9uOgogICAgICAgICAgICAgICAgY29udGludWUKICAgIHJldHVybiAodHVwbGUoc29ydGVkKG1zKSksIGZsb2F0KERlc2NyaXB0b3JzLkV4YWN0TW9sV3QobW9sKSksIGxlbihtcyksCiAgICAgICAgICAgIG1vbC5HZXRSaW5nSW5mbygpLk51bVJpbmdzKCksIHR1cGxlKHBhaXJzKSkKCgpkZWYgX2ZsYWdzKGlvbl9zb3J0ZWQsIHBlYWtzLCBwcG0pOgogICAgbG8gPSBucC5zZWFyY2hzb3J0ZWQoaW9uX3NvcnRlZCwgcGVha3MgKiAoMSAtIHBwbSAqIDFlLTYpLCAibGVmdCIpCiAgICBoaSA9IG5wLnNlYXJjaHNvcnRlZChpb25fc29ydGVkLCBwZWFrcyAqICgxICsgcHBtICogMWUtNiksICJyaWdodCIpCiAgICByZXR1cm4gaGkgPiBsbwoKCmRlZiBmZWF0dXJlc19mb3IobWFzc2VzLCBwYWlycywgc3BlY3RyYSwgcHBtPTEwLjApOgogICAgYXJyID0gbnAuYXNhcnJheShtYXNzZXMsIG5wLmZsb2F0NjQpCiAgICBhcnIgPSBhcnJbYXJyID49IDQwLjBdCiAgICBvdXQgPSBkaWN0KGZfZXhwbF9tYXg9MC4wLCBmX2V4cGxfbWVhbj0wLjAsIGZfZnJhY19tYXg9MC4wLCBmX2ZyYWNfbWVhbj0wLjAsCiAgICAgICAgICAgICAgIGZfbm1hdGNoX21heD0wLjAsIGZfY29tYl9tYXg9MC4wLCBmX2NvbWJfbWVhbj0wLjAsCiAgICAgICAgICAgICAgIGZfY29tcF9tYXg9MC4wLCBmX2NvbXBfbWVhbj0wLjAsIGZfbG9zc19tYXg9MC4wLCBmX2xvc3NfbWVhbj0wLjAsCiAgICAgICAgICAgICAgIGZfbmZyYWc9ZmxvYXQobGVuKGFycikpLCBmX25wYWlyPWZsb2F0KGxlbihwYWlycykpKQogICAgaWYgbm90IGxlbihhcnIpOgogICAgICAgIHJldHVybiBvdXQKICAgIGV4LCBmciwgbm0sIGNiLCBjcCwgbHMgPSBbXSwgW10sIFtdLCBbXSwgW10sIFtdCiAgICBmb3Igc3AgaW4gc3BlY3RyYToKICAgICAgICBteiwgaXQgPSBzcFsibXoiXSwgc3BbIml0Il0KICAgICAgICBpZiBsZW4obXopICE9IGxlbihpdCk6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgdG90ID0gaXQuc3VtKCkgaWYgbGVuKGl0KSBlbHNlIDAuMAogICAgICAgIGlmIG5vdCBsZW4obXopIG9yIHRvdCA8PSAwOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHNpZ24gPSBQUk9UT04gaWYgc3BbIm1vZGUiXSA+IDAgZWxzZSAtUFJPVE9OCiAgICAgICAgaW9uID0gbnAuc29ydChhcnIgKyBzaWduKQogICAgICAgIGlvbiA9IGlvbltpb24gPiAwXQogICAgICAgIGlmIG5vdCBsZW4oaW9uKToKICAgICAgICAgICAgY29udGludWUKICAgICAgICBoaXQgPSBfZmxhZ3MoaW9uLCBteiwgcHBtKQogICAgICAgIGV4cGwgPSBmbG9hdChpdFtoaXRdLnN1bSgpIC8gdG90KSBpZiBoaXQuYW55KCkgZWxzZSAwLjAKICAgICAgICBmcmFjID0gZmxvYXQoaGl0Lm1lYW4oKSkKICAgICAgICBleC5hcHBlbmQoZXhwbCk7IGZyLmFwcGVuZChmcmFjKTsgbm0uYXBwZW5kKGZsb2F0KGhpdC5zdW0oKSkpCiAgICAgICAgY2IuYXBwZW5kKDAuNyAqIGV4cGwgKyAwLjMgKiBmcmFjKQogICAgICAgIGlmIHBhaXJzIGFuZCBoaXQuYW55KCk6CiAgICAgICAgICAgIGNvbXAgPSAwOyBzZWVuID0gMAogICAgICAgICAgICBmb3IgYSwgYiBpbiBwYWlyczoKICAgICAgICAgICAgICAgIGZvciB4LCB5IGluICgoYSwgYiksIChiLCBhKSk6CiAgICAgICAgICAgICAgICAgICAgaWYgX2ZsYWdzKG5wLnNvcnQobnAuYXJyYXkoW3ggKyBzaWduXSkpLCBteiwgcHBtKS5hbnkoKToKICAgICAgICAgICAgICAgICAgICAgICAgc2VlbiArPSAxCiAgICAgICAgICAgICAgICAgICAgICAgIGlmIF9mbGFncyhucC5zb3J0KG5wLmFycmF5KFt5ICsgc2lnbl0pKSwgbXosIHBwbSkuYW55KCk6CiAgICAgICAgICAgICAgICAgICAgICAgICAgICBjb21wICs9IDEKICAgICAgICAgICAgY3AuYXBwZW5kKGNvbXAgLyBzZWVuIGlmIHNlZW4gZWxzZSAwLjApCiAgICAgICAgZWxzZToKICAgICAgICAgICAgY3AuYXBwZW5kKDAuMCkKICAgICAgICBwcmVjID0gc3BbInByZWMiXSArIHNpZ24KICAgICAgICBsb3NzZXMgPSBucC5zb3J0KHByZWMgLSBteikKICAgICAgICBsaGl0ID0gX2ZsYWdzKG5wLnNvcnQoYXJyKSwgbG9zc2VzLCBwcG0gKiAxMCkKICAgICAgICBscy5hcHBlbmQoZmxvYXQoaXRbbGhpdF0uc3VtKCkgLyB0b3QpIGlmIGxoaXQuYW55KCkgZWxzZSAwLjApCiAgICBpZiBleDoKICAgICAgICBvdXQudXBkYXRlKGZfZXhwbF9tYXg9bWF4KGV4KSwgZl9leHBsX21lYW49ZmxvYXQobnAubWVhbihleCkpLAogICAgICAgICAgICAgICAgICAgZl9mcmFjX21heD1tYXgoZnIpLCBmX2ZyYWNfbWVhbj1mbG9hdChucC5tZWFuKGZyKSksCiAgICAgICAgICAgICAgICAgICBmX25tYXRjaF9tYXg9bWF4KG5tKSwgZl9jb21iX21heD1tYXgoY2IpLCBmX2NvbWJfbWVhbj1mbG9hdChucC5tZWFuKGNiKSksCiAgICAgICAgICAgICAgICAgICBmX2NvbXBfbWF4PW1heChjcCksIGZfY29tcF9tZWFuPWZsb2F0KG5wLm1lYW4oY3ApKSwKICAgICAgICAgICAgICAgICAgIGZfbG9zc19tYXg9bWF4KGxzKSwgZl9sb3NzX21lYW49ZmxvYXQobnAubWVhbihscykpKQogICAgcmV0dXJuIG91dAo="

nb = {
    "cells": [
        md("# CASMI26 — bộ chấm ĐỒNG PHÂN bằng GNN + transformer đỉnh phổ\n\n"
           "Huấn luyện trên phổ timsTOF của chính cuộc thi. Cổng đăng ký trước: top-1 trên "
           "248 ca >= 0,30 VÀ > f_comb 0,263 VÀ > GLACIER. Dưới mức đó: đóng.\n"),
        code(SETUP),
        code(HOLD_CELL + "\n"
             "import base64\n"
             "RR_SRC = base64.b64decode('__RRB64__').decode('utf-8')\n"
             "open('/kaggle/working/rr_features_runtime.py','w',encoding='utf-8').write(RR_SRC)\n"
             "sys.path.insert(0,'/kaggle/working')\n"
             "import rr_features_runtime as RR\n"
             "print('rr_features_runtime', len(RR_SRC), flush=True)\n"
             .replace("__RRB64__", __RRB64__)),
        code(EVAL_CELL),
        code(DATA),
        code(TRAIN),
        code(EVAL),
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.12"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

meta = {
    "id": KID, "title": KID.split("/")[-1].replace("-", " "), "code_file": "notebook.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
    "dataset_sources": ["ahmedberatozer/casmi26-v2-pool", "ahmedberatozer/casmi26-pubchem-tier",
                        "metric/rdkit-2026-3-3-wheel"],
    "kernel_sources": [],
    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    "model_sources": [], "docker_image": IMG, "machine_shape": "NvidiaTeslaT4",
}
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", OUT, "| NQ", NQ, "NC", NC, "| train_s", TRAIN_S)
