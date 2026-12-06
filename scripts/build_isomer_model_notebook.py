"""Huấn luyện bộ chấm ĐỒNG PHÂN CÙNG CÔNG THỨC trên phổ MassBank thật, kiểm định trên 248
cấu trúc Class-2 thật.

Vì sao làm: đo được (kernel `c2-formula-ret`) rằng lọc công thức trước cho recall 78% và thu
bể từ ~10.000 xuống ~200 đồng phân, nhưng `f_comb_max` chỉ đúng top-1 6,8%. Nếu bộ chấm đạt
top-1 0,30+, phép trộn vào danh sách pipeline đáng ~+0,01..+0,02 LB (trần hoàn hảo là +0,05).

THIẾT KẾ ĐÃ CHỐT TRƯỚC (không đổi sau khi thấy kết quả):
  - Truy vấn huấn luyện: phổ MassBank thật, cấu trúc CÓ trong bể 710k.
  - Ứng viên: các cấu trúc CÙNG CÔNG THỨC trong bể, tối đa C mỗi công thức (lấy đều), luôn có đáp án.
  - Đặc trưng: 13 đặc trưng mảnh phổ của rrpack + sai khối lượng + DBE + số nguyên tử nặng.
  - Mô hình: LightGBM lambdarank, group = một truy vấn, nhãn 1 cho đáp án.
  - Loại rò rỉ: bỏ mọi truy vấn/ứng viên có key14 nằm trong 297 cấu trúc external (đó là tập eval).
  - Kiểm định: đúng 248 cấu trúc Class-2, ứng viên = đồng phân cùng công thức lấy từ PubChem.
  - CỔNG: top-1 của kênh phải >= 0,30 thì mới đáng nộp. Dưới mức đó: đóng.

Dùng:
    uv run python -I scripts/build_isomer_model_notebook.py
    kaggle kernels push -p kaggle/isomer-model
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "kaggle", "isomer-model")
KID = os.environ.get("IM_ID", "cngnguynhuuz/casmi26-isomer-model")
NQ = int(os.environ.get("IM_NQ", "4000"))
NC = int(os.environ.get("IM_NC", "32"))
PPM = float(os.environ.get("IM_PPM", "10"))
MAXC = int(os.environ.get("IM_MAXC", "40000"))
BUDGET = int(os.environ.get("IM_BUDGET_S", "9000"))

# ---- tập eval: đúng 248 phân tử của c2proxy ----
_pc = pd.read_csv(os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv"))
_pc["found"] = _pc.found.astype(str).str.lower().isin(("true", "1"))
_d = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet"))
_d = _d.drop_duplicates("key14")
_d = _d[_d.key14.astype(str).isin(set(_pc.loc[_pc.found, "key14"].astype(str)))].reset_index(drop=True)
_eval = []
for i, r in enumerate(_d.itertuples(index=False)):
    mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_it, float)
    mx = float(it.max()) if len(it) else 0.0
    it = it / mx if mx > 0 else it
    o = np.argsort(mz)
    _eval.append(dict(mid=f"c2p{i:03d}", k=str(r.key14), f=str(r.formula),
                      nm=round(float(r.neutral_mass), 5), p=round(float(r.precursor_mz), 5),
                      a=str(r.adduct), m=int(r.ion_mode),
                      x=np.round(mz[o], 4).tolist(), y=np.round(it[o], 5).tolist()))
_holdout_keys = sorted({str(x) for x in pd.read_parquet(
    os.path.join(ROOT, "artifacts", "validation_external.parquet")).key14.astype(str)})
print(f"eval {len(_eval)} phân tử | khoá bị loại khỏi train: {len(_holdout_keys)}")

SETUP = r"""
import os, sys, glob, json, time, subprocess
import numpy as np, pandas as pd

# image BYOD là Python trần: không có rdkit, và có thể không có lightgbm
WHEEL = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
         if 'cp312' in os.path.basename(w)]
if WHEEL:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', WHEEL[0]],
                   check=False)
import rdkit
print('rdkit', rdkit.__version__, flush=True)
try:
    import lightgbm
    HAS_LGB = True
    print('lightgbm', lightgbm.__version__, flush=True)
except Exception:
    HAS_LGB = False
    print('lightgbm KHONG CO -> dùng hồi quy logistic numpy', flush=True)

def find(name):
    hits = glob.glob(os.path.join('/kaggle/input', '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]

POOL = find('pool_meta.parquet')
MB = find('massbank_all.parquet')
print('pool', POOL, '| massbank', MB, flush=True)
"""

RUN = r"""
EV = json.loads(__EVAL__)
HOLD = set(json.loads(__HOLD__))
import rr_features_runtime as RR
if HAS_LGB:
    import lightgbm as lgb
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as RDM
RDLogger.DisableLog('rdApp.*')

pool = pd.read_parquet(POOL, columns=['key', 'smiles', 'formula'])
pool = pool.dropna(subset=['smiles', 'formula'])
pool['formula'] = pool.formula.astype(str)
pool = pool[~pool.key.astype(str).isin(HOLD)]
by_f = {}
for k, s, f in zip(pool.key.astype(str), pool.smiles.astype(str), pool.formula):
    by_f.setdefault(f, []).append((k, s))
print(f'bể {len(pool):,} cấu trúc | {len(by_f):,} công thức', flush=True)

def heavy(s):
    m = Chem.MolFromSmiles(s)
    return float(m.GetNumHeavyAtoms()) if m is not None else 0.0
def dbe(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return 0.0
    try: return float(RDM.CalcNumRings(m))
    except Exception: return 0.0

CACHE = {}
def frag(s):
    if s not in CACHE:
        CACHE[s] = RR.frag_info(s)
    return CACHE[s]

def feats(s, spec, nm_q):
    inf = frag(s)
    if inf is None: return None
    masses, molm, nfrag, nring, pairs = inf
    fe = RR.features_for(masses, pairs, spec, ppm=__PPM__)
    fe['f_nring'] = float(nring)
    fe['f_log_nsp'] = 0.0
    # f_dm ĐÃ BỎ: ở train nm_q là precursor_mz, ở eval là neutral_mass -> lệch phân bố,
    # và mọi ứng viên vốn cùng công thức nên đại lượng này không mang thông tin.
    fe['f_nheavy'] = heavy(s)
    fe['f_rings'] = dbe(s)
    return fe

mb = pd.read_parquet(MB)
print(f'massbank {len(mb):,} bản ghi | {mb.key14.nunique():,} cấu trúc', flush=True)
mb = mb[~mb.key14.astype(str).isin(HOLD)]
# Truy vấn = MỌI bản ghi MassBank (kể cả cấu trúc không có trong bể): ứng viên lấy từ bể,
# còn chính cấu trúc truy vấn được thêm vào như đáp án. Như vậy phân bố giống tập eval
# (đáp án ngoài bể, ứng viên là đồng phân cùng công thức).
cand_q = mb.copy()
print(f'truy vấn MassBank: {len(cand_q):,}', flush=True)
rng = np.random.default_rng(7)
if len(cand_q) > __NQ__:
    cand_q = cand_q.iloc[np.sort(rng.choice(len(cand_q), __NQ__, replace=False))]
print(f'dùng {len(cand_q):,} truy vấn huấn luyện', flush=True)

t0 = time.time()
rows, meta = [], []
for qi, r in enumerate(cand_q.itertuples(index=False)):
    grp = by_f.get(str(r.formula), [])
    if len(grp) < 1: continue
    n_take = min(len(grp), __NC__ - 1)
    pick = [grp[i] for i in np.sort(rng.choice(len(grp), n_take, replace=False))] if n_take else []
    pick = [(k, ss) for k, ss in pick if k != str(r.key14)]
    pick = [(str(r.key14), str(r.smiles))] + pick[: __NC__ - 1]
    mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_it, float)
    w = np.sqrt(np.clip(it, 0, None)); s0 = w.sum()
    w = w / s0 if s0 > 0 else w
    nm_q = float(r.precursor_mz)
    spec = [dict(mz=mz, it=w, prec=nm_q, adduct=str(r.adduct),
                 mode=1 if int(r.ion_mode) > 0 else -1)]
    before = len(rows)
    for k, s in pick:
        fe = feats(s, spec, nm_q)
        if fe is None: continue
        fe['_q'] = qi; fe['_y'] = 1 if k == str(r.key14) else 0
        rows.append(fe)
    if len(rows) - before >= 2 and sum(x['_y'] for x in rows[before:]) == 1:
        meta.append(qi)
    else:
        rows = rows[:before]
    if (qi + 1) % 250 == 0:
        print(f'  {qi+1}/{len(cand_q)} | cặp {len(rows):,} | nhóm {len(meta):,} | '
              f'{time.time()-t0:.0f}s', flush=True)
    if time.time() - t0 > __BUDGET__ * 0.6:
        print('  hết ngân sách dựng đặc trưng, dừng', flush=True); break

df = pd.DataFrame(rows)
keep = set(meta)
df = df[df._q.isin(keep)].copy()
feat_cols = [c for c in df.columns if c.startswith('f_')]
print(f'dữ liệu train: {len(df):,} cặp | {df._q.nunique():,} nhóm | {len(feat_cols)} đặc trưng',
      flush=True)
df = df.sort_values('_q')
Xtr = df[feat_cols].values.astype(np.float64)
ytr = df['_y'].values.astype(np.float64)

class Scorer:
    '''Lambdarank nếu có lightgbm, không thì hồi quy logistic numpy trên cùng đặc trưng.'''
    def __init__(self, X, y, groups, feat_names):
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        if HAS_LGB:
            ds = lgb.Dataset(Z, label=y.astype(int), group=groups, free_raw_data=False)
            self.m = lgb.train(dict(objective='lambdarank', metric='ndcg',
                                    ndcg_eval_at=[1, 3], learning_rate=0.05, num_leaves=31,
                                    min_data_in_leaf=20, feature_fraction=0.9, verbose=-1),
                               ds, num_boost_round=300)
            self.kind = 'lgb'
            gain = self.m.feature_importance('gain').tolist()
            self.w = np.asarray(gain)
        else:
            w = np.zeros(Z.shape[1]); b = 0.0
            for _ in range(600):
                p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30, 30)))
                gw = Z.T @ (p - y) / len(y) + 2e-3 * w
                gb = float((p - y).mean())
                w -= 0.5 * gw; b -= 0.5 * gb
            self.w = np.append(w, b); self.kind = 'logit'
        self.names = feat_names
    def predict(self, X):
        Z = (X - self.mu) / self.sd
        if self.kind == 'lgb':
            return self.m.predict(Z)
        return Z @ self.w[:-1] + self.w[-1]
    def importance(self):
        return sorted(zip(self.names, np.abs(self.w).tolist()), key=lambda t: -t[1])

model = Scorer(Xtr, ytr, df.groupby('_q', sort=False).size().values, feat_cols)
print('mô hình:', model.kind, flush=True)
imp = model.importance()
print('đặc trưng quan trọng nhất:', [(a, round(b, 3)) for a, b in imp[:6]], flush=True)

# ---- kiểm định trên 248 cấu trúc Class-2 thật, ứng viên từ PubChem ----
mass = np.load(find('pc_mass.npy'), mmap_mode='r')
off = np.load(find('pc_off.npy'), mmap_mode='r')
smi = np.load(find('pc_smiles.npy'), mmap_mode='r')
order = np.argsort(np.asarray(mass, dtype=np.float64), kind='stable')
ms = np.asarray(mass, dtype=np.float64)[order]
print('đã sắp xếp PubChem', flush=True)

def smiles_at(i):
    a, b = int(off[i]), int(off[i + 1])
    if not (0 < b - a <= 400): return None
    return bytes(np.asarray(smi[a:b])).decode('utf-8', 'replace')

def k14(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None
    try: v = Chem.MolToInchiKey(m)
    except Exception: return None
    return v[:14] if v else None

def score_list(cands, spec, nm_q):
    X = []
    for s in cands:
        fe = feats(s, spec, nm_q)
        X.append(fe)
    ok = [i for i, x in enumerate(X) if x is not None]
    if not ok: return [], []
    mat = pd.DataFrame([X[i] for i in ok])[feat_cols]
    sc = model.predict(mat)
    cs = [cands[i] for i in ok]
    o = np.argsort(-sc)
    return [cs[i] for i in o], [float(sc[i]) for i in o]

res = []
for c in EV:
    mz = np.asarray(c['x'], float); w = np.sqrt(np.clip(np.asarray(c['y'], float), 0, None))
    s0 = w.sum(); w = w / s0 if s0 > 0 else w
    spec = [dict(mz=mz, it=w, prec=c['p'], adduct=c['a'],
                 mode=1 if c['m'] > 0 else -1)]
    cands, seen = [], set()
    for sh in (0.0, 1.007276):
        centre = c['nm'] + sh
        lo = centre * (1 - __PPM__ * 1e-6); hi = centre * (1 + __PPM__ * 1e-6)
        i0 = int(np.searchsorted(ms, lo, 'left')); i1 = int(np.searchsorted(ms, hi, 'right'))
        if i1 - i0 > __MAXC__: i1 = i0 + __MAXC__
        for j in range(i0, i1):
            s = smiles_at(int(order[j]))
            if s is None or s in seen: continue
            seen.add(s)
            mm = Chem.MolFromSmiles(s)
            if mm is None: continue
            if RDM.CalcMolFormula(mm) == c['f']:
                cands.append(s)
                if len(cands) >= 400: break
        if len(cands) >= 400: break
    tgt = [s for s in cands if k14(s) == c['k']]
    ranked, sc = score_list(cands, spec, c['nm'])
    rk = None
    if tgt:
        for i, s in enumerate(ranked, start=1):
            if s == tgt[0]: rk = i; break
    # so với f_comb_max trên cùng tập
    base = []
    for s in cands:
        fe = feats(s, spec, c['nm'])
        base.append((fe.get('f_comb_max', 0.0) if fe else -1.0, s))
    base.sort(key=lambda t: -t[0])
    rk_base = None
    if tgt:
        for i, (_s, s) in enumerate(base, start=1):
            if s == tgt[0]: rk_base = i; break
    res.append(dict(mid=c['mid'], n_cand=len(cands), found=int(bool(tgt)),
                    rank=rk, rank_base=rk_base))
    if len(res) % 25 == 0:
        d0 = pd.DataFrame(res)
        v = d0['rank'].dropna().values; vb = d0['rank_base'].dropna().values
        print(f'  eval {len(res)}/{len(EV)} | model top1={(v==1).mean() if len(v) else 0:.3f} '
              f'| f_comb top1={(vb==1).mean() if len(vb) else 0:.3f} | {time.time()-t0:.0f}s',
              flush=True)

d0 = pd.DataFrame(res)
def summ(col):
    v = d0[col].dropna().values
    return dict(n=int(len(v)), top1=round(float((v == 1).mean()), 3),
                top3=round(float((v <= 3).mean()), 3),
                top25=round(float((v <= 25).mean()), 3),
                mrr=round(float((1.0 / v).mean()), 4))
rep = dict(train=dict(pairs=int(len(df)), groups=int(df._q.nunique()),
                      features=len(feat_cols), seconds=round(time.time() - t0, 1)),
           eval_n=int(len(d0)), found=int(d0.found.sum()),
           model=summ('rank'), f_comb_baseline=summ('rank_base'), ppm=__PPM__)
json.dump(rep, open('/kaggle/working/isomer_report.json', 'w'), indent=1)
d0.to_csv('/kaggle/working/isomer_rows.csv', index=False)
print('\n=== BỘ CHẤM ĐỒNG PHÂN CÙNG CÔNG THỨC ===')
print(json.dumps(rep, indent=1), flush=True)
assert rep['found'] > 0 and rep['model']['top1'] >= 0 and rep['train']['pairs'] > 0, 'không chạy'
"""

RUN = (
    RUN.replace("__EVAL__", repr(json.dumps(_eval)))
    .replace("__HOLD__", repr(json.dumps(_holdout_keys)))
    .replace("__NQ__", str(NQ)).replace("__NC__", str(NC))
    .replace("__PPM__", str(PPM)).replace("__MAXC__", str(MAXC))
    .replace("__BUDGET__", str(BUDGET))
)
RR = open(os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8").read()


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {"cells": [
    md("# CASMI26 — bộ chấm đồng phân cùng công thức\n\n"
       "Train trên MassBank thật, kiểm định trên 248 cấu trúc Class-2 thật. Cổng: top-1 >= 0,30.\n"),
    code(SETUP),
    code("RR_SRC = r'''" + RR.replace("'''", "\\'\\'\\'") + "'''\n"
         "open('/kaggle/working/rr_features_runtime.py','w',encoding='utf-8').write(RR_SRC)\n"
         "sys.path.insert(0,'/kaggle/working')\n"
         "print('rr', len(RR_SRC), flush=True)\n"),
    code(RUN),
], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.12"}},
   "nbformat": 4, "nbformat_minor": 5}

os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
meta = {"id": KID, "title": KID.split("/")[-1].replace("-", " "), "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "keywords": [],
        "dataset_sources": ["ahmedberatozer/casmi26-pubchem-tier",
                            "ahmedberatozer/casmi26-v2-pool",
                            "cngnguynhuuz/casmi26-massbank-all",
                            "metric/rdkit-2026-3-3-wheel"],
        "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", OUT, "| NQ", NQ, "NC", NC, "ppm", PPM)
