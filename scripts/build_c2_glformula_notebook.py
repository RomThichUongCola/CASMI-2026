"""Đo: GLACIER xếp hạng ứng viên ĐỒNG CÔNG THỨC lấy từ PubChem (ngoài bể pipeline).

Câu hỏi duy nhất kernel này trả lời:
  Trên các ca Class-2 mà pipeline KHÔNG có đáp án trong 25 ứng viên, và kênh công thức
  TÌM THẤY đáp án trong nhóm đồng phân (44 ca, hạng trung vị 32,5/361 theo f_comb) —
  nếu xếp nhóm đó bằng phổ DỰ ĐOÁN (GLACIER) thay vì f_comb, đáp án lên được hạng mấy?

Vì sao đáng một lượt GPU:
  - GLACIER chỉ có tác dụng TRONG nhóm cùng công thức (đo 21/10),
  - nó mạnh nhất khi tín hiệu gốc KHÔNG CHẮC — mà ở đây f_comb đúng hạng 1 chỉ 6,8%,
  - cả sân công khai chỉ chấm GLACIER trên danh sách ứng viên pipeline ĐÃ CÓ.

Cổng đạt: top5 của GL (hoặc blend) >= 0,35 so với nền f_comb 0,205. Không đạt thì đóng hướng.

Dùng:
    uv run python -I scripts/build_c2_glformula_notebook.py
    KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token_289) kaggle kernels push -p kaggle/c2-glformula
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROXY = os.environ.get("CGF_PROXY", "massbank")   # massbank = tập 248 | train = phổ cuộc thi
NTRAIN = int(os.environ.get("CGF_NTRAIN", "120"))
OUT = os.path.join(ROOT, "kaggle", "c2-glformula" if PROXY == "massbank" else "c2-glformula-train")
KID = os.environ.get("CGF_ID", "cngnguynhuuz/casmi26-c2-glformula"
                        if PROXY == "massbank" else "cngnguynhuuz/casmi26-c2-gltrain")
PPM = float(os.environ.get("CGF_PPM", "10"))
MAXC = int(os.environ.get("CGF_MAXC", "40000"))
MAXMATCH = int(os.environ.get("CGF_MAXMATCH", "400"))
GLK = int(os.environ.get("CGF_GLK", "100"))
SCAN_BUDGET = int(os.environ.get("CGF_SCAN_BUDGET_S", "3000"))
GL_BUDGET = int(os.environ.get("CGF_GL_BUDGET_S", "3000"))
IMG = ("gcr.io/kaggle-private-byod/python@sha256:"
       "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")

RR = open(os.path.join(ROOT, "kaggle", "rrpack", "rr_features_runtime.py"), encoding="utf-8").read()

# ---- dựng lại đúng 68 ca "đang mất" của kernel c2-formula-ret ----
_pc = pd.read_csv(os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv"))
_pc["found"] = _pc.found.astype(str).str.lower().isin(("true", "1"))
d = pd.read_parquet(os.path.join(ROOT, "artifacts", "validation_external.parquet"))
d = d.drop_duplicates("key14")
d = d[d.key14.astype(str).isin(set(_pc.loc[_pc.found, "key14"].astype(str)))].reset_index(drop=True)
d["mid"] = [f"c2p{i:03d}" for i in range(len(d))]

_diag = pd.read_csv(os.path.join(ROOT, "artifacts", "c2proxy_diag.csv"))
_miss = dict(zip(_diag.mid.astype(str), ~_diag.in_sub.astype(bool)))

cases = []
for r in d.itertuples(index=False):
    if not _miss.get(r.mid, True):
        continue  # chỉ giữ ca đang mất
    mz = np.asarray(r.ms2_mzs, float)
    it = np.asarray(r.ms2_it, float)
    mx = float(it.max()) if len(it) else 0.0
    it = it / mx if mx > 0 else it
    o = np.argsort(mz)
    cases.append(dict(
        mid=r.mid, k=str(r.key14), f=str(r.formula),
        nm=round(float(r.neutral_mass), 5), p=round(float(r.precursor_mz), 5),
        a=str(r.adduct), m="positive" if int(r.ion_mode) > 0 else "negative",
        x=np.round(mz[o], 4).tolist(), y=np.round(it[o], 5).tolist()))
print(f"{len(cases)} ca đang mất có mặt trong bể PubChem")

SETUP = r"""
import os, sys, glob, json, time, subprocess
import numpy as np, pandas as pd

WHEEL = [w for w in glob.glob('/kaggle/input/**/rdkit*.whl', recursive=True)
         if 'cp312' in os.path.basename(w)]
if WHEEL:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', WHEEL[0]],
                   check=False)
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as RDM
RDLogger.DisableLog('rdApp.*')
print('rdkit', rdkit.__version__, '| python', sys.version.split()[0], flush=True)

def find(name):
    hits = glob.glob(os.path.join('/kaggle/input', '**', name), recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]

def smiles_at(i):
    a, b = int(_off[i]), int(_off[i + 1])
    if not (0 < b - a <= 400):
        return None
    return bytes(np.asarray(_blob[a:b])).decode('utf-8', 'replace')

mass_p = find('pc_mass.npy'); off_p = find('pc_off.npy'); smi_p = find('pc_smiles.npy')
_ms = np.load(mass_p).astype(np.float64)
_order = np.argsort(_ms, kind='stable')
_msorted = _ms[_order]
_off = np.load(off_p).astype(np.int64)
_blob = np.load(smi_p, mmap_mode='r')   # np.load mới bỏ header .npy; memmap thô thì offset lệch
print('pubchem', len(_ms), 'masses |', len(_off) - 1, 'smiles', flush=True)

CASES = json.loads(r'''__CASES_JSON__''')
SHIFTS = [0.0, 1.007276]

def sqrt_norm(v):
    w = np.sqrt(np.clip(np.asarray(v, float), 0.0, None))
    t = w.sum()
    return w / t if t > 0 else w

def k14(s):
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None
"""

SCAN = r"""
t0 = time.time()
kept, stats = [], dict(scanned=0, truth_found=0, budget_hit=0)
for ci, c in enumerate(CASES):
    if time.time() - t0 > __SCAN_BUDGET__:
        stats['budget_hit'] = 1
        break
    spec = [dict(mz=np.asarray(c['x'], float), it=sqrt_norm(c['y']), prec=c['p'],
                 adduct=c['a'], mode=1 if c['m'] == 'positive' else -1)]
    matches, seen, n_scan = [], set(), 0
    for sh in SHIFTS:
        centre = c['nm'] + sh
        i0 = int(np.searchsorted(_msorted, centre * (1 - __PPM__ * 1e-6), 'left'))
        i1 = int(np.searchsorted(_msorted, centre * (1 + __PPM__ * 1e-6), 'right'))
        if i1 - i0 > __MAXC__:
            i1 = i0 + __MAXC__
        for j in range(i0, i1):
            s = smiles_at(int(_order[j]))
            if s is None or s in seen:
                continue
            seen.add(s)
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            try:
                if RDM.CalcMolFormula(m) != c['f']:
                    continue
            except Exception:
                continue
            n_scan += 1
            matches.append(s)
            if len(matches) >= __MAXMATCH__:
                break
        if len(matches) >= __MAXMATCH__:
            break
    stats['scanned'] += 1
    stats['n_scan'] = stats.get('n_scan', 0) + n_scan
    stats['n_match'] = stats.get('n_match', 0) + len(matches)
    if ci == 0:
        print('[diag] ca đầu:', c['mid'], 'k14', c['k'], 'formula', c['f'],
              '| quét', n_scan, '| đồng công thức', len(matches), flush=True)
        print('[diag] 3 smiles giải mã đầu:',
              [smiles_at(int(_order[j])) for j in range(5, 8)], flush=True)
    truth, scored = None, []
    for s in matches:
        if k14(s) == c['k']:
            truth = s
        inf = RR.frag_info(s)
        if inf is None:
            continue
        masses, _mm, _nf, _nr, pairs = inf
        try:
            fe = RR.features_for(masses, pairs, spec, ppm=__PPM__)
        except Exception:
            continue
        scored.append((float(fe.get('f_comb_max', 0.0)), s))
    scored.sort(key=lambda t: -t[0])
    if truth is not None:
        stats['truth_found'] += 1
        top = [s for _sc, s in scored[:__GLK__]]
        if truth not in top:
            top.append(truth)          # đáp án luôn có mặt để đo được hạng của nó
        kept.append(dict(mid=c['mid'], cand=top, truth=truth,
                         fcomb={s: float(v) for v, s in scored},
                         n_match=len(matches), n_scan=n_scan, spec=c))

print('[scan]', stats, 'giữ', len(kept), 'ca |', round(time.time() - t0), 's', flush=True)
rows = []
for x in kept:
    order = [s for s, _ in sorted(x['fcomb'].items(), key=lambda t: -t[1])]
    r = order.index(x['truth']) + 1 if x['truth'] in order else None
    rows.append(dict(mid=x['mid'], n_match=x['n_match'], rank_fcomb=r,
                     n_cand=len(x['cand'])))
pd.DataFrame(rows).to_csv('/kaggle/working/glformula_scan.csv', index=False)
json.dump([dict(mid=x['mid'], cand=x['cand'], truth=x['truth'],
                fcomb={s: float(v) for s, v in x['fcomb'].items()},
                spec=x['spec']) for x in kept],
          open('/kaggle/working/glformula_items.json', 'w'))
print('[scan] ghi xong', flush=True)
"""

GLCELL = r"""
# ---- dựng test.parquet đúng schema cuộc thi cho các ca đang đo ----
ITEMS = json.load(open('/kaggle/working/glformula_items.json'))
assert len(ITEMS) > 0, 'không có ca nào để chấm'
te_rows = []
for x in ITEMS:
    c = x['spec']
    te_rows.append(dict(
        molecule_id=c['mid'], spectrum_id='s' + c['mid'],
        ms2_mzs=np.asarray(c['x'], float),
        ms2_normalized_intensities=np.asarray(c['y'], float),
        base_peak_intensity=1.0, adduct=c['a'], ionization_mode=c['m'],
        instrument_type='', precursor_mz=float(c['p']),
        collision_energy_orig=np.nan, collision_energy_ev=np.nan,
        collision_energy_orig_units=''))
te = pd.DataFrame(te_rows)
te.to_parquet('/kaggle/working/test.parquet')
cands = {x['mid']: x['cand'] for x in ITEMS}
print('[gl] molecules', len(cands), 'candidates', sum(len(v) for v in cands.values()), flush=True)

def simulator_rdkit_wheel(pkg):
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename
    compatible = set(sys_tags())
    bundled = sorted(glob.glob(os.path.join(pkg, 'wheels', 'rdkit-2025.3.6-*.whl*')))
    external = sorted(glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True))
    for path in bundled + external:
        name = os.path.basename(path).removesuffix('.ice')
        _, version, _, tags = parse_wheel_filename(name)
        if str(version) == '2025.3.6' and compatible.intersection(tags):
            return path
    raise FileNotFoundError(f'no rdkit 2025.3.6 wheel; candidates: {bundled + external}')

def _claw_preseed_site(pkg, site):
    import glob as _g, os as _o, subprocess as _sp, sys as _sys
    srcs = sorted(_g.glob(_o.path.join(pkg, 'wheels', '*.whl.ice')) +
                  _g.glob(_o.path.join(pkg, 'wheels', '*.whl')))
    keep = [w for w in srcs if not _o.path.basename(w).lower().startswith('rdkit')]
    new = [simulator_rdkit_wheel(pkg)]
    keep = keep + new[:1]
    _o.makedirs(site, exist_ok=True)
    wdir = _o.path.join(site, '.wheels')
    _o.makedirs(wdir, exist_ok=True)
    whl = []
    for w in keep:
        dst = _o.path.join(wdir, _o.path.basename(w).removesuffix('.ice'))
        if not _o.path.exists(dst):
            import shutil as _sh
            _sh.copyfile(w, dst)
        whl.append(dst)
    _sp.run([_sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
             '--target', site] + whl, check=False)
    return site

ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
SITE = '/kaggle/working/ice_site'
_claw_preseed_site(ICE_PKG, SITE)
sys.path.append(ICE_PKG)
import fuse as ice_fuse
sys.path.append(GL_PKG)
import gl_fuse
print('[gl] pkg', GL_PKG, '| site', SITE, flush=True)

items = ice_fuse.build_ice_input(te, cands)
print('[gl] build_ice_input ->', len(items), 'items',
      sum(len(it['cands']) for it in items), 'cands', flush=True)
assert len(items) == len(cands), f'build_ice_input rơi mất ca: {len(items)} != {len(cands)}'

GL_SCORES = {}
try:
    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+'])
                for it in items]
    gl_items = [it for it in gl_items if it['spectra']]
    print('[gl] [M+H]+ only:', len(gl_items), 'of', len(items), flush=True)
    if gl_items:
        GL_SCORES = gl_fuse.run_gl(GL_PKG, gl_items, workdir='/kaggle/working/gl_work',
                                   device='cuda', budget_s=__GL_BUDGET__, site=SITE,
                                   wheels=os.path.join(ICE_PKG, 'wheels'),
                                   extra_args=['--any-rdkit'])
    print('[gl] scored molecules', len(GL_SCORES), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print('[gl] FAILED', repr(e), flush=True)

# ---- chấm hạng ----
def _z(d):
    v = list(d.values())
    if len(v) < 2:
        return {k: 0.0 for k in d}
    mu, sd = float(np.mean(v)), float(np.std(v, ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return {k: 0.0 for k in d}
    return {k: (float(x) - mu) / sd for k, x in d.items()}

rows = []
for x in ITEMS:
    mid, truth = x['mid'], x['truth']
    fc = {s: float(v) for s, v in x['fcomb'].items()}
    gl = {s: float(v) for s, v in (GL_SCORES.get(mid) or {}).items()}
    rec = dict(mid=mid, n_cand=len(x['cand']), has_gl=int(bool(gl)),
               rank_fcomb=None, rank_gl=None)
    o = [s for s, _ in sorted(fc.items(), key=lambda t: -t[1])]
    rec['rank_fcomb'] = o.index(truth) + 1 if truth in o else None
    if gl:
        o = [s for s, _ in sorted(gl.items(), key=lambda t: -t[1])]
        rec['rank_gl'] = o.index(truth) + 1 if truth in o else None
        zf, zg = _z(fc), _z(gl)
        for lam in (0.25, 0.5, 1.0, 2.0):
            comb = {s: zf.get(s, 0.0) + lam * zg.get(s, 0.0) for s in set(fc) | set(gl)}
            o = [s for s, _ in sorted(comb.items(), key=lambda t: -t[1])]
            rec[f'rank_z{lam}'] = o.index(truth) + 1 if truth in o else None
    rows.append(rec)

df = pd.DataFrame(rows)
df.to_csv('/kaggle/working/glformula_rows.csv', index=False)

def summ(x):
    # KHÔNG dropna: ca không xếp được hạng phải tính là TRƯỢT, nếu không mẫu bị lọc
    # về đúng những ca thành công và mọi con số đều bị thổi phồng.
    v = x.fillna(1e6).values
    if not len(v):
        return dict(n=0)
    return dict(n=int(len(v)), n_hit=int((v <= 25).sum()),
                top1=round(float((v == 1).mean()), 3),
                top3=round(float((v <= 3).mean()), 3),
                top5=round(float((v <= 5).mean()), 3),
                top10=round(float((v <= 10).mean()), 3),
                median_rank=float(np.median(v)),
                mrr=round(float(np.mean(1.0 / v)), 4))

out = {c.replace('rank_', ''): summ(df[c]) for c in df.columns if c.startswith('rank_')}
out['_meta'] = dict(n_items=len(df), has_gl=int(df.has_gl.sum()),
                    gl_scored_molecules=len(GL_SCORES))
print(json.dumps(out, indent=1))
json.dump(out, open('/kaggle/working/glformula_summary.json', 'w'), indent=1)
print('[gl] XONG', flush=True)
"""


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


TRAIN_CASES = r"""
def find_comp(name):
    for _p in (f'/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/{name}',
               f'/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/{name}'):
        if os.path.exists(_p):
            return _p
    _h = glob.glob('/kaggle/input/**/' + name, recursive=True)
    if not _h:
        raise FileNotFoundError(name)
    return sorted(_h, key=len)[0]

_tr = pd.read_parquet(find_comp('train.parquet'),
                      columns=['normalized_smiles', 'inchikey14', 'molecular_formula', 'adduct',
                               'precursor_mz', 'ionization_mode', 'num_peaks',
                               'ms2_mzs', 'ms2_normalized_intensities'])
_tr = _tr[(_tr.adduct == '[M+H]+') & _tr.inchikey14.notna()]
_tr = _tr.sort_values('num_peaks', ascending=False).drop_duplicates('inchikey14').head(__NTRAIN__)
CASES = []
for _i, _r in enumerate(_tr.itertuples(index=False)):
    _mz = np.asarray(_r.ms2_mzs, float)
    _it = np.asarray(_r.ms2_normalized_intensities, float)
    _mx = float(_it.max()) if len(_it) else 0.0
    _it = _it / _mx if _mx > 0 else _it
    _o = np.argsort(_mz)
    CASES.append(dict(mid=f'tr{_i:03d}', k=str(_r.inchikey14), f=str(_r.molecular_formula),
                      nm=round(float(_r.precursor_mz) - 1.007276, 5),
                      p=round(float(_r.precursor_mz), 5), a='[M+H]+',
                      m=str(_r.ionization_mode),
                      x=np.round(_mz[_o], 4).tolist(), y=np.round(_it[_o], 5).tolist()))
print('[train] CASES', len(CASES), 'pho timsTOF [M+H]+', flush=True)
assert len(CASES) > 50, 'qua it ca'
"""
if PROXY == "train":
    _MK = "CASES = json.loads(r" + chr(39)*3 + "__CASES_JSON__" + chr(39)*3 + ")"
    SETUP = SETUP.replace(_MK, TRAIN_CASES.replace("__NTRAIN__", str(NTRAIN)))
    print(f"PROXY=train | {NTRAIN} phan tu timsTOF")
else:
    SETUP = SETUP.replace("__CASES_JSON__", json.dumps(cases))
SCAN = (SCAN.replace("__SCAN_BUDGET__", str(SCAN_BUDGET))
        .replace("__PPM__", str(PPM)).replace("__MAXC__", str(MAXC))
        .replace("__MAXMATCH__", str(MAXMATCH)).replace("__GLK__", str(GLK)))
GLCELL = GLCELL.replace("__GL_BUDGET__", str(GL_BUDGET))

nb = {
    "cells": [
        md("# CASMI26 — GLACIER xếp hạng ứng viên đồng công thức lấy từ PubChem\n\n"
           "Một câu hỏi: 44 ca Class-2 đang mất mà kênh công thức tìm thấy đáp án "
           "(hạng trung vị 32,5/361 theo f_comb) — chấm bằng phổ DỰ ĐOÁN thì đáp án lên hạng mấy?\n\n"
           "Cổng đạt: top5 >= 0,35 (nền f_comb 0,205). Không đạt ⇒ đóng hướng, không nộp.\n"),
        code(SETUP),
        code("RR_SRC = r'''" + RR.replace("'''", "\\'\\'\\'") + "'''\n"
             "open('/kaggle/working/rr_features_runtime.py', 'w', encoding='utf-8').write(RR_SRC)\n"
             "sys.path.insert(0, '/kaggle/working')\n"
             "import rr_features_runtime as RR\n"
             "print('rr_features_runtime', len(RR_SRC), flush=True)\n"),
        code(SCAN),
        code(GLCELL),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

os.makedirs(OUT, exist_ok=True)
json.dump(nb, open(os.path.join(OUT, "notebook.ipynb"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

meta = {
    "id": KID,
    "title": KID.split("/")[-1].replace("-", " "),
    "code_file": "notebook.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": [],
    "dataset_sources": [
        "ahmedberatozer/casmi26-pubchem-tier",
        "metric/rdkit-2026-3-3-wheel",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    ],
    "kernel_sources": [],
    "competition_sources": (["enveda-CASMI26-molecule-id-mass-spectra"]
                            if PROXY == "train" else []),
    "model_sources": [],
    "docker_image": IMG,
    "machine_shape": "NvidiaTeslaT4",
}
json.dump(meta, open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print("wrote", OUT, "| GLK", GLK, "| ca", len(cases))
