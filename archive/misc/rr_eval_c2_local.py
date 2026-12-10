"""Đo reranker cùng-công-thức trên tập Class-2 THẬT (248 cấu trúc MassBank trong PubChem).

Vì sao chạy local được: không cần dữ liệu cuộc thi — phổ truy vấn nằm trong
`artifacts/validation_external.parquet`, danh sách 25 ứng viên nằm trong
`artifacts/c2proxy_out/submission.csv`, bể và bộ đặc trưng đều có sẵn trên máy.

Vì sao đáng đo lại: reranker đã thua pipeline trên holdout (MRR 0,830 → 0,333), nhưng đó là
vùng pipeline đúng hạng 1 tới 58%. Trên Class-2 thật pipeline chỉ đúng 34,3%, và 47/248 ca
có đáp án ở hạng 2–3 — đây mới là chỗ một mô hình cấu trúc có thể chen vào.

Dùng:
    uv run python -I scripts/rr_eval_c2_local.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK = os.path.join(ROOT, "kaggle", "rrpack")
sys.path.insert(0, PACK)

import lightgbm as lgb  # noqa: E402
import rr_features_runtime as F  # noqa: E402

SUB = os.path.join(ROOT, "artifacts", "c2proxy_out", "submission.csv")
VAL = os.path.join(ROOT, "artifacts", "validation_external.parquet")
PCROWS = os.path.join(ROOT, "artifacts", "pubchem_cov", "pubchem_coverage_rows.csv")
POOL = os.path.join(ROOT, "artifacts", "poolprobe", "pool_meta.parquet")
PPM = 10.0

cfg = open(os.path.join(PACK, "config.json")).read()
import json

cfg = json.loads(cfg)
feats = list(cfg["features"])
ppm = float(cfg.get("ppm", 10.0))
model = lgb.Booster(model_file=os.path.join(PACK, "model.txt"))

# ---- dựng lại đúng thứ tự c2pXXX của kernel ----
_pc = pd.read_csv(PCROWS)
_pc["found"] = _pc.found.astype(str).str.lower().isin(("true", "1"))
d = pd.read_parquet(VAL).drop_duplicates("key14")
d = d[
    d.key14.astype(str).isin(set(_pc.loc[_pc.found, "key14"].astype(str)))
].reset_index(drop=True)
d["mid"] = [f"c2p{i:03d}" for i in range(len(d))]
truth = dict(zip(d.mid, d.key14.astype(str)))

pool = pd.read_parquet(POOL, columns=["key", "smiles"]).dropna(subset=["smiles"])
k2smi = dict(zip(pool.key.astype(str), pool.smiles.astype(str)))

sub = pd.read_csv(SUB, dtype=str, keep_default_na=False)
lists = {
    str(r.molecule_id): [x for x in str(r.smiles).split(";") if x]
    for r in sub.itertuples()
}


def sqrt_norm(it):
    w = np.sqrt(np.clip(np.asarray(it, float), 0.0, None))
    s = w.sum()
    return w / s if s > 0 else w


spec_of = {}
for r in d.itertuples(index=False):
    spec_of.setdefault(r.mid, []).append(
        dict(
            mz=np.asarray(r.ms2_mzs, float),
            it=sqrt_norm(r.ms2_it),
            prec=float(r.precursor_mz),
            adduct=str(r.adduct),
            mode=1 if int(r.ion_mode) > 0 else -1,
        )
    )


def k14(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        v = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return v[:14] if v else None


def canon(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m is not None else None


GRP = []


def apply_rr(toks, spectra, gk):
    keys = [canon(x) for x in toks]
    forms = []
    for x in toks:
        try:
            m = Chem.MolFromSmiles(str(x))
            forms.append(F.CalcMolFormula(m) if m is not None else None)
        except Exception:
            forms.append(None)
    groups = {}
    for j, (kk, ff) in enumerate(zip(keys, forms)):
        if kk is None or ff is None:
            continue
        groups.setdefault(ff, []).append(j)
    order = {j: j for j in range(len(toks))}
    moved = 0
    for ff, idx in groups.items():
        if len(idx) < 2:
            continue
        X = []
        for j in idx:
            inf = F.frag_info(toks[j])
            if inf is None:
                X.append(None)
                continue
            masses, _m, _nf, _nr, pairs = inf
            fe = F.features_for(masses, pairs, spectra, ppm=ppm)
            fe["f_nring"] = float(_nr)
            fe["f_log_nsp"] = 0.0
            X.append(fe)
        ok = [(j, x) for j, x in zip(idx, X) if x is not None]
        if len(ok) < 2:
            continue
        mat = pd.DataFrame([x for _, x in ok])[feats]
        sc = model.predict(mat)
        slots = sorted(j for j, _ in ok)
        ranked = [j for j, _ in sorted(zip(slots, sc.tolist()), key=lambda t: -t[1])]
        GRP.append(
            dict(
                size=len(idx),
                rr_top=int(k14(toks[ranked[0]]) == gk),
                pipe_top=int(k14(toks[idx[0]]) == gk),
            )
        )
        for slot, src in zip(slots, ranked):
            if slot != src:
                moved += 1
            order[slot] = src
    if moved == 0:
        return toks, False
    new = [toks[order[j]] for j in range(len(toks))]
    seen, out = [], []
    for x in new:
        kk = canon(x)
        if kk and kk in seen:
            continue
        if kk:
            seen.append(kk)
        out.append(x)
    if len(out) < len(toks):
        for x in toks:
            if x not in out:
                out.append(x)
    return out, (out[:1] != toks[:1])


t0 = time.time()
rows = []
for mid, gk in truth.items():
    toks = lists.get(mid, [])
    if len(toks) < 2:
        continue
    rk_b = next((j + 1 for j, x in enumerate(toks) if k14(x) == gk), None)
    sp = spec_of.get(mid)
    if not sp:
        continue
    new, top1_ch = apply_rr(toks, sp, gk)
    rk_a = next((j + 1 for j, x in enumerate(new) if k14(x) == gk), None)
    rows.append(
        dict(mid=mid, rank_before=rk_b, rank_after=rk_a, top1_changed=int(top1_ch))
    )

df = pd.DataFrame(rows)


def summ(v):
    v = pd.Series(v).fillna(99).values
    return dict(
        n=int(len(v)),
        recall25=round(float((v < 99).mean()), 3),
        top1=round(float((v == 1).mean()), 3),
        mrr=round(float((1.0 / v).mean()), 4),
    )


rep = dict(
    before=summ(df.rank_before),
    after=summ(df.rank_after),
    changed_top1=int(df.top1_changed.sum()),
    seconds=round(time.time() - t0, 1),
)
if GRP:
    gf = pd.DataFrame(GRP)
    gf["b"] = pd.cut(gf["size"], [1, 2, 3, 5, 100], labels=["2", "3", "4-5", "6+"])
    rep["groups"] = {
        str(b): dict(
            n=int(len(x)),
            rr_top1=round(float(x.rr_top.mean()), 3),
            pipe_top1=round(float(x.pipe_top.mean()), 3),
        )
        for b, x in gf.groupby("b", observed=True)
    }

print(json.dumps(rep, indent=1, ensure_ascii=False))
df.to_csv(os.path.join(ROOT, "artifacts", "rr_c2_local.csv"), index=False)
assert sum(g["pipe_top"] for g in GRP) > 0 or not GRP, (
    "pipe_top toàn 0 — phép so nhãn hỏng"
)
