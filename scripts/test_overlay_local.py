"""Chạy thử overlay ngoài notebook trên output holdout thật — trước khi đẩy lên Kaggle.

Cấp scope giống notebook: PREFUSION_LISTS, ENG, GL_SCORES, ICE_SCORES, metric_identity,
metric_fusion, ALPHA, KRR. Chấm trước/sau bằng metric chính thức.
"""
from __future__ import annotations
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/tmp/fusemod")
from sim_rerank import RUN, metric_fusion, metric_identity
import chem as v4chem

ALPHA, KRR = 0.6, 3.0
RUN_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/hop3")
LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0

tmp = Path(tempfile.mkdtemp())
shutil.copy(RUN_DIR / "submission.csv", tmp / "submission.csv")
truth = pd.read_csv("data/holdout/truth.csv")
want = dict(zip(truth.molecule_id, truth.inchikey14))

def score(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    v = []
    for r in df.itertuples(index=False):
        w = want.get(r.molecule_id)
        toks = [t for t in str(r.smiles).split(";") if t]
        s = 0.0
        for i, t in enumerate(toks, 1):
            ident = metric_identity(t)
            if ident and ident[0] == w:
                s = 1.0 / i; break
        v.append(s)
    return np.array(v)

before = score(tmp / "submission.csv")
scope = dict(
    PREFUSION_LISTS=json.load(open(RUN_DIR / "e004_candidate_inputs.json"))["prefusion"],
    ENG=json.load(open(RUN_DIR / "eng_lists.json")),
    GL_SCORES=json.load(open(RUN_DIR / "gl_work/gl_out.json")),
    ICE_SCORES=json.load(open(RUN_DIR / "ice_work/ice_out.json")),
    metric_identity=metric_identity, metric_fusion=metric_fusion,
    ALPHA=ALPHA, KRR=KRR, os=__import__("os"),
)
src = (Path(__file__).resolve().parents[1] / "kaggle/overlays/global_fwd_rerank.py").read_text()
src = src.replace("LAM = 2.0", f"LAM = {LAM}")
src = src.replace("USE_ICE = False", f"USE_ICE = {str(LAM_ICE_TEST).lower()}" if False else "USE_ICE = False")
import os as _os
_cwd = _os.getcwd()
_os.chdir(tmp)                     # overlay dùng đường dẫn tương đối
try:
    exec(compile(src, "global_fwd_rerank.py", "exec"), scope)
finally:
    _os.chdir(_cwd)
after = score(tmp / "submission.csv")
d = after - before
rng = np.random.default_rng(0)
n = len(d)
boots = d[rng.integers(0, n, size=(5000, n))].mean(axis=1)
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"LAM={LAM}")
print(f"MRR trước {before.mean():.4f} -> sau {after.mean():.4f}")
print(f"hiệu {d.mean():+.4f} [95% CI {lo:+.4f}, {hi:+.4f}] P(>0)={(boots>0).mean():.3f}")
print(f"phân tử đổi điểm: {int((d!=0).sum())} (tăng {int((d>0).sum())}, giảm {int((d<0).sum())})")
shutil.rmtree(tmp)
