"""Chạy thử overlay phá hòa hạng 1↔2 ngoài notebook, trên output holdout thật."""
from __future__ import annotations
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_rerank import RUN, metric_fusion, metric_identity

ALPHA, KRR = 0.6, 3.0
RUN_DIR = Path("/tmp/hop3")
D = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
G = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

tmp = Path(tempfile.mkdtemp())
shutil.copy(RUN_DIR / "submission.csv", tmp / "submission.csv")
truth = pd.read_csv("holdout/truth.csv")
want = dict(zip(truth.molecule_id, truth.inchikey14))
grp = dict(zip(truth.molecule_id, truth.group))

def score(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    v, g = [], []
    for r in df.itertuples(index=False):
        w = want.get(r.molecule_id)
        toks = [t for t in str(r.smiles).split(";") if t]
        s = 0.0
        for i, t in enumerate(toks, 1):
            ident = metric_identity(t)
            if ident and ident[0] == w:
                s = 1.0 / i; break
        v.append(s); g.append(grp.get(r.molecule_id, "?"))
    return np.array(v), np.array(g)

before, gbefore = score(tmp / "submission.csv")
scope = dict(
    PREFUSION_LISTS=json.load(open(RUN_DIR / "e004_candidate_inputs.json"))["prefusion"],
    ENG=json.load(open(RUN_DIR / "eng_lists.json")),
    GL_SCORES=json.load(open(RUN_DIR / "gl_work/gl_out.json")),
    metric_identity=metric_identity, metric_fusion=metric_fusion,
    ALPHA=ALPHA, KRR=KRR, os=__import__("os"),
    GRE_D=D, GRE_G=G,
)
src = (Path(__file__).resolve().parents[1] / "kaggle/overlays/fwd_tiebreak_12.py").read_text()
import os as _os
_cwd = _os.getcwd(); _os.chdir(tmp)
try:
    exec(compile(src, "fwd_tiebreak_12.py", "exec"), scope)
finally:
    _os.chdir(_cwd)
after, gafter = score(tmp / "submission.csv")
d = after - before
rng = np.random.default_rng(0); n = len(d)
boots = d[rng.integers(0, n, size=(5000, n))].mean(axis=1)
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"D={D} G={G}")
print(f"MRR {before.mean():.4f} -> {after.mean():.4f} | hiệu {d.mean():+.4f} "
      f"[{lo:+.4f}, {hi:+.4f}] P(>0)={(boots>0).mean():.3f}")
for g in ("FULL","PART"):
    m = gbefore == g
    print(f"   {g:5s} {before[m].mean():.4f} -> {after[m].mean():.4f}  ({d[m].mean():+.4f})")
print(f"   tăng {int((d>0).sum())} / giảm {int((d<0).sum())} / đổi {int((d!=0).sum())}")
shutil.rmtree(tmp)
