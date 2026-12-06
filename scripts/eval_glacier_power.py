"""GLACIER có phân biệt được đáp án với ứng viên sai không?

Đo trên output thật của lượt chạy holdout: với mỗi phân tử, lấy danh sách ứng viên
cuối (25) và điểm GLACIER của từng ứng viên, rồi so:
  * ai đang đứng hạng 1 (theo pipeline) — có phải đáp án không?
  * ai có điểm GLACIER cao nhất — có phải đáp án không?
  * nếu hạng 1 sai, GLACIER có xếp đáp án lên cao hơn không (tức là tăng trọng số
    GL_LAM có cứu được không)?
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
import pandas as pd
sys.path.insert(0, "scripts")
from score_holdout import metric_key

gl = json.load(open("/tmp/hop3/gl_work/gl_out.json"))
sub = pd.read_csv("/tmp/hop3/submission.csv", dtype=str, keep_default_na=False)
truth = pd.read_csv("holdout/truth.csv")
want = dict(zip(truth.molecule_id, truth.inchikey14))
grp = dict(zip(truth.molecule_id, truth.group))

rows = []
for r in sub.itertuples(index=False):
    mid = r.molecule_id
    w = want.get(mid)
    toks = [t for t in str(r.smiles).split(";") if t]
    keys = [metric_key(t) for t in toks]
    rank = next((i for i, k in enumerate(keys, 1) if k == w), None)
    g = gl.get(mid) or {}
    gls = {}
    for t, k in zip(toks, keys):
        if t in g:                                   # gl_out.json khoá theo SMILES
            gls[k] = max(gls.get(k, -1e9), g[t])     # gộp đồng danh: lấy max
    gls = {k: v for k, v in gls.items() if v is not None and v == v}
    gl_rank = None
    if w in gls:
        gl_rank = 1 + sum(1 for k, v in gls.items() if v > gls[w])
    rows.append(dict(mid=mid, grp=grp.get(mid, "?"), rank=rank, n_gl=len(gls),
                     gl_rank=gl_rank, gl_cover=bool(gls)))
df = pd.DataFrame(rows)

print(f"{'nhóm':6s} {'n':>4s} {'hạng1=đáp án':>13s} {'GL-argmax=đáp án':>17s} {'GL phủ':>8s}")
for g, s in df.groupby("grp"):
    covered = s[s.gl_cover]
    top1 = (s["rank"] == 1).mean()
    if len(covered):
        argmax = ((covered.gl_rank == 1)).mean()
        glcov = f"{len(covered)}/{len(s)}"
    else:
        argmax = float("nan"); glcov = "0"
    print(f"{g:6s} {len(s):4d} {top1:12.1%} {argmax:16.1%} {glcov:>8s}")
allc = df[df.gl_cover]
print(f"{'ALL':6s} {len(df):4d} {(df['rank']==1).mean():12.1%} {(allc.gl_rank==1).mean():16.1%} {len(allc)}/{len(df)}")

print("\n--- Những phân tử hạng 1 SAI: GLACIER có xếp đáp án lên hơn hạng 1 không? ---")
for g, s in df.groupby("grp"):
    bad = s[(s["rank"].notna()) & (s["rank"] > 1)]
    if not len(bad):
        print(f"  {g}: không có"); continue
    blind = bad[~bad.gl_cover]
    covered = bad[bad.gl_cover]
    better = (covered.gl_rank < covered["rank"]).sum() if len(covered) else 0
    same = (covered.gl_rank == covered["rank"]).sum() if len(covered) else 0
    worse = (covered.gl_rank > covered["rank"]).sum() if len(covered) else 0
    print(f"  {g}: sai hạng1 n={len(bad)} | GLACIER mù: {len(blind)} | có điểm: {len(covered)}"
          f" → GLACIER xếp đáp án CAO hơn: {better}, ngang: {same}, THẤP hơn: {worse}")

print("\n--- Phân tử hạng 1 sai mà GLACIER mù (không có [M+H]+?) — đây là chỗ mở rộng phủ có ích ---")
for g, s in df.groupby("grp"):
    blind = s[(s["rank"].notna()) & (s["rank"] > 1) & (~s.gl_cover)]
    print(f"  {g}: {len(blind)} phân tử, trong đó đáp án vắng khỏi danh sách 25: "
          f"{int(blind['rank'].isna().sum())}, hạng trung vị của đáp án: "
          f"{blind['rank'].median() if len(blind) else '-'}")
