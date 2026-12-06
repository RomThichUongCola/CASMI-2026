"""Đo overlay formula diversification NGAY TRÊN output thật của pipeline — offline.

Không cần GPU, không tốn lượt nộp. Đầu vào là output của một lượt chạy holdout:
  submission.csv   danh sách <=25 ứng viên cuối cho 400 phân tử
  gl_work/gl_out.json  điểm GLACIER {molecule_id: {smiles: score}}
  holdout/truth.csv đáp án biết trước

Đo MRR@25 trước và sau khi áp diversification, kèm khoảng tin cậy bootstrap bắt cặp
(cùng resample cho hai chính sách) để phân biệt hiệu thật với nhiễu.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from score_holdout import metric_key  # noqa: E402  (cùng hàm metric với bài chấm)

DIV_START, DIV_CAP, DIV_ZGAP = 7, 5, 0.5


def _forms(smis):
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    out = []
    for s in smis:
        f = ""
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                f = CalcMolFormula(m)
        except Exception:
            f = ""
        out.append(f)
    return out


def diversify(toks, gl, start=DIV_START, cap=DIV_CAP, zgap=DIV_ZGAP):
    n = len(toks)
    if n <= start or not isinstance(gl, dict) or not gl:
        return toks
    forms = _forms(toks)
    byf: dict[str, list[int]] = {}
    for i, f in enumerate(forms):
        byf.setdefault(f, []).append(i)
    uncertain = set()
    for f, idx in byf.items():
        vals = []
        for i in idx:
            v = gl.get(toks[i])
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv:
                vals.append(fv)
        if len(vals) < 2:
            continue
        a = np.asarray(vals, np.float64)
        sd = float(a.std(ddof=1))
        if sd < 1e-12:
            continue
        z = np.sort((a - a.mean()) / sd)
        if float(z[-1] - z[-2]) < zgap:
            uncertain.add(f)
    if not uncertain:
        return toks
    cnt: dict[str, int] = {}
    kept, rest = [], []
    for i in range(n):
        f = forms[i]
        if i >= start and f in uncertain and cnt.get(f, 0) >= cap:
            rest.append(i)
        else:
            kept.append(i)
            cnt[f] = cnt.get(f, 0) + 1
    order = kept + rest
    return [toks[i] for i in order]


def rr_of(order, want):
    """1/rank của đáp án (0 nếu không có trong danh sách)."""
    for i, s in enumerate(order, 1):
        if metric_key(s) == want:
            return 1.0 / i
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/tmp/hop3", help="thư mục output của lượt chạy holdout")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    run = Path(args.run)
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    gl = json.load(open(run / "gl_work" / "gl_out.json"))
    truth = pd.read_csv(args.truth)
    want = {r.molecule_id: metric_key(r.smiles) for r in truth.itertuples()}

    base, after = [], []
    changed_mols = 0
    for r in sub.itertuples(index=False):
        toks = [t for t in str(r.smiles).split(";") if t and t != "CCO"]
        w = want.get(r.molecule_id)
        b = rr_of(toks, w) if w else 0.0
        new = diversify(toks, gl.get(r.molecule_id, {}))
        a = rr_of(new, w) if w else 0.0
        base.append(b)
        after.append(a)
        changed_mols += int(new != toks)

    base, after = np.array(base), np.array(after)
    n = len(base)
    d = after - base
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"phân tử: {n} | có điểm GLACIER: {sum(1 for k in gl if k in want)}")
    print(f"MRR trước : {base.mean():.4f}")
    print(f"MRR sau    : {after.mean():.4f}")
    print(f"hiệu       : {d.mean():+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]  P(hiệu>0) = {(boots>0).mean():.3f}")
    print(f"phân tử đổi danh sách: {changed_mols} | phân tử đổi điểm: {int((d!=0).sum())} "
          f"(tăng {int((d>0).sum())}, giảm {int((d<0).sum())})")


if __name__ == "__main__":
    main()
