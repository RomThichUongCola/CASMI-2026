"""Áp overlay lên output holdout thật rồi chấm — KHÔNG cần GPU, KHÔNG tốn lượt nộp.

Đầu vào là output của một lượt chạy holdout:
    submission.csv      danh sách <=25 ứng viên cuối (sau overlay E006)
    eng_lists.json      {molecule_id: {smiles: [...], keys: [...]}}  (engine 2)
    pc_lists.json       (kênh PubChem, nếu cần)
    gl_work/gl_out.json điểm GLACIER
    holdout/truth.csv   đáp án

Overlay E2R2 được cài lại ĐÚNG như trong `guhongbin/casmi26-v465-v15-pop015` ô 34
(Apache-2.0, ý tưởng của antriksharya). Mục đích: kiểm chứng rằng phép đo offline
tái lập được hiệu mà LB đo được — nếu đúng, ta có kênh sàng lọc cơ chế MỚI hoàn toàn
miễn phí.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from score_holdout import metric_key  # noqa: E402

PLACEHOLDER = "CCO"


def make_key(identity):
    ph = identity(PLACEHOLDER)

    def key(smiles):
        if not isinstance(smiles, str) or not smiles.strip() or smiles.strip() == PLACEHOLDER:
            return None
        k = identity(smiles)
        return None if k is None or k == ph else k
    return key


def e2r2_row(toks, eng_list, key, limit=25):
    """Bản cài lại nguyên văn logic của v465 ô 34 (chỉ giữ phần cần cho đo)."""
    toks = list(toks)
    if not toks or not isinstance(toks[0], str) or toks[0].strip() in ("", PLACEHOLDER):
        return toks, "skipped"
    if isinstance(eng_list, str):
        eng_list = [eng_list]
    if not eng_list:
        return toks, "no_eng"
    x2 = next((s.strip() for s in eng_list
               if isinstance(s, str) and s.strip() not in ("", PLACEHOLDER)), None)
    kx = key(x2) if x2 is not None and not any(c in x2 for c in ";\r\n") else None
    if kx is None:
        return toks, "invalid_x2"
    keys = [key(t) for t in toks]
    if kx == keys[0]:
        return toks, "same_as_rank1"
    hits = [i for i, k in enumerate(keys) if k == kx]
    if hits and hits[0] == 1:
        return [t for i, t in enumerate(toks) if i == 1 or keys[i] != kx][:limit], "already_rank2"
    rest = [t for t, k in zip(toks, keys) if k != kx]
    return (rest[:1] + [x2] + rest[1:])[:limit], "inserted"


def rr_of(order, want):
    for i, s in enumerate(order, 1):
        if metric_key(s) == want:
            return 1.0 / i
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/tmp/hop3")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--overlay", default="e2r2", choices=["e2r2", "none"])
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    run = Path(args.run)
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    eng = json.load(open(run / "eng_lists.json"))
    truth = pd.read_csv(args.truth)
    want = {r.molecule_id: metric_key(r.smiles) for r in truth.itertuples()}
    key = make_key(metric_key)

    base, after = [], []
    tags: dict[str, int] = {}
    for r in sub.itertuples(index=False):
        toks = [t for t in str(r.smiles).split(";") if t]
        w = want.get(r.molecule_id)
        base.append(rr_of(toks, w) if w else 0.0)
        if args.overlay == "e2r2":
            e = eng.get(r.molecule_id, {})
            new, tag = e2r2_row(toks, e.get("smiles", []), key)
        else:
            new, tag = toks, "none"
        tags[tag] = tags.get(tag, 0) + 1
        after.append(rr_of(new, w) if w else 0.0)

    base, after = np.array(base), np.array(after)
    d = after - base
    n = len(base)
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, n, size=(args.n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"overlay: {args.overlay} | phân tử: {n}")
    print(f"MRR trước : {base.mean():.4f}")
    print(f"MRR sau    : {after.mean():.4f}")
    print(f"hiệu       : {d.mean():+.4f}  [95% CI {lo:+.4f}, {hi:+.4f}]  P(hiệu>0) = {(boots>0).mean():.3f}")
    print(f"phân tử đổi điểm: {int((d!=0).sum())} (tăng {int((d>0).sum())}, giảm {int((d<0).sum())})")
    print("nhãn overlay:", dict(sorted(tags.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
