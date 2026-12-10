"""Chấm `submission.csv` của notebook holdout bằng đáp án biết trước.

Đây là nửa còn lại của phép đo đầu-cuối: notebook chạy trên holdout ở Kaggle, tệp
kết quả tải về, script này tính MRR@25 thật — thứ mà harness cục bộ không đo được
vì phần lớn pipeline cần GPU và dataset đóng gói sẵn.

Quy tắc so khớp theo đúng metric của ban tổ chức: cấu trúc rút về **InChIKey14 sau
khi chuẩn hóa tautomer**. Vì `train.parquet` có thể chứa InChIKey tính theo cách
khác, script tính khóa từ SMILES ở CẢ HAI phía bằng cùng một hàm, để phép so tự
nhất quán với metric chứ không phụ thuộc cột có sẵn.

Dùng:
    uv run python scripts/score_holdout.py --sub /tmp/ho/submission.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ARTIFACTS = Path("artifacts")
HOLDOUT = Path("holdout")
MAX_RANK = 25

_te = rdMolStandardize.TautomerEnumerator()
_cache: dict[str, str | None] = {}


def metric_key(smiles: str) -> str | None:
    """InChIKey14 sau khi chuẩn hóa tautomer — đúng định nghĩa metric."""
    if not isinstance(smiles, str) or not smiles:
        return None
    hit = _cache.get(smiles)
    if hit is not None:
        return hit or None
    key = None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            m = _te.Canonicalize(m)
            k = inchi.MolToInchiKey(m)
            if k:
                key = k[:14]
    except Exception:
        key = None
    _cache[smiles] = key or ""
    return key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="/tmp/ho/submission.csv")
    ap.add_argument("--truth", default=str(HOLDOUT / "truth.csv"))
    ap.add_argument("--out", default="holdout_e2e.csv",
                    help="tên tệp kết quả trong artifacts/ — đặt riêng cho từng "
                         "lần chạy để so sánh bắt cặp về sau")
    args = ap.parse_args()

    truth = pd.read_csv(args.truth)
    sub = pd.read_csv(args.sub, dtype=str, keep_default_na=False)
    print(f"đáp án: {len(truth)} phân tử | nộp: {len(sub)} hàng")

    truth["key"] = [metric_key(s) for s in truth.smiles]
    bad = truth.key.isna().sum()
    if bad:
        print(f"  CẢNH BÁO: {bad} phân tử đáp án không rút được khóa")
    key_of = dict(zip(truth.molecule_id, truth.key))
    grp_of = dict(zip(truth.molecule_id, truth.group))

    rows = []
    for mid, smiles in zip(sub.molecule_id, sub.smiles):
        want = key_of.get(mid)
        cands = [s for s in str(smiles).split(";") if s]
        rank = None
        if want:
            for i, s in enumerate(cands[:MAX_RANK], start=1):
                if metric_key(s) == want:
                    rank = i
                    break
        rows.append({"molecule_id": mid, "rank": rank, "group": grp_of.get(mid),
                     "n_cand": len(cands)})
    r = pd.DataFrame(rows)
    r["rr"] = np.where(r["rank"].notna(), 1.0 / r["rank"].fillna(1), 0.0)
    r["covered"] = r["rank"].notna()

    print(f"\n=== MRR@25 đầu-cuối trên holdout ===")
    print(f"  tổng            : {r.rr.mean():.4f}  ({len(r)} phân tử)")
    for g in ("PART", "FULL"):
        m = r.group == g
        if m.any():
            lab = "Class 1 (PART)" if g == "PART" else "Class 2 (FULL)"
            print(f"  {lab:<16s}: {r.rr[m].mean():.4f}  "
                  f"top1={float((r['rank'][m] == 1).mean()):.3f}  "
                  f"độ phủ={r.covered[m].mean():.3f}  n={int(m.sum())}")
    print(f"  hạng trung vị khi trúng: {r['rank'].median()}")

    # Khoảng tin cậy bootstrap — cùng lý do như mọi phép đo khác trong đêm nay.
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(r), size=(4000, len(r)))
    boot = r.rr.to_numpy()[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    print(f"  SE = {boot.std(ddof=1):.4f} | khoảng tin cậy 95%: [{lo:.4f}, {hi:.4f}]")

    out = ARTIFACTS / args.out
    r.to_csv(out, index=False)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
