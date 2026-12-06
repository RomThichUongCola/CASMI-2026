"""Biến kết quả rig Class-3 thành GIÁ TRỊ CHÈN, theo đúng số học của MRR@25.

Vì sao cần script riêng: rig chỉ nói "generator có sinh ra đáp án không" (recall). Câu hỏi
quyết định là "nếu chèn ứng viên tốt nhất vào hạng r thì được bao nhiêu điểm", và nó phụ
thuộc vào việc BỘ CHỌN có chỉ đúng ứng viên đó không, không chỉ recall.

Một điểm quan trọng về số học: với phân tử **đúng nghĩa Class 3**, đáp án vắng khỏi danh
sách, nên chèn một ứng viên SAI vào hạng r không làm mất gì của chính phân tử đó (điểm
vẫn là 0). Chi phí chèn chỉ phát sinh khi chèn nhầm vào phân tử Class 1/2 — nghĩa là chi
phí nằm ở CỔNG quyết định ai được chèn, không nằm ở phép chèn.

Vì vậy bảng dưới đây là **trần phía Class-3**: `p × 1/r`, với p = tỉ lệ phân tử mà bộ chọn
đưa đúng đáp án lên đầu danh sách sinh. Phía cổng phải đo riêng trên holdout.

Dùng:
    uv run python -I scripts/c3_insertion_value.py --rows rig_out/rig_rows.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

SELECTORS = ("hit_par", "hit_frag", "hit_fz")
RANKS = (1, 3, 5, 8, 12, 15, 20, 25)


def to_bool(s: pd.Series) -> pd.Series:
    """Ép boolean nhưng GIỮ NGUYÊN NaN.

    Nếu không giữ NaN, một bộ chọn chỉ được đo ở một phần các dòng (ví dụ `hit_frag` chỉ
    tính ở K lớn nhất) sẽ hiện 0,000 ở các dòng còn lại — trông như "đã đo và trượt".
    """
    if s.dtype == bool:
        return s
    out = s.astype(str).str.lower().isin(("true", "1", "1.0"))
    return out.where(s.notna(), other=np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--k", type=int, default=0, help="chỉ lấy K lớn nhất nếu >0")
    a = ap.parse_args()

    df = pd.read_csv(a.rows)
    # QUAN TRỌNG: xác định cột nào thực sự được đo TRƯỚC khi ép kiểu boolean. Nếu ép trước,
    # một bộ chọn chưa bật (toàn NaN) sẽ thành toàn False và trông như "đo được 0%" —
    # đúng cái bẫy đã đọc nhầm `top1_fz = 0,000` một lần.
    measured = [c for c in SELECTORS if c in df.columns and df[c].notna().any()]
    df["hit"] = to_bool(df["hit"])
    for c in measured:
        df[c] = to_bool(df[c])
    kk = a.k or int(df.K.max())
    d = df[df.K == kk].copy()
    print(f"{len(d)} dòng | K={kk} | {d.molecule.nunique()} phân tử")

    print("\n=== recall và chất lượng bộ chọn (tỉ lệ đưa đúng đáp án lên hạng 1) ===")
    print(
        f"{'M':>3} {'n':>4} {'recall':>7} {'n_gen':>6} "
        + " ".join(f"{s.replace('hit_', 'top1_'):>8}" for s in measured)
    )
    for M, g in d.groupby("M"):
        cells = [f"{g[s].mean():8.3f}" for s in measured]
        print(
            f"{M:3d} {len(g):4d} {g.hit.mean():7.3f} {g.n_gen.mean():6.1f} "
            + " ".join(cells)
        )

    avail = measured
    if not avail:
        print("\n  không có cột bộ chọn nào — chạy rig bản mới trước")
        return

    print(
        "\n=== giá trị chèn phía Class-3 = p × 1/r (MRR cộng thêm cho mỗi phân tử Class 3) ==="
    )
    for s in avail:
        print(f"\n  bộ chọn: {s.replace('hit_', '')}")
        print(f"  {'M':>3} {'p':>6} " + " ".join(f"r{r:>2}" for r in RANKS))
        for M, g in d.groupby("M"):
            p = g[s].mean()
            print(f"  {M:3d} {p:6.3f} " + " ".join(f"{p / r:+.4f}" for r in RANKS))
        rc = s.replace("hit_", "rank_")
        if rc in d.columns:
            rk = d[rc].dropna()
            if len(rk):
                print(
                    f"      hạng đáp án trong danh sách sinh (khi tìm ra): "
                    f"trung vị {int(np.median(rk))}, p75 {int(np.quantile(rk, 0.75))}, "
                    f"max {int(rk.max())}, n={len(rk)}"
                )

    print(
        "\n  (nhân với tỉ lệ Class 3 trong tập ẩn — giả định ~0,32 — để ra điểm toàn cục)"
    )


if __name__ == "__main__":
    main()
