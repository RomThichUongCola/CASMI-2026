"""Phía CHI PHÍ của việc chèn ứng viên sinh: đo trên holdout nơi ta biết hạng thật.

Số học: chèn 1 ứng viên vào hạng r làm mọi ứng viên từ hạng r trở đi tụt một bậc. Nếu đáp
án đang ở hạng t:
  - t < r      : không ảnh hưởng
  - r <= t < 25: mất 1/t − 1/(t+1)
  - t = 25     : mất 1/25 (đáp án bị đẩy khỏi danh sách)
  - đáp án vắng: mất 0 — đây chính là phân tử Class 3, nên chèn vào Class 3 là QUYỀN CHỌN
                 MIỄN PHÍ: sai thì không mất gì.

Chi phí vì thế đến hoàn toàn từ việc cổng chèn nhầm vào phân tử Class 1/2. Script này đo
chi phí đó theo hạng chèn, rồi ghép với lợi ích phía Class-3 (`c3_insertion_value.py`) để
ra giá trị kỳ vọng toàn cục.

Dùng:
    uv run python -I scripts/c3_gate_cost.py --ranks artifacts/rankdist_tb5.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

RANKS = (1, 3, 5, 8, 12, 15, 20, 25)


def cost_of(rank, r: int) -> float:
    """Mất mát MRR của MỘT phân tử khi chèn vào hạng r, biết hạng thật `rank`."""
    if rank is None or (isinstance(rank, float) and not np.isfinite(rank)):
        return 0.0                     # đáp án vắng -> chèn không làm mất gì
    t = int(rank)
    if t < r:
        return 0.0
    if t >= 25:
        return 1.0 / 25.0
    return 1.0 / t - 1.0 / (t + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--class3-share", type=float, default=0.32)
    ap.add_argument("--p-c3", type=float, default=0.05,
                    help="tỉ lệ phân tử Class 3 mà bộ chọn đưa đúng đáp án lên đầu")
    a = ap.parse_args()

    d = pd.read_csv(a.ranks)
    if "rank" not in d.columns:
        raise SystemExit(f"cần cột 'rank' trong {a.ranks}, có: {list(d.columns)}")
    ranks = d["rank"].tolist()
    found = [r for r in ranks if isinstance(r, (int, float)) and np.isfinite(r)]
    print(f"{len(ranks)} phân tử | tìm thấy {len(found)} ({len(found)/len(ranks):.1%})")

    hist = pd.Series([int(r) for r in found]).value_counts().sort_index()
    print("\nphân bố hạng thật (holdout):")
    for r, n in hist.head(10).items():
        print(f"  hạng {r:2d}: {n:3d}")
    print(f"  hạng >10: {int(sum(n for r, n in hist.items() if r > 10))}")

    print("\n=== chi phí trung bình mỗi phân tử CÓ đáp án trong danh sách, theo hạng chèn ===")
    costs = {}
    for r in RANKS:
        c = float(np.mean([cost_of(x, r) for x in ranks]))
        costs[r] = c
        print(f"  chèn hạng {r:2d}: -{c:.4f}")

    print("\n=== giá trị kỳ vọng toàn cục = f·p/r − (1−f)·c(r)·g ===")
    print("   f = tỉ lệ Class 3, g = tỉ lệ phân tử KHÔNG phải Class 3 mà cổng vẫn chèn vào")
    f = a.class3_share
    print(f"   f = {f:.2f}, p = {a.p_c3:.3f}")
    print(f"   {'r':>3} " + " ".join(f"g={g:<5.1f}" for g in (1.0, 0.3, 0.1)))
    for r in RANKS:
        gain = f * a.p_c3 / r
        cells = [f"{gain - (1 - f) * costs[r] * g:+.4f}" for g in (1.0, 0.3, 0.1)]
        print(f"   {r:3d} " + " ".join(f"{c:>8}" for c in cells))

    print("\n  Đọc: cột g=1,0 là cổng chèn bừa vào mọi phân tử; g=0,1 là cổng chỉ chèn nhầm 10%.")
    print("  Nếu mọi ô đều âm hoặc ~0 thì đừng chèn ở hạng đó; nếu dương chỉ khi g nhỏ thì")
    print("  phải xây cổng chính xác trước, và độ chính xác cổng là thứ cần đo tiếp.")


if __name__ == "__main__":
    main()
