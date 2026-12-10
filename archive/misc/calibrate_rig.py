"""So điểm của rig holdout với điểm LB đã biết — để biết rig có đáng tin không.

Rig: chạy pipeline THẬT trên tập tổng hợp 400 phân tử (200 Class 1 + 200 Class 2),
chấm MRR@25 cục bộ. LB: điểm thật trên tập ẩn.

Nếu hiệu của rig đi theo đúng thứ tự và gần đúng cỡ của hiệu LB, thì rig dùng để sàng lọc
cơ chế mới được — mà không tốn lượt nộp nào.
"""
from __future__ import annotations

import csv
import glob
import statistics
from pathlib import Path

# Điểm LB thật của các bài đã nộp (cùng nền v7c = 0,441)
LB = {
    "base": 0.441, "relth150": 0.442, "e2r2": 0.443, "promo150": 0.444,
    "dualgate": 0.444, "depth7": 0.444, "stack53": 0.447,
}
# Điểm rig đã đo được trước đây (nền v7c)
RIG_KNOWN = {
    "base": 0.8095, "fraglam0": 0.8078, "libtau080": 0.8101,
    "libtau099": 0.8068, "psim8": 0.8095,
}


def rig_mrr(path: str) -> tuple[float, float, float] | None:
    try:
        r = list(csv.DictReader(open(path)))
    except OSError:
        return None
    if not r:
        return None
    rr = [float(x["rr"]) for x in r]
    c1 = [float(x["rr"]) for x in r if x.get("group") == "PART"]
    c2 = [float(x["rr"]) for x in r if x.get("group") == "FULL"]
    return (statistics.mean(rr),
            statistics.mean(c1) if c1 else float("nan"),
            statistics.mean(c2) if c2 else float("nan"))


def main() -> None:
    art = Path("artifacts")
    rig: dict[str, float] = dict(RIG_KNOWN)
    for f in sorted(glob.glob(str(art / "holdout_e2e_ho_*.csv"))):
        tag = Path(f).stem.replace("holdout_e2e_ho_", "")
        m = rig_mrr(f)
        if m:
            rig[tag] = m[0]
    base_rig = rig.get("base", 0.8095)
    base_lb = LB["base"]
    print(f"{'biến thể':14}{'rig':>9}{'hiệu rig':>11}{'LB':>8}{'hiệu LB':>10}")
    print("-" * 52)
    for name in sorted(set(rig) | set(LB)):
        r = rig.get(name)
        l = LB.get(name)
        dr = f"{r - base_rig:+.4f}" if r is not None else "   —"
        dl = f"{l - base_lb:+.3f}" if l is not None else "   —"
        print(f"{name:14}{(f'{r:.4f}' if r is not None else '—'):>9}{dr:>11}"
              f"{(f'{l:.3f}' if l is not None else '—'):>8}{dl:>10}")
    pairs = [(n, rig[n] - base_rig, LB[n] - base_lb) for n in rig
             if n in LB and n in RIG_KNOWN or (n in LB and n in rig and n != "base")]
    pairs = [(n, a, b) for n, a, b in pairs if n != "base"]
    if len(pairs) >= 3:
        xs = [p[1] for p in pairs]
        ys = [p[2] for p in pairs]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
        r = num / den if den else float("nan")
        print(f"\n{tlen(pairs) if False else len(pairs)} điểm hiệu chuẩn | hệ số tương quan Pearson(rig, LB) = {r:+.3f}")
        print("  (r > 0,8 ⇒ dùng rig để sàng lọc cơ chế mới được; r thấp ⇒ rig không đại diện)")
    else:
        print(f"\nchỉ có {len(pairs)} điểm hiệu chuẩn — cần ít nhất 3 để kết luận")


if __name__ == "__main__":
    main()
