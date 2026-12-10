"""Từ điểm LB suy ra vùng khả dĩ của tỉ lệ ba lớp.

Tỉ lệ ba lớp trong tập ẩn KHÔNG được công bố, và đó là ẩn số lớn nhất của bài toán:
nó quyết định nên đầu tư vào tầng nào. Nhưng nó không hoàn toàn tự do — điểm LB
ràng buộc nó, một khi đã biết MRR theo từng lớp của chính pipeline.

    LB = w1·M1 + w2·M2 + w3·M3,   w1 + w2 + w3 = 1,   wi >= 0

Class 3 theo định nghĩa là cấu trúc vắng CẢ PubChem lẫn COCONUT, nên không kênh tra
cứu nào với tới — M3 ≈ 0 với mọi hệ thống dựa trên tra cứu. Khi đó phương trình còn
hai ẩn, tức là một ĐOẠN thẳng các nghiệm chứ không phải một điểm. Script này in ra
đoạn đó và các cận.

Điều script này KHÔNG làm: nó không cho biết tỉ lệ đúng. Nó chỉ loại bỏ những tỉ lệ
không thể, và cho biết kết luận nào là bền vững trên toàn đoạn nghiệm.

    uv run python scripts/infer_class_mix.py --m1 0.85 --m2 0.45 --lb 0.441
"""

from __future__ import annotations

import argparse

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", type=float, required=True, help="MRR Class 1 của pipeline")
    ap.add_argument("--m2", type=float, required=True, help="MRR Class 2 của pipeline")
    ap.add_argument("--m3", type=float, default=0.0, help="MRR Class 3 (mặc định 0)")
    ap.add_argument("--lb", type=float, required=True, help="điểm LB quan sát được")
    args = ap.parse_args()

    m1, m2, m3, lb = args.m1, args.m2, args.m3, args.lb
    print(f"MRR theo lớp: M1={m1:.3f}  M2={m2:.3f}  M3={m3:.3f}  |  LB={lb:.3f}")
    print()

    # w1 là hàm bậc nhất của w3; quét w3 để tìm vùng hợp lệ.
    grid = np.linspace(0.0, 1.0, 10001)
    ok = []
    for w3 in grid:
        rem = 1.0 - w3
        # w1*m1 + w2*m2 + w3*m3 = lb,  w1 + w2 = rem
        if abs(m1 - m2) < 1e-12:
            if abs(m2 - lb) > 1e-9:
                continue
            w1 = w2 = rem / 2
        else:
            w1 = (lb - w3 * m3 - m2 * rem) / (m1 - m2)
            w2 = rem - w1
        if w1 >= -1e-9 and w2 >= -1e-9:
            ok.append((w3, max(w1, 0.0), max(w2, 0.0)))
    if not ok:
        print("KHÔNG có tỉ lệ nào khả dĩ. Nghĩa là M1/M2 đo được KHÔNG khớp LB — "
              "hoặc pipeline mạnh hơn thực tế trên tập ẩn, hoặc tập ẩn khó hơn "
              "miền đo cục bộ. Đây là thông tin, không phải lỗi.")
        return

    a = np.array(ok)
    print(f"Vùng khả dĩ: {len(a)} điểm trên lưới w3")
    print(f"  w3 ∈ [{a[:, 0].min():.3f}, {a[:, 0].max():.3f}]")
    print(f"  w1 ∈ [{a[:, 1].min():.3f}, {a[:, 1].max():.3f}]")
    print(f"  w2 ∈ [{a[:, 2].min():.3f}, {a[:, 2].max():.3f}]")
    print()
    print("  vài tỉ lệ khả dĩ (w3 / w1 / w2):")
    for i in np.linspace(0, len(a) - 1, min(6, len(a))).astype(int):
        print(f"    {a[i, 0]:.3f} / {a[i, 1]:.3f} / {a[i, 2]:.3f}")

    # Câu hỏi quyết định: trên TOÀN đoạn nghiệm, tầng nào đáng đầu tư?
    print()
    print("  Kết luận bền vững hay không — kiểm hai đầu đoạn:")
    for lab, row in (("đầu", a[0]), ("cuối", a[-1])):
        w3, w1, w2 = row
        gain_c2 = w2 * 0.2      # giả định cải Class 2 thêm 0,20
        gain_c1 = w1 * 0.05     # giả định cải Class 1 thêm 0,05
        print(f"    {lab}: w2={w2:.2f} w1={w1:.2f} -> cải Class 2 +0,20 cho "
              f"+{gain_c2:.3f} điểm; cải Class 1 +0,05 cho +{gain_c1:.3f} điểm")


if __name__ == "__main__":
    main()
