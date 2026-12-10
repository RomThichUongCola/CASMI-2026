"""Đường cong: giá trị của kênh thư viện phụ thuộc độ phủ thư viện của bể ứng viên.

Câu hỏi trung tâm của tầng trộn: có nên trộn kênh thư viện phổ (cosine) vào kênh
lan truyền tương tự hay không? Đo ở hai thái cực cho hai câu trả lời TRÁI NGƯỢC:

  - thư viện phủ ~100% bể ứng viên  -> trộn vào có hại (mục 5.2 của sổ)
  - thư viện phủ ~25% bể ứng viên   -> trộn vào có lợi +0,027 (mục 7)

Nên câu trả lời không phải "có" hay "không" mà là "phụ thuộc độ phủ". Script này
gom mọi lần chấm lại thành một đường cong.

Chú ý cách đọc `--ref-frac`: nó thưa theo DÒNG, mà mỗi phân tử có ~7 phổ, nên độ
phủ theo CẤU TRÚC là 1-(1-f)^7, giảm chậm hơn nhiều. Độ phủ thật lấy từ dòng
"tham chiếu N cấu trúc | CSDL 268.059" trong log chấm, không suy từ f.

    uv run python scripts/coverage_curve.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACTS = Path("artifacts")
# (tag, nhãn) — tag nào thiếu log thì bỏ qua
TAGS = [("seed0", "đủ 100%"), ("rf050", "f=0,50"), ("rf020", "f=0,20"),
        ("rf010", "f=0,10"), ("rf003", "f=0,03"), ("rf001", "f=0,01"),
        ("real0", "f=0,05 (real0)"),
        ("molf30", "theo PHÂN TỬ 30%")]


# Độ phủ cho những lần chấm không có log riêng (lượt chấm đầu dùng score_full.log).
COV_FALLBACK = {"seed0": 267795 / 268059, "seed1": 267795 / 268059}


def struct_coverage(tag: str) -> float | None:
    if tag in COV_FALLBACK:
        return COV_FALLBACK[tag]
    p = ARTIFACTS / f"score_{tag}.log"
    if not p.exists():
        return None
    m = re.search(r"tham chiếu ([\d,]+) cấu trúc \| CSDL ([\d,]+)", p.read_text())
    if not m:
        return None
    return float(m.group(1).replace(",", "")) / float(m.group(2).replace(",", ""))


def policy_table(tag: str) -> pd.DataFrame | None:
    p = ARTIFACTS / f"policy_{tag}.log"
    if not p.exists() or "MRR THEO CHÍNH SÁCH" not in p.read_text():
        return None
    txt = p.read_text()
    blk = txt.split("=== MRR THEO CHÍNH SÁCH")[1].split("=== SO BẮT CẶP")[0]
    rows = []
    for line in blk.splitlines():
        parts = line.split()
        if len(parts) >= 7 and not parts[0].startswith("policy") and parts[0] != "===":
            try:
                rows.append(dict(policy=parts[0], mrr=float(parts[1]),
                                 mrr_c1=float(parts[6]), mrr_c2=float(parts[7])))
            except (ValueError, IndexError):
                continue
    return pd.DataFrame(rows) if rows else None


def paired_diff(tag: str, policy: str) -> tuple[float, float, float] | None:
    p = ARTIFACTS / f"policy_{tag}.log"
    if not p.exists():
        return None
    txt = p.read_text()
    if "SO BẮT CẶP" not in txt:
        return None
    blk = txt.split("SO BẮT CẶP")[1]
    for line in blk.splitlines():
        parts = line.split()
        if parts and parts[0] == policy:
            try:
                return float(parts[2]), float(parts[3]), float(parts[4])
            except (ValueError, IndexError):
                return None
    return None


def main() -> None:
    out = []
    for tag, label in TAGS:
        cov = struct_coverage(tag)
        pt = policy_table(tag)
        if cov is None or pt is None:
            continue
        ana = pt[pt.policy == "ana_only"]
        if ana.empty:
            continue
        ana_mrr = float(ana.mrr.iloc[0])
        # Chính sách cổng tốt nhất (bỏ chính sách oracle `ceiling`)
        gates = pt[pt.policy.str.startswith(("gate", "soft", "gate_margin"))]
        best = gates.sort_values("mrr", ascending=False).iloc[0] if len(gates) else None
        row = {"tag": tag, "nhãn": label, "độ_phủ_cấu_trúc": cov,
               "ana_mrr": ana_mrr,
               "ana_c1": float(ana.mrr_c1.iloc[0]), "ana_c2": float(ana.mrr_c2.iloc[0])}
        if best is not None:
            row["cổng_tốt_nhất"] = best.policy
            row["cổng_mrr"] = float(best.mrr)
            row["cổng_c1"] = float(best.mrr_c1)
            row["cổng_c2"] = float(best.mrr_c2)
            row["hiệu"] = float(best.mrr) - ana_mrr
            d = paired_diff(tag, best.policy)
            if d:
                row["hiệu_lo"], row["hiệu_hi"], row["hiệu_giữa"] = d
        out.append(row)

    if not out:
        print("chưa có log nào đủ để dựng đường cong")
        return
    df = pd.DataFrame(out).sort_values("độ_phủ_cấu_trúc", ascending=False)
    pd.set_option("display.width", 220)
    print("=== GIÁ TRỊ CỦA KÊNH THƯ VIỆN THEO ĐỘ PHỦ CỦA BỂ ỨNG VIÊN ===")
    print("(hiệu > 0 nghĩa là trộn kênh thư viện vào TỐT HƠN chỉ dùng kênh tương tự)")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    df.to_csv(ARTIFACTS / "coverage_curve.csv", index=False)
    print(f"\n-> {ARTIFACTS}/coverage_curve.csv")


if __name__ == "__main__":
    main()
