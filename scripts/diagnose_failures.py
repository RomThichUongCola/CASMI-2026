"""Chẩn đoán: kênh tương tự hỏng ở đâu, và hỏng vì cái gì.

Đo được (mục 5.2 của sổ) rằng bể ứng viên đã phủ ~100% với Class 1 và Class 2, nên
toàn bộ phần mất là do XẾP HẠNG. Vậy câu hỏi tiếp theo là: khi xếp hạng sai, ứng
viên nào đã vượt lên trên đáp án, và vì sao?

Giả thuyết chính cần kiểm: **nhầm đồng phân**. Nếu ứng viên đứng trên đáp án có
Tanimoto cao với đáp án, thì vấn đề nằm ở khả năng phân biệt PHỔ, không phải ở bể
ứng viên hay ở cấu trúc — và mọi nỗ lực mở rộng bể hay đổi fingerprint sẽ vô ích.

Cũng đo: thất bại tập trung ở bể lớn hay nhỏ, ở phân tử nhiều hay ít phổ, ở khối
lượng nào.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.analog import pairwise_tanimoto, popcount
from casmi.harness import CLASS1, CLASS2, CLASS3

ARTIFACTS = Path("artifacts")
MAX_RANK = 25


def anal(rec):
    nb_fp = rec.get("nb_fp")
    if nb_fp is None or nb_fp.shape[0] == 0 or not rec["cand_ok"].any():
        return np.zeros(len(rec["cand_keys"]), dtype=np.float32)
    T = pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]),
                          nb_fp, rec["nb_count"])
    w = np.clip(rec["nb_sim"].astype(np.float64), 0.0, None) ** 3.0
    return (T * w[None, :]).max(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seed0")
    args = ap.parse_args()
    with (ARTIFACTS / f"channel_scores_{args.tag}.pkl").open("rb") as f:
        records = pickle.load(f)["records"]

    rows = []
    top_tan_vals = []
    for i, r in enumerate(records):
        s = anal(r)
        ck = r["cand_keys"]
        tru = np.flatnonzero(ck == r["true_key"])
        if not tru.size:
            rows.append(dict(mol=i, cls=r["cls"], rank=np.nan, n_cand=len(ck),
                             has_answer=False))
            continue
        order = np.argsort(-s, kind="stable")
        pos = int(np.flatnonzero(ck[order] == r["true_key"])[0])
        rank = pos + 1
        # Ứng viên đứng ngay trên đáp án: nó giống đáp án về CẤU TRÚC đến đâu?
        above = order[:pos]
        tan_above = np.nan
        if len(above) and r["cand_ok"].any():
            Ta = pairwise_tanimoto(r["cand_fp"][above], popcount(r["cand_fp"][above]),
                                   r["cand_fp"][tru], popcount(r["cand_fp"][tru]))
            tan_above = float(Ta.max())
            top_tan_vals.append(tan_above)
        rows.append(dict(
            mol=i, cls=r["cls"], rank=rank, n_cand=len(ck), has_answer=True,
            score_true=float(s[tru][0]),
            score_top=float(s[order[0]]),
            gap=float(s[order[0]] - s[tru][0]),
            tan_to_best_above=tan_above,
            n_query_spectra=r["n_query_spectra"], q_n_peaks=r["q_n_peaks"],
            q_mass=r["q_mass"], nb_sim_max=r["nb_sim_max"],
            n_cand_with_ref=r["n_cand_with_ref"],
        ))
    d = pd.DataFrame(rows)
    ok = d[d.has_answer].copy()
    ok["hit1"] = ok["rank"] == 1
    ok["covered25"] = ok["rank"] <= MAX_RANK
    ok["rr"] = np.where(ok.covered25, 1.0 / ok["rank"], 0.0)

    print(f"{len(d)} phân tử | {int(d.has_answer.sum())} có đáp án trong bể")
    print(f"\n=== Tỉ lệ đứng hạng 1 và độ phủ, theo lớp ===")
    print(ok.groupby("cls").agg(
        n=("mol", "size"), hit1=("hit1", "mean"), phu25=("covered25", "mean"),
        mrr=("rr", "mean"), hang_trung_vi=("rank", "median")).to_string(
        float_format=lambda v: f"{v:.3f}"))

    print(f"\n=== Khi xếp SAI, ứng viên đứng trên đáp án giống đáp án đến đâu? ===")
    ta = np.array(top_tan_vals)
    print(f"  n = {len(ta)} | Tanimoto(ứng viên trên, đáp án): "
          f"trung vị {np.median(ta):.3f} | p25 {np.percentile(ta,25):.3f} | "
          f"p75 {np.percentile(ta,75):.3f}")
    print(f"  tỉ lệ bị một ĐỒNG PHÂN GẦN đánh bại (Tanimoto >= 0,7): "
          f"{(ta >= 0.7).mean():.1%}")
    print(f"  tỉ lệ Tanimoto >= 0,9: {(ta >= 0.9).mean():.1%}")

    print(f"\n=== Thất bại tập trung ở đâu? (so trúng-hạng-1 với trượt) ===")
    for col in ("n_cand", "n_query_spectra", "q_n_peaks", "q_mass",
                "nb_sim_max", "score_true", "gap"):
        a = ok[ok.hit1][col]
        b = ok[~ok.hit1][col]
        if a.notna().sum() and b.notna().sum():
            print(f"  {col:<18s} hạng 1: {a.median():>9.3f} | "
                  f"trượt: {b.median():>9.3f}")

    print(f"\n=== Trần theo từng thước: nếu chỉ được sửa MỘT thứ ===")
    print(f"  xếp hạng hoàn hảo trong bể hiện tại (trần độ phủ): "
          f"{d.has_answer.mean():.4f}")
    print(f"  hiện tại (max có trọng số sim³)                    : {ok.rr.mean():.4f}")
    # Nếu phân biệt được đồng phân thì sao? Đo phần mất do nhầm đồng phân gần.
    iso_mask = ok["rank"] > 1
    if iso_mask.any():
        sub = ok[iso_mask]
        print(f"  trong số {int(iso_mask.sum())} phân tử trượt hạng 1, "
              f"{(sub.tan_to_best_above >= 0.7).mean():.1%} bị đồng phân gần "
              f"(Tanimoto >= 0,7) đánh bại")

    d.to_csv(ARTIFACTS / f"failure_diag_{args.tag}.csv", index=False)
    print(f"\n-> {ARTIFACTS}/failure_diag_{args.tag}.csv")


if __name__ == "__main__":
    main()
