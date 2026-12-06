"""Quét chính sách trộn trên điểm đã chấm sẵn — phần rẻ, chạy trong vài giây.

Mỗi chính sách là một hàm nhận bản ghi của một phân tử (bể ứng viên + điểm cosine
+ điểm lan truyền tương tự + đặc trưng bằng chứng) và trả về mảng điểm. Từ đó suy
ra thứ hạng của đáp án, rồi MRR theo lớp, kèm khoảng tin cậy bootstrap.

Chính sách tham chiếu để so bắt cặp:
  - `ana_only`  : chỉ lan truyền tương tự (kênh duy nhất chạm được Class 2)
  - `rrf_w1.0`  : trộn RRF đều, đúng dạng notebook đang dùng
So bắt cặp với chính nó là cách duy nhất phát hiện được cải tiến nhỏ, vì hai
chính sách chia sẻ phần lớn phương sai theo phân tử.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.harness import CLASS1, CLASS2, CLASS3
from casmi.validation import bootstrap, paired

ARTIFACTS = Path("artifacts")
KRR = 3.0
MAX_RANK = 25


# ---------------------------------------------------------------- tiện ích

_ANA_CACHE: dict = {}


def notebook_analog(rec, power: float = 3.0) -> np.ndarray:
    """Kênh tương tự ĐÚNG như notebook làm, không phải bản đơn giản hoá.

    `kaggle/out/eng/pv.py::rank_features` tính:
        ap = (tanimoto(ứng_viên, hàng_xóm) * sim_phổ ** SIM_POWER).max(1)
    với `SIM_POWER = 3.0`, hàng xóm là top `N_ANALOG` theo độ giống phổ.

    Phép quét chính sách bản đầu dùng `max` trần (không trọng số), nên đánh giá
    thấp kênh này một cách hệ thống: ở k=200, `max` trần cho 0,4885 còn `wmax3`
    cho 0,5433. Mọi kết luận về việc trộn kênh phải được đo lại trên bản đúng.
    """
    # Đệm theo id(rec): mỗi chính sách gọi hàm này một lần cho mỗi phân tử, mà
    # ma trận Tanimoto là phần đắt nhất. Không đệm thì quét 40 chính sách mất
    # hàng trăm giây vô ích.
    _key = (id(rec), power)
    _hit = _ANA_CACHE.get(_key)
    if _hit is not None:
        return _hit
    from casmi.analog import pairwise_tanimoto, popcount
    nb_fp = rec.get("nb_fp")
    if nb_fp is None or nb_fp.shape[0] == 0 or not rec["cand_ok"].any():
        return np.zeros(len(rec["cand_keys"]), dtype=np.float32)
    T = pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]),
                          nb_fp, rec["nb_count"])
    w = np.clip(rec["nb_sim"].astype(np.float64), 0.0, None) ** power
    out = (T * w[None, :]).max(axis=1)
    _ANA_CACHE[_key] = out
    return out


def _rrf(cos: np.ndarray, ana: np.ndarray, w: float, krr: float = KRR):
    """Thứ hạng nghịch đảo có trọng số. Ứng viên không có phổ tham chiếu bị loại
    khỏi vế cosine (điểm -inf) chứ không được gán thứ hạng bừa."""
    n = len(cos)
    out = np.zeros(n)
    fin = np.isfinite(cos)
    if fin.any():
        oc = np.argsort(-cos, kind="stable")
        rc = np.full(n, np.inf)
        rc[oc] = np.arange(1, n + 1)
        rc[~fin] = np.inf
        out += np.where(np.isfinite(rc), 1.0 / (krr + rc), 0.0)
    oa = np.argsort(-ana, kind="stable")
    ra = np.full(n, np.inf)
    ra[oa] = np.arange(1, n + 1)
    out += w * np.where(np.isfinite(ra), 1.0 / (krr + ra), 0.0)
    return out


def _rank_of(scores: np.ndarray, keys: np.ndarray, true_key: str):
    if len(keys) == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    ordered_keys = keys[order]
    pos = np.flatnonzero(ordered_keys == true_key)
    if pos.size == 0:
        return None
    if not np.isfinite(scores[order][pos[0]]):
        return None
    return int(pos[0]) + 1


def _eval(records, score_fn) -> dict:
    n = len(records)
    rr = np.zeros(n)
    cls = np.zeros(n, dtype=np.int8)
    covered = np.zeros(n, dtype=bool)
    for i, r in enumerate(records):
        cls[i] = r["cls"]
        s = score_fn(r)
        rk = _rank_of(s, r["cand_keys"], r["true_key"])
        covered[i] = rk is not None
        if rk is not None and rk <= MAX_RANK:
            rr[i] = 1.0 / rk
    return {"rr": rr, "cls": cls, "covered": covered, "n": n}


# ---------------------------------------------------------------- chính sách

def policies():
    P = {}
    P["cos_only"] = lambda r: r["cos"]
    P["ana_only"] = lambda r: notebook_analog(r)
    P["oracle_cos_or_ana"] = lambda r: np.where(np.isfinite(r["cos"]), r["cos"], -1e9)

    for w in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0):
        P[f"rrf_w{w}"] = (lambda w: lambda r: _rrf(r["cos"], notebook_analog(r), w))(w)

    # Cổng chặn cứng: chỉ tin kênh cosine khi bằng chứng thư viện đủ mạnh.
    for tau in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99):
        for w in (0.5, 1.0):
            P[f"gate{tau}_w{w}"] = (
                lambda tau, w: lambda r: (
                    _rrf(r["cos"], notebook_analog(r), w) if r["lib_max"] >= tau else notebook_analog(r)
                )
            )(tau, w)

    # Cổng mềm: trọng số kênh cosine tăng dần theo độ mạnh bằng chứng.
    for mid in (0.6, 0.7, 0.8, 0.9):
        for scale in (0.02, 0.05, 0.1):
            P[f"soft{mid}_s{scale}"] = (
                lambda mid, scale: lambda r: _rrf(
                    r["cos"], notebook_analog(r),
                    1.0 / (1.0 + np.exp((r["lib_max"] - mid) / scale)),
                )
            )(mid, scale)

    # Trộn theo hạng với trọng số phụ thuộc số ứng viên có phổ tham chiếu.
    P["rrf_w1.0_frac_ref"] = lambda r: _rrf(
        r["cos"], notebook_analog(r),
        1.0 if r["n_cand"] == 0 else min(3.0, r["n_cand_with_ref"] / max(r["n_cand"], 1) * 3.0),
    )

    # Chỉ tin cosine khi ứng viên đầu của nó vượt trội ứng viên nhì.
    for margin in (0.0, 0.02, 0.05, 0.1):
        P[f"gate_margin{margin}"] = (
            lambda m: lambda r: (
                _rrf(r["cos"], notebook_analog(r), 0.5)
                if (r["lib_max"] >= 0.7 and r["lib_max"] - r["lib_2nd"] >= m)
                else notebook_analog(r)
            )
        )(margin)

    P["ceiling"] = lambda r: np.where(r["cand_keys"] == r["true_key"], 1e9, 0.0)
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()

    with (ARTIFACTS / f"channel_scores_{args.tag}.pkl").open("rb") as f:
        blob = pickle.load(f)
    records = blob["records"]
    print(f"{len(records)} phân tử | mix {blob['mix']} | seed {blob['seed']} | "
          f"trọng số chọn phổ {blob['peak_weight']}")

    P = policies()
    res = {name: _eval(records, fn) for name, fn in P.items()}
    stats = {name: bootstrap(r, n_boot=args.n_boot) for name, r in res.items()}

    rows = []
    for name, st in stats.items():
        rows.append({
            "policy": name, "mrr": st["mrr"], "se": st["se"],
            "lo": st["lo"], "hi": st["hi"], "coverage": st["coverage"],
            "mrr_c1": st.get("mrr_class1", np.nan),
            "mrr_c2": st.get("mrr_class2", np.nan),
            "mrr_c3": st.get("mrr_class3", np.nan),
            "cond_c1": st.get("cond_mrr_class1", np.nan),
            "cond_c2": st.get("cond_mrr_class2", np.nan),
        })
    df = pd.DataFrame(rows).sort_values("mrr", ascending=False)
    pd.set_option("display.width", 200)
    print(f"\n=== MRR THEO CHÍNH SÁCH (sắp theo MRR tổng) ===")
    print(df.head(args.top).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n=== SO BẮT CẶP với `ana_only` (hiệu dương = tốt hơn) ===")
    ref = res["ana_only"]
    cmp_rows = []
    for name in df["policy"].head(20):
        if name == "ana_only":
            continue
        d = paired(res[name], ref, n_boot=args.n_boot)
        cmp_rows.append({
            "policy": name, "diff": d["diff"], "lo": d["lo"], "hi": d["hi"],
            "p_tot_hon": d["p_a_better"],
            "diff_c1": d.get("diff_class1", np.nan),
            "diff_c2": d.get("diff_class2", np.nan),
            "diff_c3": d.get("diff_class3", np.nan),
        })
    cdf = pd.DataFrame(cmp_rows).sort_values("diff", ascending=False)
    print(cdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    df.to_csv(ARTIFACTS / f"policy_sweep_{args.tag}.csv", index=False)
    cdf.to_csv(ARTIFACTS / f"policy_paired_{args.tag}.csv", index=False)
    print(f"\n-> {ARTIFACTS}/policy_sweep_{args.tag}.csv và policy_paired_{args.tag}.csv")

    # Bảng kịch bản tỉ lệ lớp cho chính sách tốt nhất.
    best = df.iloc[0]["policy"]
    print(f"\n=== KỊCH BẢN TỈ LỆ LỚP cho chính sách tốt nhất ({best}) ===")
    st = stats[best]
    m1 = st.get("mrr_class1", 0.0)
    m2 = st.get("mrr_class2", 0.0)
    m3 = st.get("mrr_class3", 0.0)
    for w1, w2, w3 in [(1, 0, 0), (0.7, 0.3, 0), (0.5, 0.3, 0.2), (0.4, 0.35, 0.25),
                       (0.34, 0.33, 0.33), (0.3, 0.3, 0.4)]:
        print(f"  {w1:.0%}/{w2:.0%}/{w3:.0%} -> MRR {w1*m1 + w2*m2 + w3*m3:.4f}")


if __name__ == "__main__":
    main()
