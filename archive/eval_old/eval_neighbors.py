"""Quét số hàng xóm của kênh lan truyền tương tự — offline, không chấm lại.

Kênh tương tự xếp hạng ứng viên theo độ giống cấu trúc với các hàng xóm PHỔ của
truy vấn. Câu hỏi: lấy bao nhiêu hàng xóm là tốt nhất? Notebook dùng
`CFG.N_ANALOG = 200` (ghi đè trong `eng_runner.py`), bản công khai mặc định 80.

`score_channels.py` lưu sẵn fingerprint của ứng viên và của 200 hàng xóm đầu, nên
quét lại chỉ tốn vài giây mỗi giá trị k thay vì ~20 phút chấm lại. Đây là lý do
phải lưu dư: quét được nhiều giả thuyết hơn trong cùng một đêm.

Cũng quét luôn `KRR` của phép trộn RRF, vì nó tương tác với k.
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
from casmi.validation import bootstrap, paired

ARTIFACTS = Path("artifacts")
MAX_RANK = 25
KS = [1, 2, 3, 5, 10, 20, 35, 50, 80, 120, 200]
KRRS = [1.0, 3.0, 10.0]


def full_tanimoto(rec) -> np.ndarray:
    """Ma trận Tanimoto (ứng viên × hàng xóm) tại k lớn nhất, tính MỘT LẦN.

    Tính lại cho từng k sẽ là O(số giá trị k) lần công việc nặng nhất trong cả
    đêm — ma trận trung gian (n_ứng_viên × k × 256) byte. Vì T[:, :k] đã là kết
    quả cho mọi k nhỏ hơn, chỉ cần tính một lần rồi cắt cột.
    """
    n = len(rec["cand_keys"])
    nb_fp = rec.get("nb_fp")
    if nb_fp is None or nb_fp.shape[0] == 0 or not rec["cand_ok"].any():
        return np.zeros((n, 0), dtype=np.float32)
    return pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]),
                             nb_fp, rec["nb_count"])


def ana_from_T(T: np.ndarray, rec, k: int, mode: str = "max",
               power: float = 1.0) -> np.ndarray:
    """Điểm kênh tương tự từ ma trận đã tính sẵn, cho k hàng xóm đầu tiên."""
    if T.shape[1] == 0:
        return np.zeros(T.shape[0], dtype=np.float32)
    kk = min(k, T.shape[1])
    Tk = T[:, :kk]
    if mode == "max":
        return Tk.max(axis=1)
    w = np.clip(rec["nb_sim"][:kk].astype(np.float64), 0.0, None) ** power
    if mode == "wmax":
        return (Tk * w[None, :]).max(axis=1)
    if mode == "wsum":
        denom = w.sum()
        return (Tk @ w / denom) if denom > 0 else Tk.max(axis=1)
    raise ValueError(mode)


def _rank(scores, keys, true_key):
    if len(keys) == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    pos = np.flatnonzero(keys[order] == true_key)
    if pos.size == 0 or not np.isfinite(scores[order][pos[0]]):
        return None
    return int(pos[0]) + 1


def _rr(rank):
    return 0.0 if rank is None or rank > MAX_RANK else 1.0 / rank


def _rrf(cos, ana, w, krr):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--n-boot", type=int, default=4000)
    args = ap.parse_args()

    with (ARTIFACTS / f"channel_scores_{args.tag}.pkl").open("rb") as f:
        blob = pickle.load(f)
    records = blob["records"]
    n = len(records)
    cls = np.array([r["cls"] for r in records])
    print(f"{n} phân tử | mix {blob['mix']}")
    have = records[0].get("nb_fp") is not None
    print(f"có dữ liệu hàng xóm để quét offline: {have}")
    if not have:
        raise SystemExit("pickle này chưa có nb_fp — chạy lại score_channels.py")

    print("tính ma trận Tanimoto một lần cho từng phân tử ...")
    T_all = [full_tanimoto(r) for r in records]
    kmax = max((t.shape[1] for t in T_all), default=0)
    print(f"  xong, số hàng xóm lưu được tối đa: {kmax}")

    def eval_scores(score_list):
        rr = np.zeros(n)
        cov = np.zeros(n, dtype=bool)
        for i, r in enumerate(records):
            rk = _rank(score_list[i], r["cand_keys"], r["true_key"])
            cov[i] = rk is not None
            rr[i] = _rr(rk)
        return {"rr": rr, "cls": cls, "covered": cov, "n": n}

    res, rows = {}, []
    for k in KS:
        res[f"ana_k{k}"] = eval_scores(
            [ana_from_T(T, r, k, "max") for T, r in zip(T_all, records)])
    # Biến thể trọng số — quét trên cùng dữ liệu đã lưu.
    for k in (20, 50, 200):
        for mode in ("wmax", "wsum"):
            for pw in (1.0, 2.0, 3.0, 4.0, 5.0, 8.0):
                res[f"ana_{mode}{pw:g}_k{k}"] = eval_scores(
                    [ana_from_T(T, r, k, mode, pw) for T, r in zip(T_all, records)])
    for k in (20, 50, 200):
        A = [ana_from_T(T, r, k, "max") for T, r in zip(T_all, records)]
        for krr in KRRS:
            res[f"rrf_k{k}_krr{krr}"] = eval_scores(
                [_rrf(r["cos"], A[i], 0.5, krr) for i, r in enumerate(records)])
    for name, r in res.items():
        st = bootstrap(r, n_boot=args.n_boot)
        rows.append({"policy": name, "mrr": st["mrr"], "se": st["se"],
                     "c1": st.get("mrr_class1", np.nan),
                     "c2": st.get("mrr_class2", np.nan),
                     "c3": st.get("mrr_class3", np.nan)})
    df = pd.DataFrame(rows).sort_values("mrr", ascending=False)
    print("\n=== MRR theo số hàng xóm / KRR ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    base = res["ana_k50"]
    print("\n=== SO BẮT CẶP với k=50 (giá trị harness cũ) ===")
    out = []
    for name in df["policy"]:
        if name == "ana_k50":
            continue
        d = paired(res[name], base, n_boot=args.n_boot)
        out.append({"policy": name, "diff": d["diff"], "lo": d["lo"], "hi": d["hi"],
                    "p_tot_hon": d["p_a_better"],
                    "d_c1": d.get("diff_class1", np.nan),
                    "d_c2": d.get("diff_class2", np.nan),
                    "d_c3": d.get("diff_class3", np.nan)})
    odf = pd.DataFrame(out).sort_values("diff", ascending=False)
    print(odf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    df.to_csv(ARTIFACTS / f"neighbor_sweep_{args.tag}.csv", index=False)
    odf.to_csv(ARTIFACTS / f"neighbor_paired_{args.tag}.csv", index=False)
    print(f"\n-> {ARTIFACTS}/neighbor_sweep_{args.tag}.csv, neighbor_paired_{args.tag}.csv")


if __name__ == "__main__":
    main()
