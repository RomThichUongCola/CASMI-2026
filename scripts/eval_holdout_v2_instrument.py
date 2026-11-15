"""Đo chênh lệch CÙNG thiết bị vs CHÉO thiết bị trên holdout v2.

Câu hỏi: việc v1 giữ phổ timsTOF của chính phân tử trong thư viện làm Class 1 dễ
hơn thực tế bao nhiêu? Đo bắt cặp trên đúng 200 phân tử PART:

  thư viện A (v1): các phổ timsTOF còn lại của chính 200 phân tử đó
  thư viện B (v2): các phổ THIẾT BỊ KHÁC của chính 200 phân tử đó

Với mỗi phổ truy vấn timsTOF, lấy hàng xóm gần nhất trong từng thư viện và đo:
  - top-1 đúng phân tử (độ chính xác truy hồi)
  - cosine của hàng xóm SAI gần nhất, và tỉ lệ >= 0,7 (nhầm đồng phân)

Đây là phép đo chẩn đoán, không phải MRR đầu-cuối: nó trả lời "thư viện có phân biệt
được không", trước khi tốn một lượt chạy pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

sys.path.insert(0, "src")
from casmi.retrieval import prep_spectrum  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/raw/train.parquet"
HOLD = ROOT / "holdout_v2"
BIN_DA = 0.01


def keys_of(rows: pd.DataFrame) -> list[str]:
    return [
        f"{r.inchikey14}|{r.precursor_mz!r}|{r.adduct}|{r.base_peak_intensity!r}|{int(r.num_peaks)}"
        for r in rows.itertuples()
    ]


def main() -> None:
    truth = pd.read_csv(HOLD / "truth.csv")
    part = set(truth.loc[truth.group == "PART", "inchikey14"])
    qk = pd.read_csv(HOLD / "query_keys.csv")
    qk_part = qk[qk.group == "PART"]
    print(f"phân tử PART: {len(part)} | phổ truy vấn PART: {len(qk_part)}")
    query_set = set(qk_part.key)

    pf = pq.ParquetFile(TRAIN)
    cols = ["inchikey14", "precursor_mz", "adduct", "base_peak_intensity", "num_peaks",
            "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]
    meta_cols = [c for c in cols if not c.startswith("ms2_")]
    keep_groups, keep_rows = [], []
    for g in range(pf.metadata.num_row_groups):
        m = pf.read_row_group(g, columns=meta_cols).to_pandas()
        sel = m[m.inchikey14.isin(part)]
        if len(sel):
            keep_groups.append((g, sel.index.to_numpy()))
    for g, idx in keep_groups:
        tbl = pf.read_row_group(g, columns=cols).to_pandas()
        sub = tbl.loc[tbl.index.intersection(idx)]
        sub = sub[sub.inchikey14.isin(part)]
        keep_rows.append(sub)
    data = pd.concat(keep_rows, ignore_index=True)
    data["key"] = keys_of(data)
    data["is_query"] = data.key.isin(query_set)
    print(f"dòng nạp: {len(data):,} | truy vấn: {int(data.is_query.sum()):,} | "
          f"tham chiếu: {int((~data.is_query).sum()):,}")

    queries = data[data.is_query].reset_index(drop=True)
    refs_v1 = data[(~data.is_query) & data.instrument_type.eq("timsTOF")].reset_index(drop=True)
    refs_v2 = data[(~data.is_query) & data.instrument_type.ne("timsTOF")].reset_index(drop=True)
    print(f"thư viện A (timsTOF): {len(refs_v1):,} | thư viện B (thiết bị khác): {len(refs_v2):,}")

    def matrix(rows: pd.DataFrame) -> tuple[csr_matrix, int]:
        out_r, out_c, out_v = [], [], []
        for i, r in enumerate(rows.itertuples()):
            mz, it = prep_spectrum(np.asarray(r.ms2_mzs, float),
                                   np.asarray(r.ms2_normalized_intensities, float))
            if not len(mz):
                continue
            b = np.round(mz / BIN_DA).astype(np.int64)
            v = np.sqrt(np.clip(it, 0.0, None))
            out_r.extend([i] * len(b)); out_c.extend(b.tolist()); out_v.extend(v.tolist())
        n_bins = max(out_c) + 1
        M = csr_matrix((out_v, (out_r, out_c)), shape=(len(rows), n_bins))
        norms = np.sqrt(M.multiply(M).sum(axis=1)).A.ravel()
        norms[norms == 0] = 1.0
        return csr_matrix(M.multiply(1.0 / norms[:, None])), n_bins

    # phân tử nào có tham chiếu ở cả hai thư viện
    have_a = set(refs_v1.inchikey14); have_b = set(refs_v2.inchikey14)
    both = have_a & have_b
    print(f"phân tử có tham chiếu ở CẢ HAI thư viện: {len(both)}/{len(part)} "
          f"(chỉ A: {len(have_a - have_b)}, chỉ B: {len(have_b - have_a)})")

    Q, nq = matrix(queries)
    report = {}
    for name, refs in (("same_instrument", refs_v1), ("cross_instrument", refs_v2)):
        if not len(refs):
            report[name] = {"n_refs": 0}
            continue
        R, nb = matrix(refs)
        width = min(nq, nb)
        sim = (Q[:, :width] @ R[:, :width].T).toarray()
        q_ik = queries.inchikey14.to_numpy()
        r_ik = refs.inchikey14.to_numpy()
        top1 = sim.argmax(axis=1)
        best = sim.max(axis=1)
        correct = r_ik[top1] == q_ik
        # hàng xóm SAI gần nhất
        wrong = sim.copy()
        wrong[r_ik[None, :] == q_ik[:, None]] = -1.0
        best_wrong = wrong.max(axis=1)
        # --- tập KHỚP: chỉ phân tử có tham chiếu ở CẢ HAI thư viện -------------
        # Không lọc thì thư viện nào ít tham chiếu hơn sẽ bị phạt oan vì có phân
        # tử không còn tham chiếu nào, chứ không phải vì phổ khó khớp hơn.
        # cùng một tập truy vấn cho cả hai thư viện: phân tử có tham chiếu ở CẢ HAI
        q_mask = np.array([k in both for k in q_ik])
        if q_mask.any():
            matched = {
                "n_queries": int(q_mask.sum()),
                "n_molecules": int(len(set(q_ik[q_mask]))),
                "top1_accuracy": round(float(correct[q_mask].mean()), 4),
                "cosine_best_median": round(float(np.median(best[q_mask])), 4),
                "best_wrong_cosine_median": round(float(np.median(best_wrong[q_mask])), 4),
                "frac_wrong_ge_0.7": round(float((best_wrong[q_mask] >= 0.7).mean()), 4),
            }
        else:
            matched = {}

        report[name] = {
            "n_refs": int(len(refs)),
            "matched_subset": matched,
            "top1_correct": int(correct.sum()),
            "top1_accuracy": round(float(correct.mean()), 4),
            "cosine_best_median": round(float(np.median(best)), 4),
            "best_wrong_cosine_median": round(float(np.median(best_wrong)), 4),
            "frac_wrong_ge_0.7": round(float((best_wrong >= 0.7).mean()), 4),
            "frac_wrong_ge_0.85": round(float((best_wrong >= 0.85).mean()), 4),
        }
        print(f"\n{name}: {report[name]}")

    # --- so CÔNG BẰNG: cân bằng SỐ tham chiếu mỗi phân tử -------------------
    # Thư viện nhiều tham chiếu hơn đương nhiên có hàng xóm gần hơn. Để hỏi đúng
    # "cùng thiết bị có dễ khớp hơn không", mỗi phân tử phải góp số tham chiếu
    # BẰNG NHAU ở hai thư viện.
    n1 = refs_v1.groupby("inchikey14").size()
    n2 = refs_v2.groupby("inchikey14").size()
    common = n1.index.intersection(n2.index)
    nmin = pd.concat([n1.loc[common], n2.loc[common]], axis=1).min(axis=1)
    rng = np.random.default_rng(0)

    def balanced(refs):
        keep = []
        for ik, g in refs[refs.inchikey14.isin(common)].groupby("inchikey14"):
            k = int(nmin[ik])
            if len(g) <= k:
                keep.append(g)
            else:
                keep.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
        return pd.concat(keep, ignore_index=True)

    bal = {}
    for name, refs in (("same_instrument", refs_v1), ("cross_instrument", refs_v2)):
        b = balanced(refs)
        R, nb = matrix(b)
        width = min(nq, nb)
        sim = (Q[:, :width] @ R[:, :width].T).toarray()
        top1 = sim.argmax(axis=1)
        correct = b.inchikey14.to_numpy()[top1] == queries.inchikey14.to_numpy()
        mask = np.array([k in set(b.inchikey14) for k in queries.inchikey14.to_numpy()])
        bal[name] = {
            "n_refs": int(len(b)),
            "refs_per_molecule_median": int(nmin.median()),
            "n_queries": int(mask.sum()),
            "top1_accuracy": round(float(correct[mask].mean()), 4),
            "cosine_best_median": round(float(np.median(sim.max(axis=1)[mask])), 4),
        }
        print(f"\n[cân bằng số] {name}: {bal[name]}")
    report["count_balanced"] = bal

    # --- so trực tiếp: CÙNG phân tử, hai loại tham chiếu -------------------
    # Đây là phép so sạch nhất cho câu "khớp chéo thiết bị có yếu hơn không":
    # cùng một truy vấn, so cosine tốt nhất với tham chiếu timsTOF của CHÍNH nó
    # và với tham chiếu thiết bị khác của CHÍNH nó. Không có hàng xóm sai xen vào.
    Qa, na = matrix(queries)
    Ra, _ = matrix(refs_v1)
    Rb, _ = matrix(refs_v2)
    w = min(na, queries.shape[0] and na)
    sim_a = (Qa[:, :min(na, Ra.shape[1])] @ Ra[:, :min(na, Ra.shape[1])].T).toarray()
    sim_b = (Qa[:, :min(na, Rb.shape[1])] @ Rb[:, :min(na, Rb.shape[1])].T).toarray()
    q_ik = queries.inchikey14.to_numpy()
    own_a = np.full(len(queries), np.nan)
    own_b = np.full(len(queries), np.nan)
    for i, ik in enumerate(q_ik):
        m = refs_v1.inchikey14.to_numpy() == ik
        if m.any():
            own_a[i] = sim_a[i][m].max()
        m = refs_v2.inchikey14.to_numpy() == ik
        if m.any():
            own_b[i] = sim_b[i][m].max()
    both_ok = ~np.isnan(own_a) & ~np.isnan(own_b)
    diff = own_b[both_ok] - own_a[both_ok]
    direct = {
        "n_queries_with_both": int(both_ok.sum()),
        "own_same_instrument_median": round(float(np.median(own_a[both_ok])), 4),
        "own_cross_instrument_median": round(float(np.median(own_b[both_ok])), 4),
        "paired_median_diff": round(float(np.median(diff)), 4),
        "frac_cross_stronger": round(float((diff > 0).mean()), 4),
    }
    print(f"\n[so trực tiếp cùng phân tử] {direct}")
    report["direct_same_molecule"] = direct

    out = HOLD / "instrument_gap.json"
    out.write_text(json.dumps(report, indent=2))
    a = report.get("same_instrument", {})
    b = report.get("cross_instrument", {})
    if a.get("top1_accuracy") is not None and b.get("top1_accuracy") is not None:
        print(f"\nCHÊNH LỆCH top-1: cùng thiết bị {a['top1_accuracy']:.4f} "
              f"vs chéo thiết bị {b['top1_accuracy']:.4f} "
              f"({b['top1_accuracy'] - a['top1_accuracy']:+.4f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
