"""Đo kênh lan truyền tương tự trên harness ba lớp, riêng và khi trộn với cosine.

Câu hỏi trung tâm: kênh này có kéo Class 2 từ 0,0000 lên khác 0 không? Nếu có,
đó là thứ đáng đưa vào notebook; nếu không, ta vừa tiết kiệm một lượt nộp.

Trộn theo reciprocal rank fusion, cùng dạng mà notebook đang dùng ở `fuse2`:
    score = 1/(KRR + r_cosine) + W/(KRR + r_analog)
"""

from __future__ import annotations

import argparse, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, "src")
from casmi.analog import bin_spectrum, pairwise_tanimoto, popcount
from casmi.harness import CLASS1, CLASS2, CLASS3, build, evaluate
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.retrieval import cosine, prep_spectrum

TOL_PPM, MAX_REFS, TOP_NEIGHBORS, KRR = 5.0, 25, 50, 3.0
TAUS = (0.3, 0.5, 0.7, 0.9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--w-analog", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    store = SpectrumStore.load()
    meta = store.meta
    h = build(meta, n_molecules=3 * args.per_class, mix=(1/3, 1/3, 1/3), seed=args.seed)
    print(h.describe())

    ref_index = ReferenceIndex(meta.iloc[h.ref_rows], row_ids=h.ref_rows)
    db = StructureIndex.from_meta(meta)

    print("nạp cache analog...")
    M = sp.load_npz("artifacts/analog_bins.npz").tocsr()
    arows = np.load("artifacts/analog_rows.npy")
    fps = np.load("artifacts/analog_fp.npy")
    valid = np.load("artifacts/analog_fp_valid.npy")
    ukeys = np.load("artifacts/analog_uniq_keys.npy", allow_pickle=True)
    counts = popcount(fps)
    key_to_fp = {str(k): i for i, k in enumerate(ukeys)}
    neighbor_key = meta["inchikey14"].to_numpy()[arows]

    # Phổ nào được phép làm hàng xóm: mọi phổ timsTOF trừ phổ truy vấn.
    allowed = np.ones(len(arows), dtype=bool)
    qset = set(h.query_rows.tolist())
    for i, r in enumerate(arows):
        if int(r) in qset:
            allowed[i] = False
    print(f"  hàng xóm khả dụng: {allowed.sum():,}/{len(allowed):,}")

    # Fingerprint của toàn bộ cấu trúc trong CSDL, tra theo khóa.

    q_mass = meta["neutral_mass"].to_numpy()[h.query_rows]
    q_mol = pd.factorize(h.answer_key)[0]
    q_peaks = [prep_spectrum(*store.peaks(int(r))) for r in h.query_rows]
    q_bins = [bin_spectrum(*store.peaks(int(r))) for r in h.query_rows]

    rcache: dict[int, tuple] = {}

    def ref_peaks(row: int):
        hit = rcache.get(row)
        if hit is None:
            hit = prep_spectrum(*store.peaks(row))
            rcache[row] = hit
        return hit

    def score_molecule(rows: np.ndarray, true_key: str):
        """Trả về (rank_cosine, rank_analog) của đáp án."""
        cand: set[str] = set()
        for i in rows:
            m = q_mass[i]
            if np.isfinite(m):
                cand.update(db.keys[db.window(float(m), TOL_PPM)].tolist())
        cand -= h.hidden_keys
        if not cand:
            return None, None, None, None, None
        cand_keys = np.array(sorted(cand))

        # --- kênh cosine ---
        cos = np.full(len(cand_keys), -np.inf)
        for ci in np.flatnonzero(ref_index.has(cand_keys)):
            best = 0.0
            for r in ref_index.rows(cand_keys[ci])[:MAX_REFS]:
                bm, bi = ref_peaks(int(r))
                for i in rows:
                    am, ai = q_peaks[i]
                    c = cosine(am, ai, bm, bi, tol_da=0.01)
                    if c > best:
                        best = c
            cos[ci] = best

        # --- kênh lan truyền tương tự ---
        sim = np.zeros(M.shape[0], dtype=np.float32)
        for i in rows:
            idx, val = q_bins[i]
            if idx.size:
                v = np.zeros(M.shape[1], dtype=np.float32)
                v[idx] = val
                sim = np.maximum(sim, M @ v)
        sim = np.where(allowed, sim, -1.0)
        k = min(TOP_NEIGHBORS, len(sim))
        nb = np.argpartition(-sim, k - 1)[:k]
        nb = nb[np.argsort(-sim[nb])]
        nb_keys = [str(neighbor_key[j]) for j in nb]

        ana = np.zeros(len(cand_keys), dtype=np.float32)
        cfp = np.zeros((len(cand_keys), fps.shape[1]), dtype=np.uint8)
        cvalid = np.zeros(len(cand_keys), dtype=bool)
        for ci, k_ in enumerate(cand_keys):
            fi = key_to_fp.get(k_)
            if fi is not None and valid[fi]:
                cfp[ci] = fps[fi]
                cvalid[ci] = True
        nfi = [key_to_fp[k_] for k_ in nb_keys if k_ in key_to_fp]
        nfi = [j for j in nfi if valid[j]]
        if nfi and cvalid.any():
            nfp = fps[nfi]
            T = pairwise_tanimoto(cfp, popcount(cfp), nfp, counts[nfi])
            ana = T.max(axis=1)

        def rank_of(scores):
            order = np.argsort(-scores, kind="stable")
            pos = np.flatnonzero(cand_keys[order] == true_key)
            if pos.size == 0 or not np.isfinite(scores[cand_keys == true_key][0]) \
               or scores[cand_keys == true_key][0] <= -np.inf:
                return None
            return int(pos[0]) + 1

        return rank_of(cos), rank_of(ana), cos, ana, cand_keys

    print("chấm điểm...")
    out = {"cos": [], "ana": [], "fuse": []}
    classes = []
    for mi in range(q_mol.max() + 1):
        rows = np.flatnonzero(q_mol == mi)
        true_key = h.answer_key[rows[0]]
        classes.append(int(h.query_class[rows[0]]))
        r_cos, r_ana, cos, ana, ck = score_molecule(rows, true_key)
        out["cos"].append(r_cos)
        out["ana"].append(r_ana)
        if cos is None:
            # Ghi đủ cho MỌI chính sách, nếu không các mảng sẽ lệch độ dài.
            out["fuse"].append(None)
            for tau in TAUS:
                out.setdefault(f"gate{tau:.1f}", []).append(None)
            continue
        # Chỉ ứng viên THỰC SỰ có mặt trong một danh sách mới được cộng điểm
        # của danh sách đó. Ứng viên không có phổ tham chiếu (cosine -inf) mà
        # vẫn được gán thứ hạng sẽ làm nhiễu phép trộn — với phân tử Class 2,
        # mọi ứng viên đều rơi vào trường hợp đó.
        oc = np.argsort(-cos, kind="stable")
        oa = np.argsort(-ana, kind="stable")
        rc = np.full(len(ck), np.inf); rc[oc] = np.arange(1, len(ck) + 1)
        ra = np.full(len(ck), np.inf); ra[oa] = np.arange(1, len(ck) + 1)
        rc[~np.isfinite(cos)] = np.inf
        term_a = np.where(np.isfinite(ra), args.w_analog / (KRR + ra), 0.0)
        term_c = np.where(np.isfinite(rc), 1.0 / (KRR + rc), 0.0)
        best_cos = float(cos[np.isfinite(cos)].max()) if np.isfinite(cos).any() else 0.0

        def rank_with(scores):
            q = np.flatnonzero(ck[np.argsort(-scores, kind="stable")] == true_key)
            return int(q[0]) + 1 if q.size else None

        out["fuse"].append(rank_with(term_c + term_a))
        # Cổng chặn: chỉ dùng kênh cosine khi có bằng chứng thư viện đủ mạnh.
        # Đây là cách notebook đang làm với lib_max, và là giả thuyết cần kiểm.
        for tau in TAUS:
            key = f"gate{tau:.1f}"
            out.setdefault(key, []).append(
                rank_with(term_c + term_a) if best_cos >= tau else rank_with(term_a)
            )

    classes = np.array(classes)

    def mrr(ranks):
        r = np.array([np.nan if x is None else x for x in ranks], dtype=float)
        rr = np.where(np.isnan(r) | (r > 25), 0.0, 1.0 / np.clip(np.nan_to_num(r, nan=1), 1, 25))
        return rr

    print(f"\n=== MRR THEO LỚP ({time.time()-t0:.0f}s) ===")
    print(f"{'kênh':>22} {'Class 1':>10} {'Class 2':>10} {'Class 3':>10} {'tổng':>8}")
    policies = [("cosine (hiện có)", out["cos"]),
                ("lan truyền tương tự", out["ana"]),
                (f"trộn RRF đều (W={args.w_analog})", out["fuse"])]
    policies += [(f"trộn có cổng tau={t:.1f}", out[f"gate{t:.1f}"]) for t in TAUS]
    for name, ranks in policies:
        rr = mrr(ranks)
        row = [rr[classes == c].mean() if (classes == c).any() else float("nan")
               for c in (CLASS1, CLASS2, CLASS3)]
        print(f"{name:>22} {row[0]:>10.4f} {row[1]:>10.4f} {row[2]:>10.4f} {rr.mean():>8.4f}")
    print(f"\n-> xong ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
