"""Chấm điểm các kênh xếp hạng trên miền truy vấn hình-dạng-test, rồi LƯU LẠI.

Tách phần đắt (chấm điểm) khỏi phần rẻ (chính sách trộn) là điều kiện để quét
được nhiều chính sách trong một đêm. Phần đắt gồm: dựng bể ứng viên theo khối
lượng, tính cosine tốt nhất của từng ứng viên với mọi phổ tham chiếu, và tính
điểm lan truyền tương tự. Phần rẻ chỉ là số học trên hai mảng điểm đã có.

Nhờ vậy `eval_policies.py` quét được hàng chục chính sách trộn trong vài giây,
mỗi chính sách đều có khoảng tin cậy bootstrap bắt cặp.

Ghi ra `artifacts/channel_scores_<tag>.pkl`: danh sách một dict mỗi phân tử.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, "src")
from casmi.analog import bin_spectrum, pairwise_tanimoto, popcount
from casmi.harness import CLASS1, CLASS2, CLASS3
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.retrieval import cosine, prep_spectrum
from casmi.validation import build_test_shaped

ARTIFACTS = Path("artifacts")
TOL_PPM, MAX_REFS = 5.0, 25
# Số hàng xóm lưu lại. Lưu dư rồi quét offline, vì tính lại kênh tương tự tốn
# ~20 phút mỗi cấu hình còn quét lại chỉ tốn vài giây.
STORE_NEIGHBORS = 200


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-molecules", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--mix", default="0.34,0.33,0.33")
    ap.add_argument("--ref-mol-frac", type=float, default=1.0,
                    help="như --ref-frac nhưng thưa theo PHÂN TỬ: mỗi phân tử hoặc "
                         "có MẶT TRỌN VẸN trong thư viện hoặc VẮNG HOÀN TOÀN. Đây "
                         "là mô hình đúng hơn cho 'độ phủ thư viện' — thư viện thật "
                         "hoặc chứa một chất (và mọi phổ của nó) hoặc không. "
                         "--ref-frac thưa theo dòng nên xoá nửa vời từng phân tử.")
    ap.add_argument("--ref-frac", type=float, default=1.0,
                    help="tỉ lệ dòng KHÔNG thuộc phân tử Class 1 được giữ làm tham "
                         "chiếu. Mặc định 1,0. Đặt nhỏ (ví dụ 0,05) để mô phỏng "
                         "thực tế: trong cuộc thi, đại đa số ứng viên PubChem/"
                         "COCONUT KHÔNG có phổ nào trong thư viện train, nên kênh "
                         "cosine không xếp hạng được chúng. Giữ đủ dòng của phân "
                         "tử Class 1 để định nghĩa Class 1 còn đúng.")
    ap.add_argument("--decoys", type=int, default=0,
                    help="số ứng viên NHIỄU không có phổ tham chiếu thêm vào bể. "
                         "Bể mặc định gồm các cấu trúc lấy từ CSDL train, phần lớn "
                         "CÓ phổ tham chiếu — không thực tế, vì trong cuộc thi thật "
                         "đại đa số ứng viên PubChem/COCONUT không có phổ nào trong "
                         "thư viện train. Thêm nhiễu làm bể giống thực tế và phá "
                         "tín hiệu 'không có phổ tham chiếu'.")
    args = ap.parse_args()
    mix = tuple(float(x) for x in args.mix.split(","))

    t0 = time.time()
    store = SpectrumStore.load()
    meta = store.meta
    d = build_test_shaped(meta, n_molecules=args.n_molecules, mix=mix, seed=args.seed)
    h = d.harness
    print(d.describe())

    _ref_rows = h.ref_rows
    if args.ref_mol_frac < 1.0:
        # Bao gồm/loại trừ TRỌN VẸN theo phân tử, trừ phân tử Class 1 luôn được giữ
        # (định nghĩa Class 1 là "có phổ tham chiếu").
        _keys = meta["inchikey14"].to_numpy()[_ref_rows]
        _c1 = set(h.answer_key[h.query_class == CLASS1].tolist())
        _rng2 = np.random.default_rng(args.seed + 777)
        _uniq = np.unique(_keys)
        _keep_mol = _rng2.random(len(_uniq)) < args.ref_mol_frac
        _keep_set = set(_uniq[_keep_mol].tolist()) | _c1
        _ref_rows = _ref_rows[np.fromiter((k in _keep_set for k in _keys),
                                          dtype=bool, count=len(_keys))]
        print(f"thưa theo PHÂN TỬ {args.ref_mol_frac:g}: {len(h.ref_rows):,} -> "
              f"{len(_ref_rows):,} dòng (giữ đủ {len(_c1)} phân tử Class 1)")
    elif args.ref_frac < 1.0:
        _keys = meta["inchikey14"].to_numpy()[_ref_rows]
        _c1 = set(h.answer_key[h.query_class == CLASS1].tolist())
        _keep = np.array([k in _c1 for k in _keys])
        _rng2 = np.random.default_rng(args.seed + 555)
        _keep |= _rng2.random(len(_ref_rows)) < args.ref_frac
        _ref_rows = _ref_rows[_keep]
        print(f"làm thưa tham chiếu: {len(h.ref_rows):,} -> {len(_ref_rows):,} dòng "
              f"(giữ đủ {len(_c1)} phân tử Class 1)")
    ref_index = ReferenceIndex(meta.iloc[_ref_rows], row_ids=_ref_rows)
    db = StructureIndex.from_meta(meta)
    print(f"tham chiếu {len(ref_index):,} cấu trúc | CSDL {len(db):,} | "
          f"giấu {len(h.hidden_keys)}")

    # --- hàng xóm phổ cho kênh lan truyền tương tự ---
    M = sp.load_npz(ARTIFACTS / "analog_bins.npz").tocsr()
    arows = np.load(ARTIFACTS / "analog_rows.npy")
    fps = np.load(ARTIFACTS / "analog_fp.npy")
    valid = np.load(ARTIFACTS / "analog_fp_valid.npy")
    ukeys = np.load(ARTIFACTS / "analog_uniq_keys.npy", allow_pickle=True)
    counts = popcount(fps)
    key_to_fp = {str(k): i for i, k in enumerate(ukeys)}
    neighbor_key = meta["inchikey14"].to_numpy()[arows]
    qset = set(h.query_rows.tolist())
    allowed = ~np.isin(arows, np.fromiter(qset, dtype=np.int64, count=len(qset)))
    print(f"hàng xóm khả dụng: {allowed.sum():,}/{len(allowed):,}")

    q_mass = meta["neutral_mass"].to_numpy()[h.query_rows]
    q_npk = meta["num_peaks"].to_numpy()[h.query_rows]
    q_peaks = [prep_spectrum(*store.peaks(int(r))) for r in h.query_rows]
    q_bins = [bin_spectrum(*store.peaks(int(r))) for r in h.query_rows]

    rcache: dict[int, tuple] = {}

    def ref_peaks(row: int):
        hit = rcache.get(row)
        if hit is None:
            hit = prep_spectrum(*store.peaks(row))
            rcache[row] = hit
        return hit

    rng = np.random.default_rng(args.seed + 991)
    records = []
    n_mol = len(d.mol_keys)
    for mi in range(n_mol):
        rows = np.flatnonzero(d.mol_index == mi)
        true_key = str(h.answer_key[rows[0]])
        cls = int(h.query_class[rows[0]])

        cand: set[str] = set()
        for i in rows:
            m = q_mass[i]
            if np.isfinite(m):
                cand.update(db.keys[db.window(float(m), TOL_PPM)].tolist())
        cand -= h.hidden_keys
        cand_keys = np.array(sorted(cand))

        # Ứng viên nhiễu: cấu trúc CÙNG cửa sổ khối lượng nhưng KHÔNG có phổ tham
        # chiếu. Đây là mô phỏng đúng hơn bể PubChem/COCONUT thật, nơi phần lớn
        # ứng viên không có phổ nào trong thư viện train. Không có bước này thì
        # "ứng viên không có phổ tham chiếu" trỏ thẳng vào đáp án và mọi phép đo
        # Class 2 đều bị thổi phồng.
        if args.decoys > 0 and np.isfinite(q_mass[rows][0]):
            win = db.window(float(q_mass[rows][0]), TOL_PPM)
            win_keys = db.keys[win]
            win_keys = win_keys[~ref_index.has(win_keys)]
            if len(win_keys) > args.decoys:
                win_keys = rng.choice(win_keys, size=args.decoys, replace=False)
            cand_keys = np.union1d(cand_keys, win_keys)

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

        sim = np.zeros(M.shape[0], dtype=np.float32)
        for i in rows:
            idx, val = q_bins[i]
            if idx.size:
                v = np.zeros(M.shape[1], dtype=np.float32)
                v[idx] = val
                sim = np.maximum(sim, M @ v)
        sim = np.where(allowed, sim, -1.0)
        k = min(STORE_NEIGHBORS, len(sim))
        nb = np.argpartition(-sim, k - 1)[:k]
        nb = nb[np.argsort(-sim[nb])]
        nb_sim = sim[nb]
        nb_keys = [str(neighbor_key[j]) for j in nb]

        ana = np.zeros(len(cand_keys), dtype=np.float32)
        cfp = np.zeros((len(cand_keys), fps.shape[1]), dtype=np.uint8)
        cvalid = np.zeros(len(cand_keys), dtype=bool)
        for ci, kk in enumerate(cand_keys):
            fi = key_to_fp.get(kk)
            if fi is not None and valid[fi]:
                cfp[ci] = fps[fi]
                cvalid[ci] = True
        nfi = [key_to_fp[kk] for kk in nb_keys if kk in key_to_fp]
        nfi = [j for j in nfi if valid[j]]
        if nfi and cvalid.any():
            T = pairwise_tanimoto(cfp, popcount(cfp), fps[nfi], counts[nfi])
            ana = T.max(axis=1)
        # Lưu nguyên liệu để tính lại kênh tương tự với số hàng xóm khác.
        cand_fp = np.zeros((len(cand_keys), fps.shape[1]), dtype=np.uint8)
        cand_ok = np.zeros(len(cand_keys), dtype=bool)
        for ci, kk in enumerate(cand_keys):
            fi = key_to_fp.get(kk)
            if fi is not None and valid[fi]:
                cand_fp[ci] = fps[fi]
                cand_ok[ci] = True
        nb_fp = fps[nfi] if nfi else np.zeros((0, fps.shape[1]), dtype=np.uint8)
        nb_count = counts[nfi] if nfi else np.zeros(0, dtype=np.int32)

        # Đặc trưng bằng chứng — đầu vào cho mọi chính sách cổng chặn.
        fin = np.isfinite(cos)
        top = np.sort(cos[fin])[::-1] if fin.any() else np.empty(0)
        aord = np.sort(ana)[::-1] if len(ana) else np.empty(0)
        records.append({
            "mol": mi, "cls": cls, "true_key": true_key,
            "cand_keys": cand_keys, "cos": cos, "ana": ana,
            "n_cand": len(cand_keys),
            "n_decoy": int(sum(1 for k in cand_keys
                               if not bool(ref_index.has(np.array([k]))[0]))),
            "n_cand_with_ref": int(fin.sum()),
            "lib_max": float(top[0]) if len(top) else 0.0,
            "lib_2nd": float(top[1]) if len(top) > 1 else 0.0,
            "lib_3rd": float(top[2]) if len(top) > 2 else 0.0,
            "lib_top10_mean": float(top[:10].mean()) if len(top) else 0.0,
            "ana_max": float(aord[0]) if len(aord) else 0.0,
            "ana_2nd": float(aord[1]) if len(aord) > 1 else 0.0,
            "nb_sim_max": float(nb_sim.max()) if len(nb_sim) else 0.0,
            "nb_sim_5th": float(nb_sim[4]) if len(nb_sim) > 4 else 0.0,
            "cand_fp": cand_fp, "cand_ok": cand_ok,
            "nb_fp": nb_fp, "nb_count": nb_count, "nb_sim": nb_sim,
            "q_n_peaks": int(q_npk[rows].max()),
            "q_n_peaks_list": q_npk[rows].tolist(),
            "q_mass": float(q_mass[rows][0]),
            "n_query_spectra": len(rows),
        })
        if (mi + 1) % 25 == 0:
            print(f"  {mi + 1}/{n_mol} phân tử  ({time.time() - t0:.0f}s)", flush=True)

    out = ARTIFACTS / f"channel_scores_{args.tag}.pkl"
    with out.open("wb") as f:
        pickle.dump({"records": records, "mix": mix, "seed": args.seed,
                     "peak_weight": d.peak_weight, "n_molecules": n_mol}, f)
    print(f"-> {out}  ({time.time() - t0:.0f}s)")

    # Tự kiểm: miền truy vấn có đúng hình dạng đo được từ placeholder không?
    npk = np.concatenate([np.array(r["q_n_peaks_list"]) for r in records])
    nq = np.array([r["n_query_spectra"] for r in records])
    print(f"\nTỰ KIỂM hình dạng truy vấn (so với placeholder):")
    print(f"  số đỉnh TRÊN TỪNG PHỔ: trung vị {np.median(npk):.0f} "
          f"(placeholder 230, nền timsTOF 140)")
    print(f"  phổ/phân tử: trung vị {np.median(nq):.0f} (placeholder 3), "
          f"max {nq.max()} (placeholder 9)")
    print(f"  tỉ lệ phổ vượt trần 200 đỉnh: {(npk > 200).mean():.1%} (placeholder 55,3%)")
    cls = np.array([r["cls"] for r in records])
    print(f"  lớp: 1={int((cls == CLASS1).sum())} 2={int((cls == CLASS2).sum())} "
          f"3={int((cls == CLASS3).sum())}")


if __name__ == "__main__":
    main()
