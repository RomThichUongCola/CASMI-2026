"""Tách "dữ liệu hay mô hình": bộ chấm có phân biệt được đồng phân trong cùng công thức?

Câu hỏi
-------
Với một công thức đã đúng và một vũ trụ ứng viên ĐÃ ĐƯỢC LẤP ĐẦY (các đồng phân thật),
bộ chấm dựa trên phổ xếp cấu trúc đúng ở hạng bao nhiêu? Nếu nó xếp cao, thì nút thắt
của Class 3 là **không gian ứng viên trống** (dữ liệu). Nếu nó xếp sâu, thì nút thắt là
**bộ chấm** (mô hình).

Thiết kế
--------
- Vũ trụ = mọi cấu trúc phân biệt trong train có CÙNG công thức với mỏ neo (50-477 đồng phân).
- Truy vấn = phổ thật của mỏ neo (tối đa `--max-spectra`), lấy từ train.parquet.
- Bộ chấm = MetFrag-lite của pipeline (`casmi.frag_rescore.score_molecule`), chấm điểm
  giải thích cường độ, không dùng phổ tham chiếu nên không có rò rỉ.
- Báo hạng của mỏ neo trong vũ trụ, so với mức ngẫu nhiên 1/|vũ trụ|.

Đây là phép đo CHẨN ĐOÁN trong miền train, không phải điểm LB. Nó cố ý bỏ qua khâu sinh
ứng viên để cô lập khâu chấm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from casmi import frag_rescore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--min-class", type=int, default=50)
    ap.add_argument("--n-anchors", type=int, default=200)
    ap.add_argument("--max-spectra", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/isomer_separability")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(args.train)
    meta_cols = ["inchikey14", "molecular_formula", "normalized_smiles", "adduct",
                 "precursor_mz", "ionization_mode", "num_peaks"]

    # --- bảng cấu trúc phân biệt -------------------------------------------
    frames = []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=meta_cols).to_pandas()
        frames.append(t.drop_duplicates("inchikey14")[["inchikey14", "molecular_formula",
                                                       "normalized_smiles"]])
    uni = pd.concat(frames).drop_duplicates("inchikey14")
    sizes = uni.molecular_formula.value_counts()
    big = sizes[sizes >= args.min_class]
    print(f"lớp công thức >= {args.min_class}: {len(big)} lớp, {int(big.sum()):,} cấu trúc")

    by_formula = {f: g.normalized_smiles.tolist() for f, g in uni.groupby("molecular_formula")
                  if len(g) >= args.min_class}
    anchors_pool = uni[uni.molecular_formula.isin(big.index)]
    rng = np.random.default_rng(args.seed)
    anchors = anchors_pool.sample(min(args.n_anchors, len(anchors_pool)), random_state=args.seed)
    wanted = set(anchors.inchikey14)
    print(f"mỏ neo: {len(anchors)}")

    # --- phổ của mỏ neo -----------------------------------------------------
    spectra: dict[str, list[dict]] = {}
    peaks_cols = meta_cols + ["ms2_mzs", "ms2_normalized_intensities"]
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=peaks_cols).to_pandas()
        t = t[t.inchikey14.isin(wanted)]
        for r in t.itertuples():
            spectra.setdefault(r.inchikey14, []).append({
                "mz": np.asarray(r.ms2_mzs, float),
                "it": np.asarray(r.ms2_normalized_intensities, float),
                "prec": float(r.precursor_mz),
                "adduct": str(r.adduct),
                "mode": 1 if str(r.ionization_mode).lower().startswith("pos") else -1,
            })
    print(f"mỏ neo có phổ: {len(spectra)}")

    cache: dict = {}
    diag = {"no_spectra": 0, "no_pairs": 0}
    rows = []
    for r in anchors.itertuples():
        sp = spectra.get(r.inchikey14)
        if not sp:
            diag["no_spectra"] += 1
            continue
        order = np.argsort([-s["mz"].size for s in sp])[: args.max_spectra]
        q = [sp[i] for i in order]
        cands = by_formula[r.molecular_formula]
        if r.normalized_smiles not in cands:
            cands = cands + [r.normalized_smiles]
        scores = frag_rescore.score_molecule(q, cands, cache=cache)
        pairs = [(s, c) for s, c in zip(scores, cands) if s is not None]
        if not pairs:
            diag["no_pairs"] += 1
            if diag["no_pairs"] <= 2:
                print(f"  [diag] {r.inchikey14}: {len(cands)} ứng viên, "
                      f"{sum(1 for x in scores if x is None)} None, q={len(q)} phổ")
            continue
        pairs.sort(key=lambda x: -x[0])
        rank = next((i + 1 for i, (_, c) in enumerate(pairs) if c == r.normalized_smiles), None)
        rows.append(dict(inchikey14=r.inchikey14, formula=r.molecular_formula,
                         universe=len(cands), scored=len(pairs), rank=rank,
                         top_score=pairs[0][0], own_score=next(
                             (s for s, c in pairs if c == r.normalized_smiles), None)))
    print(f"  chẩn đoán: {diag}")
    d = pd.DataFrame(rows)
    if not len(d):
        raise SystemExit("không chấm được ca nào")
    d["chance"] = 1.0 / d.universe.clip(lower=1)
    d["percentile"] = 1.0 - (d["rank"] - 1) / d.universe.clip(lower=1)
    d.to_csv(out / "per_anchor.csv", index=False)

    report = {
        "anchors": int(len(d)),
        "min_class": args.min_class,
        "universe_median": int(d.universe.median()),
        "rank_median": float(d["rank"].median()),
        "chance_top1": round(float(d.chance.median()), 5),
        "top1": round(float((d["rank"] == 1).mean()), 4),
        "top5": round(float((d["rank"] <= 5).mean()), 4),
        "top10": round(float((d["rank"] <= 10).mean()), 4),
        "top25": round(float((d["rank"] <= 25).mean()), 4),
        "percentile_median": round(float(d.percentile.median()), 4),
        "own_score_median": round(float(d.own_score.median()), 4),
        "top_score_median": round(float(d.top_score.median()), 4),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"\n-> {out/'report.json'}")


if __name__ == "__main__":
    main()
