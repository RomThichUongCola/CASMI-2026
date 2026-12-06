"""Suy ra quy tắc chọn truy vấn của ban tổ chức, tính ĐÚNG TRONG MIỀN truy vấn.

Bản trước của script này (`derive_query_rule.py`) so phổ được giữ với *mọi* phổ
còn lại của cùng phân tử, kể cả phổ ngoài miền (máy khác, ngoài cửa sổ khối
lượng). Nhóm ngoài miền đó rất thưa đỉnh (trung vị 34), nên phép so bị nhiễu và
cho ra chênh lệch số đỉnh 230 so với 66 — sai gấp nhiều lần so với sự thật.

Tính lại chỉ trong miền (timsTOF + khối lượng trung hòa [246; 439,5]):

  - **0 phổ được giữ nằm ngoài miền.** Truy vấn = đúng tập phổ trong miền.
  - Trong miền: 1.818 phổ có, 1.213 được giữ (66,7%).
  - Độ phủ mỗi phân tử: trung vị 0,80; 183/400 phân tử giữ HẾT; chỉ 1 chạm trần 9.
  - Chênh lệch số đỉnh giữ-vs-bỏ trong nội bộ phân tử: KS = 0,098 — **nhẹ**, không
    phải chọn theo chất lượng như bản trước kết luận.

Kết quả ghi vào artifacts/query_domain.json + query_coverage.npy để harness dùng.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import ks_2samp

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta  # noqa: E402

TRAIN = "data/raw/train.parquet"
ARTIFACTS = Path("artifacts")
NEUTRAL_MIN, NEUTRAL_MAX = 246.0, 439.5
SPECTRA_CAP = 9


def main() -> None:
    m = pd.read_csv(ARTIFACTS / "placeholder_matched_rows.csv")
    pk = set(m.inchikey14.dropna().tolist())
    print(f"400 phân tử placeholder, {len(m)} phổ khớp")

    pf = pq.ParquetFile(TRAIN)
    cols = ["inchikey14", "num_peaks", "base_peak_intensity", "instrument_type",
            "precursor_mz", "adduct"]
    parts = []
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i, columns=cols).to_pandas()
        parts.append(t[t.inchikey14.isin(pk)])
    a = pd.concat(parts, ignore_index=True)

    delta = {x: adduct_delta(x) for x in ADDUCTS}
    a["nm"] = a.precursor_mz - a.adduct.map(delta)
    a["in_dom"] = (a.instrument_type == "timsTOF") & a.nm.between(NEUTRAL_MIN, NEUTRAL_MAX)

    cm = Counter(zip(m.inchikey14, m.num_peaks, m.base_peak_intensity))
    kept = np.zeros(len(a), dtype=bool)
    for i, k in enumerate(zip(a.inchikey14, a.num_peaks, a.base_peak_intensity)):
        if cm.get(k, 0) > 0:
            cm[k] -= 1
            kept[i] = True
    a["_kept"] = kept

    print(f"\ntổng {len(a):,} phổ của các phân tử đó | trong miền {a.in_dom.sum():,} "
          f"| giữ {kept.sum():,}")
    outside_kept = int((a._kept & ~a.in_dom).sum())
    print(f"phổ được giữ mà NẰM NGOÀI miền: {outside_kept}")

    sub = a[a.in_dom]
    K, D = sub[sub._kept].num_peaks, sub[~sub._kept].num_peaks
    ks = float(ks_2samp(K, D).statistic) if len(D) else float("nan")
    print(f"\nTRONG MIỀN: giữ n={len(K)} p25={np.percentile(K,25):.0f} "
          f"p50={K.median():.0f} p75={np.percentile(K,75):.0f}")
    print(f"            bỏ  n={len(D)} p25={np.percentile(D,25):.0f} "
          f"p50={D.median():.0f} p75={np.percentile(D,75):.0f}")
    print(f"            KS = {ks:.4f}  (bản tính sai trước đây: 0,349)")

    g = sub.groupby("inchikey14").agg(A=("_kept", "size"), K=("_kept", "sum"))
    g["f"] = g.K / g.A
    print(f"\nđộ phủ mỗi phân tử: mean {g.f.mean():.3f} | "
          f"p25 {g.f.quantile(.25):.3f} | p50 {g.f.median():.3f} | "
          f"p75 {g.f.quantile(.75):.3f}")
    print(f"  giữ hết phổ trong miền: {int((g.f >= 0.999).sum())}/{len(g)}")
    print(f"  chạm trần {SPECTRA_CAP}: {int((g.K == SPECTRA_CAP).sum())}")

    # Nền đúng để so: bể trong miền, không phải toàn bộ timsTOF.
    print(f"\nso với NỀN ĐÚNG (mọi phổ timsTOF trong cửa sổ khối lượng):")
    print(f"  nền  : p50 {sub.num_peaks.median():.0f} | "
          f"tỉ lệ > 200 đỉnh {(sub.num_peaks > 200).mean():.1%}")
    print(f"  truy vấn: p50 {K.median():.0f} | "
          f"tỉ lệ > 200 đỉnh {(K > 200).mean():.1%}")
    print("  (con số '40,2%' trong ghi chép cũ là của TOÀN BỘ timsTOF, "
          "không phải của bể trong cửa sổ — so sai nền)")

    np.save(ARTIFACTS / "query_coverage.npy", g.f.to_numpy())
    spec = {
        "neutral_mass_window": [NEUTRAL_MIN, NEUTRAL_MAX],
        "instrument": "timsTOF",
        "n_molecules": int(len(g)),
        "n_spectra_in_domain": int(len(sub)),
        "n_spectra_kept": int(sub._kept.sum()),
        "coverage_mean": float(g.f.mean()),
        "coverage_median": float(g.f.median()),
        "coverage_p25": float(g.f.quantile(.25)),
        "coverage_p75": float(g.f.quantile(.75)),
        "frac_molecules_keep_all": float((g.f >= 0.999).mean()),
        "spectra_cap": SPECTRA_CAP,
        "ks_kept_vs_dropped_in_domain": ks,
        "kept_n_peaks_p25": float(np.percentile(K, 25)),
        "kept_n_peaks_p50": float(K.median()),
        "kept_n_peaks_p75": float(np.percentile(K, 75)),
        "domain_pool_n_peaks_p50": float(sub.num_peaks.median()),
        "kept_frac_over_200_peaks": float((K > 200).mean()),
        "domain_pool_frac_over_200_peaks": float((sub.num_peaks > 200).mean()),
    }
    (ARTIFACTS / "query_domain.json").write_text(json.dumps(spec, indent=2))
    print(f"\n-> {ARTIFACTS}/query_domain.json và query_coverage.npy")


if __name__ == "__main__":
    main()
