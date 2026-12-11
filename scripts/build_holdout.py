"""Dựng holdout đầu-cuối để chấm chính notebook, không phải chấm kênh rời rạc.

Vì sao cần: harness cục bộ chỉ đo được các kênh truy hồi (cosine, lan truyền
tương tự). Toàn bộ phần còn lại của pipeline — FPNet, ranker LightGBM, kênh
PubChem, mô phỏng ICEBERG/GLACIER, MetFrag-lite, và tầng trộn — không đo được ở
máy cục bộ vì cần GPU và các dataset đóng gói sẵn. Cách duy nhất đo chúng là cho
notebook chạy trên một tập mà TA biết đáp án.

Cách làm: lấy 400 phân tử từ chính train, bỏ phổ của chúng khỏi thư viện, rồi
đưa chúng vào như thể là tập test. Notebook không cần sửa gì ngoài ô đổi đường
dẫn đầu vào — cả hai engine đều đọc `train.parquet` và `test.parquet` qua biến
`COMP` (xem bản đồ notebook trong docs/nhat-ky.md).

Hai nhóm, để một lần chạy đo được cả hai lớp:

  FULL (200 phân tử) — bỏ TOÀN BỘ dòng của phân tử khỏi train. Cấu trúc vẫn còn
    trong COCONUT/ChEBI/PubChem nhưng không còn trong phần train của bể ứng viên,
    và không còn phổ tham chiếu nào. Đây là **Class 2**.
  PART (200 phân tử) — chỉ bỏ đúng các phổ làm truy vấn, giữ phần còn lại làm
    tham chiếu. Đây là **Class 1**.

Vì chọn theo khóa ghép chứ không theo chỉ số dòng, notebook không phụ thuộc thứ
tự đọc file. Khóa ghép: inchikey14 + precursor_mz + adduct + base_peak_intensity
+ num_peaks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta  # noqa: E402

TRAIN = "data/raw/train.parquet"
ARTIFACTS = Path("artifacts")
OUT = Path("data/holdout")
NEUTRAL_MIN, NEUTRAL_MAX = 246.0, 439.5
SPECTRA_CAP = 9
PEAK_WEIGHT = 0.25
N_MOLECULES = 400
N_FULL = 200
SEED = 20261017

KEY_COLS = ["inchikey14", "precursor_mz", "adduct", "base_peak_intensity", "num_peaks"]


def make_key(ik, pm, adduct, bpi, npk) -> str:
    """Khóa ghép khớp chính xác: repr của float64 round-trip qua CSV nguyên vẹn."""
    return f"{ik}|{pm!r}|{adduct}|{bpi!r}|{int(npk)}"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pf = pq.ParquetFile(TRAIN)
    cols = KEY_COLS + ["instrument_type", "ionization_mode", "normalized_smiles",
                       "collision_energy_orig"]
    parts = []
    for i in range(pf.metadata.num_row_groups):
        parts.append(pf.read_row_group(i, columns=cols).to_pandas())
    tr = pd.concat(parts, ignore_index=True)
    print(f"train: {len(tr):,} dòng")

    delta = {a: adduct_delta(a) for a in ADDUCTS}
    nm = tr.precursor_mz - tr.adduct.map(delta)
    in_dom = (tr.instrument_type == "timsTOF") & nm.between(NEUTRAL_MIN, NEUTRAL_MAX)
    tr["_nm"] = nm
    tr["_in_dom"] = in_dom
    print(f"phổ trong miền: {in_dom.sum():,}")

    cnt = tr.loc[in_dom, "inchikey14"].value_counts()
    eligible = np.sort(cnt[cnt >= 2].index.to_numpy())
    print(f"phân tử đủ điều kiện: {len(eligible):,}")

    rng = np.random.default_rng(SEED)
    chosen = rng.choice(eligible, size=min(N_MOLECULES, len(eligible)), replace=False)
    chosen = np.sort(chosen)
    full_keys = set(chosen[:N_FULL].tolist())
    part_keys = set(chosen[N_FULL:].tolist())
    print(f"holdout: {len(full_keys)} FULL (Class 2) + {len(part_keys)} PART (Class 1)")

    cov_pool = np.load(ARTIFACTS / "query_coverage.npy")

    rows = []
    for gid, keys, group in ((0, full_keys, "FULL"), (1, part_keys, "PART")):
        for ik in sorted(keys):
            sub = tr[(tr.inchikey14 == ik) & tr._in_dom]
            if len(sub) < 2:
                continue
            frac = float(rng.choice(cov_pool))
            kq = int(np.clip(round(frac * len(sub)), 1, min(SPECTRA_CAP, len(sub))))
            w = np.power(np.clip(sub.num_peaks.to_numpy(float), 1.0, None), PEAK_WEIGHT)
            sel = rng.choice(len(sub), size=kq, replace=False, p=w / w.sum())
            for pos, (_, r) in enumerate(sub.iterrows()):
                rows.append({
                    "key": make_key(r.inchikey14, r.precursor_mz, r.adduct,
                                    r.base_peak_intensity, r.num_peaks),
                    "molecule_id": f"h{gid}_{ik[:8]}",
                    "inchikey14": ik,
                    "group": group,
                    "is_query": bool(pos in set(sel.tolist())),
                    "precursor_mz": r.precursor_mz,
                    "adduct": r.adduct,
                    "base_peak_intensity": r.base_peak_intensity,
                    "num_peaks": int(r.num_peaks),
                    "instrument_type": r.instrument_type,
                    "ionization_mode": r.ionization_mode,
                    "normalized_smiles": r.normalized_smiles,
                })
    spec = pd.DataFrame(rows)
    print(f"\ntổng dòng trong miền của holdout: {len(spec):,} "
          f"| truy vấn: {int(spec.is_query.sum()):,}")

    # Bảng cho notebook: dòng nào bỏ khỏi train, dòng nào làm truy vấn.
    drop_mol = pd.DataFrame({"inchikey14": sorted(full_keys)})
    drop_mol.to_csv(OUT / "drop_molecules.csv", index=False)

    q = spec[spec.is_query].copy()
    # Khóa dạng chuỗi dựng bằng repr(float) nên khớp CHÍNH XÁC ở cả hai phía,
    # không phụ thuộc định dạng CSV hay thứ tự đọc file.
    q[["key", "molecule_id", "group"]].to_csv(OUT / "query_keys.csv", index=False)
    # CHỈ bỏ các phổ làm truy vấn của nhóm PART; phần còn lại của phân tử vẫn
    # nằm trong thư viện — đó chính là định nghĩa Class 1.
    q[q.group == "PART"][["key"]].to_csv(OUT / "drop_spectra_part.csv", index=False)

    truth = spec[spec.is_query].groupby("molecule_id").agg(
        inchikey14=("inchikey14", "first"),
        group=("group", "first"),
        smiles=("normalized_smiles", "first"),
        n_query=("is_query", "size"),
    ).reset_index()
    truth.to_csv(OUT / "truth.csv", index=False)

    print(f"phân tử trong bảng đáp án: {len(truth)}")
    print(truth.groupby("group").agg(n=("molecule_id", "size"),
                                     n_query=("n_query", "sum")).to_string())

    meta = {
        "seed": SEED,
        "n_molecules": int(len(truth)),
        "n_full_class2": int((truth.group == "FULL").sum()),
        "n_part_class1": int((truth.group == "PART").sum()),
        "n_query_spectra": int(spec.is_query.sum()),
        "n_rows_in_domain": int(len(spec)),
        "neutral_mass_window": [NEUTRAL_MIN, NEUTRAL_MAX],
        "peak_weight": PEAK_WEIGHT,
        "spectra_cap": SPECTRA_CAP,
        "note": "FULL = bỏ mọi dòng của phân tử khỏi train (Class 2). "
                "PART = chỉ bỏ phổ truy vấn (Class 1).",
    }
    (OUT / "spec.json").write_text(json.dumps(meta, indent=2))
    print(f"\n-> {OUT}/ (drop_molecules.csv, drop_spectra_part.csv, query_keys.csv, "
          f"truth.csv, spec.json)")


if __name__ == "__main__":
    main()
