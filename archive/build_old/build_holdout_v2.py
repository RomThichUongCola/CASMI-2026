"""Holdout v2 — sửa hai khuyết điểm đã đo của holdout v1.

Vì sao có bản này
-----------------
Ba nguồn công khai (thảo luận 756504, 758541 và data card 759109) chỉ ra đúng chỗ
holdout v1 tự lừa mình:

1. **Class 1 phải CHÉO THIẾT BỊ.** Yohann Roux: không thư viện công khai nào chứa
   phổ timsTOF của natural product, nên một ca Class-1 thật luôn so timsTOF với
   thiết bị khác — entropy trung vị ~0,90, so với ~0,99 giữa hai thư viện công
   khai. v1 chỉ bỏ đúng phổ truy vấn nên phần còn lại của phân tử (vẫn timsTOF)
   nằm trong thư viện: ta đang đo Class 1 dễ hơn thực tế. Hệ quả khớp với phép đo
   của ta: veto Class-1 ra −0,0023 và ranker học transfer âm.
2. **Phải có đối chứng "đáp án vắng mặt"** (Sophie, LB 0,367): cùng một đặc trưng
   thư viện cho +0,09…+0,11 khi đáp án có mặt, và −0,07…−0,30 khi vắng mặt, vì 35%
   truy vấn NP có đồng phân SAI với cosine ≥ 0,7. Nhóm FULL của v1 đã là đối chứng
   này ở tầng phổ; phần còn thiếu là bể ứng viên (xem mục Giới hạn).
3. **Thiết bị truy vấn phải khớp test**: data card xác nhận `test.parquet` chỉ có
   `instrument_type = timsTOF` (1.213 phổ / 400 phân tử). v1 đã đúng điểm này.

Thay đổi so với v1
------------------
CHỈ một thay đổi về ngữ nghĩa: với nhóm PART (Class 1), bỏ **toàn bộ dòng timsTOF**
của phân tử khỏi thư viện, chỉ giữ các phổ thiết bị khác làm tham chiếu; loại phân
tử không còn phổ tham chiếu nào. Tên tệp và định dạng giữ nguyên để notebook holdout
không phải sửa: `drop_spectra_part.csv` chỉ là danh sách khóa dài hơn.

Giới hạn đã biết
----------------
Bể ứng viên TĨNH (PubChem/NP catalogue/FPNet trên Kaggle) vẫn chứa cấu trúc đánh
giá — đó là định nghĩa Class 2, không sửa được ở đây. Vì vậy bản này KHÔNG dùng để
chấm Class 2; nó dùng để chấm Class 1 chéo thiết bị và để đo tác động lên Class 1.
Kiểm tra bằng `scripts/diagnose_holdout_400.py`: nếu `base_tail@1` vẫn cao thì đó là
rò rỉ bể, không phải năng lực.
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
OUT = Path("holdout_v2")
NEUTRAL_MIN, NEUTRAL_MAX = 246.0, 439.5
SPECTRA_CAP = 9
PEAK_WEIGHT = 0.25
N_MOLECULES = 400
N_PART = 200
SEED = 20261114
QUERY_INSTRUMENT = "timsTOF"

KEY_COLS = ["inchikey14", "precursor_mz", "adduct", "base_peak_intensity", "num_peaks"]


def make_key(ik, pm, adduct, bpi, npk) -> str:
    return f"{ik}|{pm!r}|{adduct}|{bpi!r}|{int(npk)}"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pf = pq.ParquetFile(TRAIN)
    cols = KEY_COLS + ["instrument_type", "ionization_mode", "normalized_smiles"]
    tr = pd.concat(
        [pf.read_row_group(i, columns=cols).to_pandas()
         for i in range(pf.metadata.num_row_groups)],
        ignore_index=True,
    )
    print(f"train: {len(tr):,} dòng, {tr.inchikey14.nunique():,} phân tử")

    delta = {a: adduct_delta(a) for a in ADDUCTS}
    nm = tr.precursor_mz - tr.adduct.map(delta)
    in_dom = (tr.instrument_type == QUERY_INSTRUMENT) & nm.between(NEUTRAL_MIN, NEUTRAL_MAX)
    print(f"phổ {QUERY_INSTRUMENT} trong cửa sổ khối lượng: {in_dom.sum():,}")

    # --- hai bể ứng viên, rời nhau -----------------------------------------
    n_tims = tr[tr.instrument_type.eq(QUERY_INSTRUMENT)].groupby(tr.inchikey14).size()
    n_other = tr[tr.instrument_type.ne(QUERY_INSTRUMENT)].groupby(tr.inchikey14).size()
    dom_keys = set(tr.loc[in_dom, "inchikey14"])

    part_pool = np.sort(
        np.array([k for k in dom_keys
                  if n_other.get(k, 0) >= 1 and n_tims.get(k, 0) >= 1])
    )
    full_pool = np.sort(np.array([k for k in dom_keys if n_tims.get(k, 0) >= 2]))
    print(f"bể PART (có phổ thiết bị khác): {len(part_pool):,}")
    print(f"bể FULL (>=2 phổ {QUERY_INSTRUMENT}): {len(full_pool):,}")

    rng = np.random.default_rng(SEED)
    if len(part_pool) < N_PART:
        raise SystemExit(f"không đủ phân tử PART: {len(part_pool)} < {N_PART}")
    part_keys = set(rng.choice(part_pool, size=N_PART, replace=False).tolist())
    full_candidates = np.array([k for k in full_pool if k not in part_keys])
    full_keys = set(
        rng.choice(full_candidates, size=min(N_MOLECULES - N_PART, len(full_candidates)),
                   replace=False).tolist()
    )
    print(f"holdout v2: {len(full_keys)} FULL (Class 2) + {len(part_keys)} PART (Class 1)")

    cov_path = ARTIFACTS / "query_coverage.npy"
    cov_pool = np.load(cov_path) if cov_path.is_file() else np.full(1000, 0.5)

    rows = []
    for gid, keys, group in ((0, full_keys, "FULL"), (1, part_keys, "PART")):
        for ik in sorted(keys):
            sub = tr[(tr.inchikey14 == ik) & in_dom]
            if not len(sub):
                continue
            frac = float(rng.choice(cov_pool))
            kq = int(np.clip(round(frac * len(sub)), 1, min(SPECTRA_CAP, len(sub))))
            w = np.power(np.clip(sub.num_peaks.to_numpy(float), 1.0, None), PEAK_WEIGHT)
            sel = set(rng.choice(len(sub), size=kq, replace=False, p=w / w.sum()).tolist())
            for pos, (_, r) in enumerate(sub.iterrows()):
                rows.append({
                    "key": make_key(r.inchikey14, r.precursor_mz, r.adduct,
                                    r.base_peak_intensity, r.num_peaks),
                    "molecule_id": f"v2{gid}_{ik[:8]}",
                    "inchikey14": ik,
                    "group": group,
                    "is_query": bool(pos in sel),
                    "precursor_mz": r.precursor_mz,
                    "adduct": r.adduct,
                    "base_peak_intensity": r.base_peak_intensity,
                    "num_peaks": int(r.num_peaks),
                    "instrument_type": r.instrument_type,
                    "ionization_mode": r.ionization_mode,
                    "normalized_smiles": r.normalized_smiles,
                })
    spec = pd.DataFrame(rows)
    print(f"tổng dòng trong miền: {len(spec):,} | truy vấn: {int(spec.is_query.sum()):,}")

    # --- thư viện phải bỏ gì ------------------------------------------------
    # FULL: mọi dòng của phân tử. PART: MỌI dòng timsTOF (đây là thay đổi của v2).
    drop_mol = pd.DataFrame({"inchikey14": sorted(full_keys)})
    drop_mol.to_csv(OUT / "drop_molecules.csv", index=False)

    part_tims = tr[tr.inchikey14.isin(part_keys) & tr.instrument_type.eq(QUERY_INSTRUMENT)]
    drop_part = pd.DataFrame({
        "key": [make_key(r.inchikey14, r.precursor_mz, r.adduct,
                         r.base_peak_intensity, r.num_peaks)
                for r in part_tims.itertuples()],
    })
    drop_part.to_csv(OUT / "drop_spectra_part.csv", index=False)
    print(f"bỏ khỏi thư viện: {len(drop_mol)} phân tử FULL, "
          f"{len(drop_part):,} phổ timsTOF của PART")

    q = spec[spec.is_query].copy()
    q[["key", "molecule_id", "group"]].to_csv(OUT / "query_keys.csv", index=False)

    truth = q.groupby("molecule_id").agg(
        inchikey14=("inchikey14", "first"),
        group=("group", "first"),
        smiles=("normalized_smiles", "first"),
        n_query=("is_query", "size"),
    ).reset_index()
    truth.to_csv(OUT / "truth.csv", index=False)

    # --- audit tham chiếu còn lại của PART ---------------------------------
    refs = tr[tr.inchikey14.isin(part_keys) & tr.instrument_type.ne(QUERY_INSTRUMENT)]
    audit = refs.groupby(["inchikey14", "instrument_type"]).size().rename("n").reset_index()
    audit.to_csv(OUT / "part_references.csv", index=False)
    per_mol = refs.groupby("inchikey14").size()
    print("\ntham chiếu còn lại cho PART: "
          f"min {per_mol.min()}, trung vị {int(per_mol.median())}, max {per_mol.max()} phổ")
    print("thiết bị tham chiếu hàng đầu:",
          refs.instrument_type.value_counts().head(5).to_dict())

    meta = {
        "seed": SEED,
        "variant": "cross-instrument class 1",
        "n_molecules": int(len(truth)),
        "n_full_class2": int((truth.group == "FULL").sum()),
        "n_part_class1": int((truth.group == "PART").sum()),
        "n_query_spectra": int(spec.is_query.sum()),
        "n_rows_in_domain": int(len(spec)),
        "neutral_mass_window": [NEUTRAL_MIN, NEUTRAL_MAX],
        "peak_weight": PEAK_WEIGHT,
        "spectra_cap": SPECTRA_CAP,
        "query_instrument": QUERY_INSTRUMENT,
        "part_reference_spectra": int(len(refs)),
        "part_reference_min_per_molecule": int(per_mol.min()),
        "part_reference_median_per_molecule": int(per_mol.median()),
        "note": ("FULL = bỏ mọi dòng của phân tử (Class 2). PART = bỏ MỌI dòng timsTOF, "
                 "chỉ giữ phổ thiết bị khác làm tham chiếu (Class 1 chéo thiết bị)."),
        "known_limitation": ("Bể ứng viên tĩnh vẫn chứa cấu trúc đánh giá; không dùng "
                             "bản này để chấm Class 2."),
    }
    (OUT / "spec.json").write_text(json.dumps(meta, indent=2))
    print(f"\n-> {OUT}/")


if __name__ == "__main__":
    main()
