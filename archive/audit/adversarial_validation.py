"""Adversarial validation cho CASMI 2026.

Ba câu hỏi, ba thực nghiệm:

  AV-1  test (placeholder) vs một mẫu ngẫu nhiên của train.
        AUC ~ 0,5 nghĩa là placeholder là mẫu ngẫu nhiên đều của train; AUC cao
        nghĩa là ban tổ chức đã chọn một *vùng* nào đó của train.

  AV-2  test vs tập con timsTOF của train.
        Khử khác biệt do máy đo, câu hỏi còn lại là: ngoài timsTOF, ban tổ chức
        còn lọc theo tiêu chí gì (khối lượng, adduct, năng lượng va chạm...).

  AV-3  trong train: timsTOF vs các máy khác.
        Cho biết đặc trưng nào đóng dấu *nguồn dữ liệu* chứ không phải hóa học —
        những đặc trưng đó không được dùng làm tín hiệu xếp hạng.

  AV-4  trong train: dòng qua bộ lọc vs dòng bị loại.
        Đo xem `filter_mask` có tạo ra thiên lệch chọn mẫu không, tức là liệu
        tập đánh giá cục bộ có đại diện cho tập truy vấn thật hay không.

Chỉ dùng các cột có mặt ở CẢ train và test (adversarial validation chỉ có nghĩa
khi hai bên cùng không gian đặc trưng). `ingest_lib`, công thức, SMILES,
`precursor_error_ppm` là cột riêng của train nên bị loại khỏi AV-1/AV-2.

Kết quả ghi vào artifacts/adversarial_*.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from casmi.data import MAX_ABS_PPM, MAX_MZ, MIN_MZ, MIN_PEAKS, filter_mask  # noqa: E402

TRAIN = "data/raw/train.parquet"
TEST = "data/raw/test.parquet"
ARTIFACTS = Path("artifacts")

N_TRAIN_SAMPLE = 150_000
SEED = 0

# Cột vô hướng dùng chung cho cả hai tập.
SHARED_SCALARS = [
    "precursor_mz",
    "base_peak_intensity",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "collision_energy_orig",
    "collision_energy_orig_units",
]
# Cột chỉ có ở train, dùng cho AV-3/AV-4.
TRAIN_ONLY = ["ingest_lib", "precursor_error_ppm", "num_peaks"]
# Chỉ để định danh phân tử khi dựng nền theo mức phân tử, không bao giờ làm đặc trưng.
ID_COLS = ["inchikey14"]

CAT_FEATURES = [
    "adduct",
    "ionization_mode",
    "instrument_type",
    "collision_energy_orig_units",
    "ce_orig_bucket",
]


def _peak_stats(mzs, intens) -> dict:
    """Thống kê mô tả phổ. `mzs`/`intens` là mảng numpy của một phổ."""
    n = len(mzs)
    if n == 0:
        return dict(
            n_peaks=0, mz_min=np.nan, mz_max=np.nan, mz_mean=np.nan, mz_std=np.nan,
            mz_span=np.nan, mz_median=np.nan, mz_base=np.nan, mz_gap_mean=np.nan,
            int_sum=np.nan, int_top5_frac=np.nan, n_peaks_above_1pct=np.nan,
            n_peaks_above_10pct=np.nan, precursor_minus_base_peak=np.nan,
        )
    m = np.asarray(mzs, dtype=np.float64)
    i = np.asarray(intens, dtype=np.float64)
    order = np.argsort(m)
    m, i = m[order], i[order]
    k = max(1, min(5, n))
    top = np.sort(i)[-k:]
    gaps = np.diff(m)
    return dict(
        n_peaks=n,
        mz_min=float(m[0]),
        mz_max=float(m[-1]),
        mz_mean=float(m.mean()),
        mz_std=float(m.std()),
        mz_span=float(m[-1] - m[0]),
        mz_median=float(np.median(m)),
        mz_base=float(m[int(np.argmax(i))]),
        mz_gap_mean=float(gaps.mean()) if len(gaps) else np.nan,
        int_sum=float(i.sum()),
        int_top5_frac=float(top.sum() / i.sum()) if i.sum() > 0 else np.nan,
        n_peaks_above_1pct=int((i >= 0.01).sum()),
        n_peaks_above_10pct=int((i >= 0.10).sum()),
        precursor_minus_base_peak=np.nan,  # điền sau, cần precursor_mz
    )


def _ce_stats(ce) -> dict:
    if ce is None or len(ce) == 0:
        return dict(ce_n=0, ce_mean=np.nan, ce_min=np.nan, ce_max=np.nan, ce_span=np.nan)
    a = np.asarray(ce, dtype=np.float64)
    return dict(
        ce_n=len(a), ce_mean=float(a.mean()),
        ce_min=float(a.min()), ce_max=float(a.max()), ce_span=float(a.max() - a.min()),
    )


def _ce_bucket(s: pd.Series) -> pd.Series:
    """Gom `collision_energy_orig` (chuỗi tự do) về vài nhóm thô."""
    t = s.fillna("").astype(str)

    def f(x: str) -> str:
        if x == "" or x.lower() in {"nan", "none"}:
            return "unknown"
        head = x.split(",")[0].strip()
        num = ""
        for ch in head:
            if ch.isdigit() or ch == ".":
                num += ch
            elif num:
                break
        try:
            v = float(num)
        except ValueError:
            return "nonnumeric"
        if v < 15:
            return "lt15"
        if v < 30:
            return "15_30"
        if v < 50:
            return "30_50"
        return "ge50"

    return t.map(f)


def features_from_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng dùng chung train/test cho một khối dòng."""
    rows = []
    mzs_col = chunk["ms2_mzs"].to_numpy()
    int_col = chunk["ms2_normalized_intensities"].to_numpy()
    ce_col = (
        chunk["collision_energy_ev"].to_numpy()
        if "collision_energy_ev" in chunk.columns
        else [None] * len(chunk)
    )
    prec = chunk["precursor_mz"].to_numpy()
    for j in range(len(chunk)):
        d = _peak_stats(mzs_col[j], int_col[j])
        d.update(_ce_stats(ce_col[j]))
        d["precursor_minus_base_peak"] = (
            float(prec[j] - d["mz_base"]) if np.isfinite(d["mz_base"]) else np.nan
        )
        rows.append(d)

    out = pd.DataFrame(rows, index=chunk.index)
    for c in SHARED_SCALARS:
        out[c] = chunk[c].to_numpy()
    # Cột riêng của train: chỉ dùng cho AV-3 (trong nội bộ train), không dùng
    # cho AV-1/AV-2 vì test không có chúng.
    for c in TRAIN_ONLY + ID_COLS:
        if c in chunk.columns:
            out[c] = chunk[c].to_numpy()
    out["log_base_peak_intensity"] = np.log1p(
        chunk["base_peak_intensity"].clip(lower=0).to_numpy()
    )
    out["ce_orig_bucket"] = _ce_bucket(chunk["collision_energy_orig"]).to_numpy()
    return out


def build_test_features() -> pd.DataFrame:
    df = pq.ParquetFile(TEST).read().to_pandas()
    f = features_from_chunk(df)
    f["is_test"] = 1
    return f


def build_train_features(n_sample: int, seed: int) -> pd.DataFrame:
    """Mẫu ngẫu nhiên đều trên toàn bộ train, kèm cột riêng của train."""
    pf = pq.ParquetFile(TRAIN)
    rng = np.random.default_rng(seed)
    n_rg = pf.metadata.num_row_groups
    per_rg = int(np.ceil(n_sample / n_rg))
    cols = SHARED_SCALARS + TRAIN_ONLY + ID_COLS + [
        "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
    ]
    parts = []
    for i in range(n_rg):
        t = pf.read_row_group(i, columns=cols).to_pandas()
        k = min(per_rg, len(t))
        idx = rng.choice(len(t), size=k, replace=False)
        parts.append(features_from_chunk(t.iloc[idx].reset_index(drop=True)))
        print(f"  row group {i + 1}/{n_rg}: lấy {k:,} dòng", flush=True)
    f = pd.concat(parts, ignore_index=True)
    f["is_test"] = 0
    return f


def run_av(
    name: str, pos: pd.DataFrame, neg: pd.DataFrame, feat_cols: list[str],
    cats: list[str], note: str = "",
) -> dict:
    """Huấn luyện bộ phân biệt hai nhóm, trả về AUC và độ quan trọng đặc trưng."""
    X = pd.concat([pos[feat_cols], neg[feat_cols]], ignore_index=True)
    y = np.r_[np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)]
    cat_idx = [feat_cols.index(c) for c in cats if c in feat_cols]
    # HistGradientBoosting yêu cầu categorical mã hóa thành số nguyên.
    for c in cats:
        if c in feat_cols:
            codes = pd.Categorical(X[c].astype(str)).codes.astype(np.float64)
            X[c] = codes

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
        categorical_features=cat_idx, random_state=SEED,
    )
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, p)

    sub = np.random.default_rng(SEED).choice(len(Xte), size=min(20000, len(Xte)), replace=False)
    pi = permutation_importance(
        clf, Xte.iloc[sub], yte[sub], scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=-1
    )
    imp = pd.DataFrame({
        "experiment": name, "feature": feat_cols,
        "auc_drop_mean": pi.importances_mean, "auc_drop_std": pi.importances_std,
    }).sort_values("auc_drop_mean", ascending=False)

    print(f"\n=== {name} ===")
    if note:
        print(f"  {note}")
    print(f"  n_pos={len(pos):,}  n_neg={len(neg):,}  AUC = {auc:.4f}")
    print(f"  AUC cao nhất khi hoán vị từng đặc trưng (mức sụt):")
    for _, r in imp.head(8).iterrows():
        print(f"    {r.feature:<32s} {r.auc_drop_mean:+.4f}")
    return {"name": name, "n_pos": len(pos), "n_neg": len(neg), "auc": auc, "importance": imp}


def train_scalar_pass() -> pd.DataFrame:
    """Lượt đọc chỉ cột vô hướng của toàn bộ train.

    Đủ để đếm số phổ mỗi phân tử — câu hỏi mà mẫu 150k dòng không trả lời được
    vì phép lấy mẫu làm thưa số đếm.
    """
    pf = pq.ParquetFile(TRAIN)
    cols = [
        "inchikey14", "ingest_lib", "instrument_type", "precursor_mz",
        "adduct", "ionization_mode", "collision_energy_orig_units",
    ]
    parts = []
    for i in range(pf.metadata.num_row_groups):
        parts.append(pf.read_row_group(i, columns=cols).to_pandas())
    return pd.concat(parts, ignore_index=True)


def query_domain_profile(train_f: pd.DataFrame, test_f: pd.DataFrame,
                         all_train: pd.DataFrame) -> None:
    """AV-4: mô tả định lượng miền truy vấn mà placeholder phác ra.

    Không phải phân loại mà là so khớp phân phối: placeholder nằm ở đâu trong
    không gian đặc trưng của train, và tập con nào của train mới là "nền" đúng
    để so sánh.
    """
    from scipy.stats import ks_2samp

    lo, hi = test_f.precursor_mz.min(), test_f.precursor_mz.max()
    bg = train_f[(train_f.instrument_type == "timsTOF")
                 & train_f.precursor_mz.between(lo, hi)]
    print("\n=== AV-4 miền truy vấn ===")
    print(f"  cửa sổ precursor_mz của placeholder: [{lo:.2f}, {hi:.2f}]")
    print(f"  nền so sánh (train timsTOF trong cửa sổ): {len(bg):,} dòng")
    print(f"  tỉ lệ train nằm trong cửa sổ này: "
          f"{len(bg) / len(train_f) * 100:.2f}% (trên mẫu {len(train_f):,})")

    rows = []
    num_feats = [
        "precursor_mz", "log_base_peak_intensity", "n_peaks", "mz_max", "mz_span",
        "mz_median", "mz_base", "mz_mean", "mz_std", "mz_gap_mean", "int_sum",
        "int_top5_frac", "n_peaks_above_1pct", "n_peaks_above_10pct",
        "precursor_minus_base_peak", "ce_n",
    ]
    print(f"  {'đặc trưng':<28s} {'trung vị test':>13s} {'trung vị nền':>13s} {'KS':>7s}")
    for c in num_feats:
        a = test_f[c].dropna().to_numpy()
        b = bg[c].dropna().to_numpy()
        if len(a) < 2 or len(b) < 2:
            continue
        ks = ks_2samp(a, b).statistic
        print(f"  {c:<28s} {np.median(a):>13.4f} {np.median(b):>13.4f} {ks:>7.3f}")
        rows.append({"kind": "numeric", "name": c, "median_test": float(np.median(a)),
                     "median_bg": float(np.median(b)), "ks": float(ks)})

    for c in ["adduct", "ionization_mode", "collision_energy_orig_units"]:
        print(f"\n  {c}:")
        a = test_f[c].value_counts(normalize=True)
        b = bg[c].value_counts(normalize=True)
        keys = sorted(set(a.index) | set(b.index))
        for k in keys:
            pa, pb = float(a.get(k, 0.0)), float(b.get(k, 0.0))
            print(f"    {str(k):<18s} test {pa:6.3f}   nền {pb:6.3f}   lệch {pa - pb:+.3f}")
            rows.append({"kind": "categorical", "name": f"{c}={k}",
                         "median_test": pa, "median_bg": pb, "ks": np.nan})

    # Cửa sổ mà chỉ mục tham chiếu của ta có thể phục vụ được.
    inside_mz = test_f.precursor_mz.between(MIN_MZ, MAX_MZ).mean()
    inside_pk = (test_f.n_peaks >= MIN_PEAKS).mean()
    print(f"\n  phổ placeholder nằm trong cửa sổ m/z [{MIN_MZ:.0f}, {MAX_MZ:.0f}]: "
          f"{inside_mz * 100:.2f}%")
    print(f"  phổ placeholder có >= {MIN_PEAKS} đỉnh: {inside_pk * 100:.2f}%")
    print(f"  (không kiểm được |ppm| <= {MAX_ABS_PPM:.0f} vì test thiếu "
          f"precursor_error_ppm và công thức)")
    rows.append({"kind": "coverage", "name": "test trong cửa sổ m/z",
                 "median_test": float(inside_mz), "median_bg": np.nan, "ks": np.nan})
    rows.append({"kind": "coverage", "name": "test đủ đỉnh",
                 "median_test": float(inside_pk), "median_bg": np.nan, "ks": np.nan})

    # Số phổ mỗi phân tử — trần [1, 9] của đề bài có đúng với train không?
    ttof = all_train[all_train.instrument_type == "timsTOF"]
    win_mol = ttof[ttof.precursor_mz.between(lo, hi)].inchikey14.unique()
    per_mol = ttof[ttof.inchikey14.isin(win_mol)].groupby("inchikey14").size()
    print(f"\n  phân tử timsTOF trong cửa sổ, đếm trên toàn bộ train: {len(win_mol):,}")
    print(f"    bể phân tử để rút 400 truy vấn: {len(win_mol):,} "
          f"(400 chiếm {400 / max(len(win_mol), 1) * 100:.3f}%)")
    print(f"    phổ mỗi phân tử: trung vị {per_mol.median():.0f}, "
          f"p90 {per_mol.quantile(.9):.0f}, max {per_mol.max()}, "
          f">9 phổ: {(per_mol > 9).mean() * 100:.1f}%")
    rows.append({"kind": "pool", "name": "molecules_timstof_in_window",
                 "median_test": 400.0, "median_bg": float(len(win_mol)), "ks": np.nan})
    rows.append({"kind": "pool", "name": "spectra_per_molecule_median",
                 "median_test": float(3.0), "median_bg": float(per_mol.median()), "ks": np.nan})
    rows.append({"kind": "pool", "name": "frac_molecules_gt9_spectra",
                 "median_test": np.nan, "median_bg": float((per_mol > 9).mean()), "ks": np.nan})

    pd.DataFrame(rows).to_csv(ARTIFACTS / "adversarial_query_profile.csv", index=False)
    print(f"\n  đã ghi {ARTIFACTS}/adversarial_query_profile.csv")


def molecule_weighted_bg(ttof: pd.DataFrame, lo: float, hi: float,
                         n_mol: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Nền lấy mẫu theo PHÂN TỬ thay vì theo phổ.

    Nền theo phổ khiến phân tử nhiều phổ bị đếm lặp, còn ban tổ chức rút phân tử
    rồi mới lấy phổ của nó. Trần 9 phổ mỗi phân tử theo đúng phát biểu đề bài.
    """
    pool = ttof[ttof.precursor_mz.between(lo, hi)]
    keys = pool.inchikey14.dropna().unique()
    rng = np.random.default_rng(seed)
    drawn = set(rng.choice(keys, size=min(n_mol, len(keys)), replace=False).tolist())
    sub = pool[pool.inchikey14.isin(drawn)].copy()
    sub["_k"] = np.arange(len(sub))
    keep = (
        sub.sort_values("_k")
        .groupby("inchikey14", sort=False)
        .head(9)
        .index
    )
    return sub.loc[keep].drop(columns="_k")


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    cache_tr = ARTIFACTS / "av_features_train.parquet"
    cache_te = ARTIFACTS / "av_features_test.parquet"

    if cache_te.exists():
        test_f = pd.read_parquet(cache_te)
    else:
        print("dựng đặc trưng cho test ...")
        test_f = build_test_features()
        test_f.to_parquet(cache_te)
    if cache_tr.exists():
        train_f = pd.read_parquet(cache_tr)
    else:
        print(f"dựng đặc trưng cho mẫu {N_TRAIN_SAMPLE:,} dòng train ...")
        train_f = build_train_features(N_TRAIN_SAMPLE, SEED)
        train_f.to_parquet(cache_tr)
    print(f"train mẫu: {len(train_f):,} dòng, test: {len(test_f):,} dòng")

    shared_feats = [
        "precursor_mz", "log_base_peak_intensity", "n_peaks",
        "mz_min", "mz_max", "mz_mean", "mz_std", "mz_span", "mz_median", "mz_base",
        "mz_gap_mean", "int_sum", "int_top5_frac", "n_peaks_above_1pct",
        "n_peaks_above_10pct", "precursor_minus_base_peak",
        "ce_n", "ce_mean", "ce_min", "ce_max", "ce_span",
        "adduct", "ionization_mode", "instrument_type",
        "collision_energy_orig_units", "ce_orig_bucket",
    ]

    results = []
    summaries = []

    # Biến thể bỏ `instrument_type`: đưa chính biến định nghĩa hai nhóm vào đặc
    # trưng thì AUC = 1,0 là chuyện đương nhiên và che mất các dấu vân tay khác.
    no_inst = [c for c in shared_feats if c != "instrument_type"]
    no_inst_cats = [c for c in CAT_FEATURES if c != "instrument_type"]

    ttof = train_f[train_f.instrument_type == "timsTOF"]
    other = train_f[train_f.instrument_type != "timsTOF"]
    lo, hi = test_f.precursor_mz.min(), test_f.precursor_mz.max()

    plan = [
        # (tên, nhóm dương, nhóm âm, đặc trưng, categorical, ghi chú)
        ("AV-3 timsTOF vs máy khác (bỏ instrument_type)",
         ttof, other, no_inst + ["ingest_lib"], no_inst_cats + ["ingest_lib"],
         "dấu vân tay nguồn dữ liệu khác ngoài chính nhãn máy đo"),
        ("AV-1 test vs train ngẫu nhiên (đủ đặc trưng)",
         test_f, train_f, shared_feats, CAT_FEATURES,
         "AUC ~ 0,5 nghĩa là placeholder là mẫu ngẫu nhiên đều của train"),
        ("AV-1b test vs train ngẫu nhiên (bỏ instrument_type)",
         test_f, train_f, no_inst, no_inst_cats,
         "phần tách được còn lại khi đã bỏ nhãn máy đo"),
        ("AV-2 test vs train timsTOF (mọi dải khối lượng)",
         test_f, ttof.sample(n=min(len(ttof), 60_000), random_state=SEED),
         shared_feats, CAT_FEATURES,
         "cùng máy đo; phần tách được là tiêu chí chọn của ban tổ chức"),
        ("AV-6 test vs train timsTOF trong cửa sổ, nền cân theo PHÂN TỬ",
         test_f, molecule_weighted_bg(ttof, lo, hi), shared_feats, CAT_FEATURES,
         "cùng máy đo, cùng cửa sổ, và mỗi phân tử chỉ góp tối đa 9 phổ như đề bài"),
        ("AV-5 test vs train timsTOF trong cửa sổ khối lượng của placeholder",
         test_f, ttof[ttof.precursor_mz.between(lo, hi)],
         shared_feats, CAT_FEATURES,
         "khớp cả máy đo lẫn cửa sổ; AUC ~ 0,5 nghĩa là đã giải thích hết quy tắc chọn"),
    ]

    for name, pos, neg, feats, cats, note in plan:
        res = run_av(name, pos, neg, feats, cats, note=note)
        results.append(res["importance"])
        summaries.append({k: v for k, v in res.items() if k != "importance"})

    if not (ARTIFACTS / "av_scalar_train.parquet").exists():
        print("\nđọc lượt vô hướng toàn bộ train (đếm phổ mỗi phân tử) ...")
        train_scalar_pass().to_parquet(ARTIFACTS / "av_scalar_train.parquet")
    all_train = pd.read_parquet(ARTIFACTS / "av_scalar_train.parquet")
    query_domain_profile(train_f, test_f, all_train)

    pd.concat(results, ignore_index=True).to_csv(
        ARTIFACTS / "adversarial_importance.csv", index=False
    )
    pd.DataFrame(summaries).to_csv(ARTIFACTS / "adversarial_summary.csv", index=False)
    print(f"\nđã ghi {ARTIFACTS}/adversarial_summary.csv và adversarial_importance.csv")


if __name__ == "__main__":
    main()
