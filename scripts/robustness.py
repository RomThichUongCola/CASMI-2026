"""Do BEN cua pipeline theo KIEU TRUY VAN — mien phi, tren holdout da cham.

Vi sao can: mix truy van cua tap an la an so (muc 1.3, 15). Neu diem phu thuoc manh vao
mot dac tinh truy van nao do thi uoc luong cuc bo cua ta phu thuoc vao mot mix KHONG DO
DUOC. Va neu phu thuoc yeu thi do la bang chung rang pipeline on dinh — cung la thong tin.

Khong ton GPU: dung ket qua holdout da co (400 phan tu, da cham) + dac trung tinh tu meta.

    uv run python scripts/robustness.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, "src")
from casmi.chem import ADDUCTS, adduct_delta
from casmi.index import SpectrumStore, StructureIndex

ART = Path("artifacts")
NAMES = ["libtau080", "libtau099", "psim8", "fraglam0", "glgate"]


def boot_ci(x, n_boot=6000, seed=0):
    if len(x) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return tuple(np.quantile(m, [0.025, 0.975]))


def main():
    base = pd.read_csv(ART / "holdout_e2e_casmi26_ho_probe3_.csv")
    truth = pd.read_csv("holdout/truth.csv")
    d = truth.merge(base[["molecule_id", "rank", "rr"]], on="molecule_id", how="left")

    # Đặc trưng theo phân tử, từ meta của train (miền đã lọc) và bể ứng viên thật
    store = SpectrumStore.load(); meta = store.meta
    keys = meta["inchikey14"].to_numpy(); npk = meta["num_peaks"].to_numpy()
    nm = meta["neutral_mass"].to_numpy(); instr = meta["instrument_type"].to_numpy()
    dom = (instr == "timsTOF") & (nm >= 246.0) & (nm <= 439.5)
    g = pd.DataFrame({"k": keys[dom], "npk": npk[dom], "m": nm[dom]}).groupby("k")
    agg = g.agg(n_dom=("npk", "size"), pk_med=("npk", "median"), pk_max=("npk", "max"),
                mass=("m", "median"))
    d = d.join(agg, on="inchikey14")

    # Cỡ bể ứng viên thật trong cửa sổ ±5 ppm
    pool = pq.ParquetFile(ART / "poolprobe/pool_meta.parquet").read(
        columns=["mass"]).to_pandas().mass.to_numpy(float).copy()
    pool.sort()
    def pool_size(m, ppm=5.0):
        if not np.isfinite(m): return np.nan
        t = m * ppm * 1e-6
        return int(np.searchsorted(pool, m + t, "right") - np.searchsorted(pool, m - t, "left"))
    d["pool"] = [pool_size(m) for m in d.mass.to_numpy()]
    d["n_query"] = d["n_query"].astype(float)

    print(f"{len(d)} phân tử | MRR tổng {d.rr.mean():.4f}")
    print("(Class 1 = PART, Class 2 = FULL)\n")

    # (cột, nhãn, số nhóm). Với n_query (giá trị rời rạc nhỏ) dùng bin tường minh.
    FEATS = [("n_query", "số phổ truy vấn mỗi phân tử", 0),
             ("pk_med", "số đỉnh trung vị của truy vấn", 3),
             ("mass", "khối lượng trung hòa (Da)", 3),
             ("pool", "số ứng viên trong cửa sổ ±5 ppm", 3),
             ("n_dom", "số phổ của phân tử trong miền", 3)]

    for col, label, nq in FEATS:
        v = d[col].to_numpy()
        if np.isnan(v).all():
            continue
        if nq == 0:                       # n_query: bin tường minh
            edges = np.array([0, 1, 2, 3, 4, 99], float)
        else:
            edges = np.unique(np.quantile(v[np.isfinite(v)], np.linspace(0, 1, nq + 1)))
        if len(edges) < 3:
            continue
        b = pd.cut(pd.Series(v), bins=edges, include_lowest=True)
        print(f"=== {label} ===")
        print(f"  {'nhóm':<26s} {'n':>4s} {'MRR':>7s} {'CI 95%':>18s} {'Class 1':>8s} {'Class 2':>8s}")
        lo_m, hi_m = [], []
        for grp, sub in d.groupby(b, observed=True):
            rr = sub.rr.to_numpy(); lo, hi = boot_ci(rr)
            c1 = sub[sub.group == "PART"].rr.mean(); c2 = sub[sub.group == "FULL"].rr.mean()
            print(f"  {str(grp):<26s} {len(sub):>4d} {rr.mean():>7.4f} "
                  f"[{lo:>6.3f}; {hi:>6.3f}] {c1:>8.4f} {c2:>8.4f}")
            lo_m.append(rr.mean()); hi_m.append(rr.mean())
        if len(lo_m) >= 2:
            span = max(lo_m) - min(lo_m)
            print(f"  -> chênh giữa nhóm tốt nhất và tệ nhất: {span:.4f}")
        print()

    print("=== Cùng câu hỏi, nhưng trên NĂM biến thể đã chạy ===")
    print("(nếu xếp hạng các nhóm giống nhau ở mọi biến thể thì kết luận bền)")
    for tag in NAMES:
        f = ART / f"holdout_e2e_casmi26_{tag}_.csv"
        if not f.exists():
            continue
        v = pd.read_csv(f).merge(truth[["molecule_id", "inchikey14"]], on="molecule_id",
                                 how="left").merge(agg.reset_index(), on="inchikey14",
                                                   how="left")
        e = np.unique(np.quantile(v.pk_med.dropna(), [0, 1 / 3, 2 / 3, 1]))
        if len(e) < 3: continue
        bb = pd.cut(v.pk_med, bins=e, include_lowest=True)
        parts = [f"{s.rr.mean():.3f}" for _, s in v.groupby(bb, observed=True)]
        print(f"  {tag:<12s} theo số đỉnh thấp→cao: {' | '.join(parts)}")


if __name__ == "__main__":
    main()
