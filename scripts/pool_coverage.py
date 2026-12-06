"""Đo độ phủ của bể ứng viên engine-2 trên holdout — câu hỏi: MỞ RỘNG bể có ích không?

Bể ứng viên = tập cấu trúc lấy theo cửa sổ khối lượng ±PPM quanh khối lượng trung tính
của phân tử truy vấn. Engine-2 chỉ dùng các cấu trúc trong cửa sổ đó.
Đo: với mỗi phân tử holdout, đáp án (inchikey14) có nằm trong cửa sổ không, và bể đó có
bao nhiêu ứng viên cạnh tranh.

Cách sửa: kiểm tra độ phủ TĂNG khi thêm bể, chứ không đo điểm (rig không đo được độ phủ
vì rig đã phủ 100%).

AN TOÀN: các tệp .pkl tải từ Kaggle là dữ liệu của bên thứ ba. `pickle.load` mặc định
có thể thực thi mã tuỳ ý, nên ở đây dùng SafeUnpickler chỉ cho phép container thuần và
mảng numpy — không cho gọi hàm class bất kỳ nào khác.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pkl_keys import extract, load_pool  # noqa: E402

# Hằng số và bảng adduct — sao CHÍNH XÁC từ pv.py của notebook (dòng 163-182).
MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,
            S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
            Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)
E = 0.00054857990
PROTON = MASS["H"] - E
H2O = 2 * MASS["H"] + MASS["O"]
NH4 = MASS["N"] + 4 * MASS["H"]
FORMATE = MASS["C"] + 2 * MASS["H"] + 2 * MASS["O"]
ACETATE = 2 * MASS["C"] + 4 * MASS["H"] + 2 * MASS["O"]
ADDUCTS = {
    "[M+H]+": (1, 1, PROTON), "[M+NH4]+": (1, 1, NH4 - E), "[M+Na]+": (1, 1, MASS["Na"] - E),
    "[M+K]+": (1, 1, MASS["K"] - E), "[M-H2O+H]+": (1, 1, PROTON - H2O),
    "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O), "[M+2H]2+": (1, 2, 2 * PROTON),
    "[M]+": (1, 1, -E), "[M-H2O]+": (1, 1, -E - H2O),
    "[M+CH3OH+H]+": (1, 1, PROTON + MASS["C"] + 4 * MASS["H"] + MASS["O"]),
    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * MASS["C"] + 3 * MASS["H"] + MASS["N"]),
    "[M-H]-": (1, 1, -PROTON), "[M-H2O-H]-": (1, 1, -PROTON - H2O),
    "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON), "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON),
    "[M+Cl]-": (1, 1, MASS["Cl"] + E), "[M]-": (1, 1, E), "[M-2H]-": (1, 2, -2 * PROTON),
    "[M+Na-2H]-": (1, 1, MASS["Na"] - 2 * PROTON), "[2M+H]+": (2, 1, PROTON),
    "[2M+Na]+": (2, 1, MASS["Na"] - E), "[2M+NH4]+": (2, 1, NH4 - E),
    "[2M+K]+": (2, 1, MASS["K"] - E), "[2M-H]-": (2, 1, -PROTON),
    "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON), "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON),
    "[2M+Na-2H]-": (2, 1, MASS["Na"] - 2 * PROTON), "[3M+H]+": (3, 1, PROTON),
    "[3M-H]-": (3, 1, -PROTON),
}


def neutral_mass(mz: np.ndarray, adduct: np.ndarray) -> np.ndarray:
    """Bản sao nguyên văn pv.neutral_mass: M = (mz*z - d)/n, theo từng dòng."""
    out = np.full(len(mz), np.nan)
    ad = np.asarray(adduct, dtype=object)
    for a, (n, z, d) in ADDUCTS.items():
        m = ad == a
        if m.any():
            out[m] = (mz[m] * z - d) / n
    return out


def target_masses(query_csv: str) -> dict[str, float]:
    """Khối lượng trung tính trung vị của mỗi phân tử — giống hệt engine
    (compute_channels: nms = pv.neutral_mass(...); target = median(nms))."""
    per = defaultdict(lambda: ([], []))
    for r in csv.DictReader(open(query_csv)):
        _ik, mz, ad = r["key"].split("|")[:3]
        per[r["molecule_id"]][0].append(float(mz))
        per[r["molecule_id"]][1].append(ad)
    out = {}
    for mid, (mz, ad) in per.items():
        nm = neutral_mass(np.array(mz, np.float64), np.array(ad, dtype=object))
        nm = nm[np.isfinite(nm)]
        if len(nm):
            out[mid] = float(np.median(nm))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="/tmp/pools")
    ap.add_argument("--tier2", default="/tmp/tier2")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--query", default="holdout/query_keys.csv")
    ap.add_argument("--ppm", default="10,30")
    a = ap.parse_args()

    truth = pd.read_csv(a.truth)
    want = dict(zip(truth.molecule_id, truth.inchikey14))
    grp = dict(zip(truth.molecule_id, truth.group))
    tgt = target_masses(a.query)
    print(f"phân tử có khối lượng trung tính: {len(tgt)}/400")

    pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    p = Path(a.pools)
    for nm in ("coco", "bio", "pubchemlite"):
        if (p / f"{nm}_mass.npy").exists():
            pools[nm] = load_pool(nm, p)
            print(f"bể {nm:12s}: {len(pools[nm][0]):>9,} cấu trúc")
    t2 = Path(a.tier2)
    if (t2 / "tier2_mass.npy").exists():
        tm = np.load(t2 / "tier2_mass.npy")
        print(f"bể tier2      : {len(tm):>9,} cấu trúc (khối lượng)")
        if (t2 / "tier2_meta.pkl").exists():
            tk = np.asarray(extract(t2 / "tier2_meta.pkl", expect=len(tm))["keys"], dtype=object)
            pools["tier2"] = (tm, tk)
            print(f"              keys: {len(tk):,}  (ví dụ {tk[0]})")
        else:
            print("  (chưa có tier2_meta.pkl — bỏ qua độ phủ tier2)")

    base_names = [n for n in ("coco", "bio", "pubchemlite") if n in pools]
    for ppm in [int(x) for x in a.ppm.split(",")]:
        print(f"\n===== cửa sổ ±{ppm} ppm =====")
        cover = {n: set() for n in pools}
        counts = {n: [] for n in pools}
        for mid, t in tgt.items():
            w = want.get(mid)
            for n, (mass, keys) in pools.items():
                lo, hi = t * (1 - ppm / 1e6), t * (1 + ppm / 1e6)
                m = np.where((mass >= lo) & (mass <= hi))[0]
                counts[n].append(len(m))
                if w is not None and any(keys[i] == w for i in m):
                    cover[n].add(mid)
        for n in pools:
            c = counts[n]
            print(f"  {n:12s} phủ đáp án: {len(cover[n]):3d}/400 ({len(cover[n])/4:.1f}%)"
                  f" | ứng viên/phân tử: median {int(np.median(c))}, p90 {int(np.percentile(c, 90))}, max {max(c)}")
        base = set().union(*[cover[n] for n in base_names]) if base_names else set()
        print(f"  {'COCONUT+ChEBI+PubChemLite':12s} phủ: {len(base)}/400 ({len(base)/4:.1f}%)")
        if "tier2" in cover:
            new = cover["tier2"] - base
            tot = base | cover["tier2"]
            print(f"  {'+ tier2':12s} phủ: {len(tot)}/400 ({len(tot)/4:.1f}%)  |  MỚI: {len(new)} phân tử")
            if new:
                by = defaultdict(int)
                for m in new:
                    by[grp.get(m, "?")] += 1
                print(f"     nhóm của phần mới: {dict(by)}")


if __name__ == "__main__":
    main()
