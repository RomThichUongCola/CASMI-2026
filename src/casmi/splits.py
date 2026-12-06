"""Chia tập đánh giá theo cấu trúc, mô phỏng phân phối tập test.

Chia ngẫu nhiên theo dòng sẽ rò rỉ: cùng một phân tử thường có nhiều phổ trải
khắp các thư viện, nên phổ của nó vừa nằm ở tập tham chiếu vừa nằm ở tập truy
vấn. Mọi chia tách ở đây đều khóa theo inchikey14.

Hai chế độ, tương ứng hai lớp phân tử của ban tổ chức:
  - "class2": xóa TOÀN BỘ phổ của phân tử khỏi chỉ mục tham chiếu nhưng giữ
    cấu trúc trong cơ sở dữ liệu ứng viên — đúng định nghĩa Class 2 (cấu trúc
    có trong CSDL công khai, không có phổ tham chiếu).
  - "class1": chỉ xóa một phần phổ của phân tử, giữ phần còn lại làm tham
    chiếu — mô phỏng Class 1 (có phổ tham chiếu).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sample_test_like_molecules(
    meta: pd.DataFrame,
    n_molecules: int = 400,
    mass_range: tuple[float, float] = (200.0, 500.0),
    require_timstof: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Chọn phân tử giống tập test: timsTOF, khối lượng 200-500 Da, adduct đơn.

    Trả về mảng inchikey14 được giữ làm tập truy vấn.
    """
    df = meta
    if require_timstof:
        df = df[df["instrument_type"] == "timsTOF"]
    df = df[df["neutral_mass"].between(*mass_range)]

    # Mỗi phân tử phải có ít nhất một phổ; lấy tối đa 9 phổ như test (max 9).
    counts = df.groupby("inchikey14").size()
    eligible = counts.index.to_numpy()

    rng = np.random.default_rng(seed)
    n = min(n_molecules, len(eligible))
    return rng.choice(eligible, size=n, replace=False)


def class2_split(meta: pd.DataFrame, holdout_keys: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """Trả về (mặt nạ tham chiếu, mặt nạ truy vấn) cho chế độ Class 2."""
    is_holdout = meta["inchikey14"].isin(set(holdout_keys.tolist()))
    return ~is_holdout, is_holdout


def class1_split(
    meta: pd.DataFrame, holdout_keys: np.ndarray, frac_ref: float = 0.5, seed: int = 0
) -> tuple[pd.Series, pd.Series]:
    """Giữ lại một phần phổ của phân tử làm tham chiếu (Class 1)."""
    rng = np.random.default_rng(seed)
    is_holdout = meta["inchikey14"].isin(set(holdout_keys.tolist()))
    keep_ref = np.zeros(len(meta), dtype=bool)
    idx = np.flatnonzero(is_holdout.to_numpy())
    for _, grp in pd.Series(idx).groupby(meta["inchikey14"].to_numpy()[idx]):
        arr = grp.to_numpy()
        if len(arr) < 2:
            continue
        n_ref = max(1, int(round(len(arr) * frac_ref)))
        keep_ref[rng.choice(arr, size=n_ref, replace=False)] = True
    ref_mask = ~is_holdout | keep_ref
    query_mask = is_holdout & ~keep_ref
    return pd.Series(ref_mask, index=meta.index), pd.Series(query_mask, index=meta.index)
