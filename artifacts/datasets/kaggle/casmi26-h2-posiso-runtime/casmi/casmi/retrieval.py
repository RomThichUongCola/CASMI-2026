"""So khớp phổ: cosine có dung sai m/z, chuẩn hóa theo căn bậc hai cường độ.

Lấy căn bậc hai cường độ trước khi chuẩn hóa là quy ước phổ biến trong tra cứu
thư viện phổ: nó giảm ảnh hưởng của các đỉnh nền mạnh và làm điểm số ổn định
hơn trước khác biệt điều kiện đo.
"""

from __future__ import annotations

import numpy as np

DEFAULT_TOL_DA = 0.01
DEFAULT_SHIFT_PPM = 0.0

# Tiền xử lý đỉnh dùng CHUNG cho cả kho tham chiếu lẫn phổ truy vấn. Trước đây
# hàm này nằm trong script dựng kho, nên phổ truy vấn lấy từ parquet bị xử lý
# khác phổ tham chiếu — cùng một chất mà cosine chỉ đạt 0,986 thay vì 1,000.
PEAK_CAP = 200
PEAK_MERGE_TOL = 0.01


def preprocess(mzs: np.ndarray, ints: np.ndarray, cap: int = PEAK_CAP,
               tol: float = PEAK_MERGE_TOL) -> tuple[np.ndarray, np.ndarray]:
    """Gộp đỉnh gần nhau, giữ tối đa `cap` đỉnh mạnh nhất, sắp theo m/z."""
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    keep = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0)
    mzs, ints = mzs[keep], ints[keep]
    if mzs.size == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)

    order = np.argsort(mzs, kind="stable")
    mzs, ints = mzs[order], ints[order]

    # Gộp cụm đỉnh trong cùng cửa sổ tol: giữ đỉnh mạnh nhất làm đại diện.
    new_group = np.empty(mzs.size, dtype=bool)
    new_group[0] = True
    np.greater(mzs[1:] - mzs[:-1], tol, out=new_group[1:])
    gid = np.cumsum(new_group) - 1
    # Đại diện của mỗi cụm là đỉnh MẠNH NHẤT, không phải đỉnh cuối theo m/z.
    # np.maximum.at trên chỉ số sẽ lấy đỉnh cuối — sai với điều docstring nói.
    order2 = np.lexsort((-ints, gid))
    gid_sorted = gid[order2]
    firsts = np.empty(gid_sorted.size, dtype=bool)
    firsts[0] = True
    np.not_equal(gid_sorted[1:], gid_sorted[:-1], out=firsts[1:])
    rep = order2[firsts]
    mzs, ints = mzs[rep], ints[rep]

    if mzs.size > cap:
        idx = np.argpartition(ints, -cap)[-cap:]
        idx.sort()
        mzs, ints = mzs[idx], ints[idx]

    return mzs.astype(np.float32), ints.astype(np.float32)




def prep_spectrum(
    mz: np.ndarray, intensity: np.ndarray, sqrt: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Chuẩn bị phổ để chấm điểm: sắp theo m/z, lấy căn cường độ, chuẩn L2."""
    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64)
    if mz.size == 0:
        return mz, inten
    order = np.argsort(mz, kind="stable")
    mz, inten = mz[order], inten[order]
    if sqrt:
        inten = np.sqrt(np.maximum(inten, 0.0))
    norm = np.linalg.norm(inten)
    if norm > 0:
        inten = inten / norm
    return mz, inten


def cosine(
    a_mz: np.ndarray, a_int: np.ndarray,
    b_mz: np.ndarray, b_int: np.ndarray,
    tol_da: float = DEFAULT_TOL_DA,
    symmetric: bool = True,
    one_to_one: bool = True,
) -> float:
    """Cosine có dung sai giữa hai phổ ĐÃ qua prep_spectrum.

    Với mỗi đỉnh của phổ thứ nhất, lấy tích lớn nhất với các đỉnh của phổ thứ
    hai nằm trong cửa sổ ±tol_da. Nếu `symmetric`, lấy trung bình của hai
    chiều — nếu không, phổ ngắn bị thiệt vì đỉnh của nó không được đối chiếu.
    """
    if a_mz.size == 0 or b_mz.size == 0:
        return 0.0
    fwd = _one_way(a_mz, a_int, b_mz, b_int, tol_da, one_to_one)
    if not symmetric:
        return fwd
    rev = _one_way(b_mz, b_int, a_mz, a_int, tol_da, one_to_one)
    return 0.5 * (fwd + rev)


def _one_way(a_mz, a_int, b_mz, b_int, tol_da, one_to_one: bool = True) -> float:
    """Tổng tích các cặp đỉnh khớp trong dung sai.

    Với `one_to_one`, mỗi đỉnh chỉ được dùng một lần, ghép theo tích giảm dần.
    Không ràng buộc một-một thì nhiều đỉnh của phổ này có thể cùng ăn một đỉnh
    của phổ kia và điểm vượt quá 1 — cosine mất ý nghĩa và thứ hạng bị đảo.
    """
    lo = np.searchsorted(b_mz, a_mz - tol_da, side="left")
    hi = np.searchsorted(b_mz, a_mz + tol_da, side="right")

    if not one_to_one:
        score = 0.0
        for i in range(a_mz.size):
            if hi[i] > lo[i]:
                score += a_int[i] * b_int[lo[i]:hi[i]].max()
        return float(score)

    prod, ii, jj = [], [], []
    for i in range(a_mz.size):
        if hi[i] > lo[i]:
            js = np.arange(lo[i], hi[i])
            prod.append(a_int[i] * b_int[js])
            ii.append(np.full(js.size, i))
            jj.append(js)
    if not prod:
        return 0.0
    prod = np.concatenate(prod)
    ii = np.concatenate(ii)
    jj = np.concatenate(jj)

    order = np.argsort(-prod, kind="stable")
    used_a = np.zeros(a_mz.size, dtype=bool)
    used_b = np.zeros(b_mz.size, dtype=bool)
    total = 0.0
    for t in order:
        i, j = ii[t], jj[t]
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = used_b[j] = True
        total += prod[t]
    return float(total)


def shifted_cosine(
    a_mz: np.ndarray, a_int: np.ndarray,
    b_mz: np.ndarray, b_int: np.ndarray,
    tol_da: float = DEFAULT_TOL_DA,
    shifts_ppm: tuple[float, ...] = (-10.0, -5.0, 0.0, 5.0, 10.0),
) -> tuple[float, float]:
    """Cosine tốt nhất khi cho phép dịch toàn phổ theo ppm.

    Lệch hiệu chuẩn giữa hai máy đo có thể lớn hơn dung sai đỉnh, nhất là khi
    tham chiếu đến từ thư viện khác. Trả về (điểm tốt nhất, dịch ppm tương ứng).
    """
    best, best_shift = 0.0, 0.0
    for s in shifts_ppm:
        if s == 0.0:
            mz_s = a_mz
        else:
            mz_s = a_mz * (1.0 + s * 1e-6)
        c = cosine(mz_s, a_int, b_mz, b_int, tol_da)
        if c > best:
            best, best_shift = c, s
    return best, best_shift
