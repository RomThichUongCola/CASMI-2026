"""Lan truyền tương tự (analog propagation) — cơ chế cho lớp Class 2.

Ý tưởng: khi cấu trúc đích không có phổ tham chiếu, phổ của nó vẫn giống phổ của
các chất họ hàng. Nên ta tìm hàng xóm phổ của truy vấn, rồi xếp hạng ứng viên
theo độ giống CẤU TRÚC với cấu trúc của các hàng xóm đó — dùng Tanimoto trên
Morgan fingerprint.

Đây là kênh duy nhất chạm tới được Class 2, vì cosine phổ thuần túy trả 0 khi
cấu trúc không có phổ tham chiếu nào.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BIN_WIDTH = 0.05
MAX_MZ = 1000.0


def n_bins(bin_width: float = BIN_WIDTH, max_mz: float = MAX_MZ) -> int:
    return int(max_mz / bin_width) + 1


def bin_spectrum(
    mz: np.ndarray, intensity: np.ndarray,
    bin_width: float = BIN_WIDTH, max_mz: float = MAX_MZ,
    sqrt: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Chia phổ vào các bin m/z, chuẩn hóa L2. Trả về (chỉ số bin, giá trị)."""
    mz = np.asarray(mz, np.float64)
    inten = np.asarray(intensity, np.float64)
    ok = np.isfinite(mz) & np.isfinite(inten) & (inten > 0) & (mz >= 0) & (mz <= max_mz)
    mz, inten = mz[ok], inten[ok]
    if mz.size == 0:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    if sqrt:
        inten = np.sqrt(inten)
    idx = (mz / bin_width).astype(np.int64)
    # Gộp các đỉnh rơi cùng bin: lấy giá trị lớn nhất.
    order = np.argsort(idx, kind="stable")
    idx, inten = idx[order], inten[order]
    first = np.empty(idx.size, dtype=bool)
    first[0] = True
    np.not_equal(idx[1:], idx[:-1], out=first[1:])
    gid = np.cumsum(first) - 1
    gmax = np.zeros(gid[-1] + 1, dtype=np.float64)
    np.maximum.at(gmax, gid, inten)
    idx, inten = idx[first], gmax
    norm = np.linalg.norm(inten)
    if norm > 0:
        inten = inten / norm
    return idx.astype(np.int32), inten.astype(np.float32)


def build_matrix(store, rows: np.ndarray, verbose: bool = True):
    """Ma trận thưa (số phổ tham chiếu × số bin) để tính cosine hàng loạt."""
    import scipy.sparse as sp

    n = len(rows)
    indptr = np.zeros(n + 1, dtype=np.int64)
    idx_parts, val_parts = [], []
    for i, r in enumerate(rows):
        idx, val = bin_spectrum(*store.peaks(int(r)))
        idx_parts.append(idx)
        val_parts.append(val)
        indptr[i + 1] = indptr[i] + idx.size
        if verbose and (i + 1) % 250_000 == 0:
            print(f"    chia bin {i+1:,}/{n:,}", flush=True)
    indices = np.concatenate(idx_parts) if idx_parts else np.empty(0, np.int32)
    data = np.concatenate(val_parts) if val_parts else np.empty(0, np.float32)
    m = sp.csr_matrix(
        (data, indices, indptr),
        shape=(n, n_bins()),
        dtype=np.float32,
    )
    return m


def build_fingerprints(smiles: list[str], radius: int = 2, n_bits: int = 2048):
    """Morgan fingerprint đóng gói bit cho danh sách SMILES.

    Trả về (mảng uint8 đã pack, mặt nạ hợp lệ). SMILES hỏng bị đánh dấu không hợp lệ.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    n_bytes = n_bits // 8
    out = np.zeros((len(smiles), n_bytes), dtype=np.uint8)
    valid = np.zeros(len(smiles), dtype=bool)
    for i, s in enumerate(smiles):
        if not isinstance(s, str) or not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = gen.GetFingerprint(m)
        arr = np.zeros(n_bits, dtype=np.uint8)
        from rdkit import DataStructs
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[i] = np.packbits(arr)
        valid[i] = True
    return out, valid


SparseSpectrum = tuple[np.ndarray, np.ndarray]


def build_spectrum_lookup(
    frame,
    *,
    key_column: str,
    mz_column: str,
    intensity_column: str,
    max_spectra: int = 8,
) -> dict[str, tuple[SparseSpectrum, ...]]:
    """Group and bin raw spectra by molecule key."""
    if max_spectra < 1:
        raise ValueError("max_spectra must be positive")
    missing = {key_column, mz_column, intensity_column} - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    values: dict[str, list[SparseSpectrum]] = {}
    for key, mz, intensity in zip(
        frame[key_column],
        frame[mz_column],
        frame[intensity_column],
    ):
        spectrum = bin_spectrum(mz, intensity)
        if not len(spectrum[0]):
            continue
        spectra = values.setdefault(str(key), [])
        if len(spectra) >= max_spectra:
            continue
        spectra.append(spectrum)
    return {key: tuple(spectra) for key, spectra in values.items()}


def spectral_cosine(left: SparseSpectrum, right: SparseSpectrum) -> float:
    """Cosine similarity between two binned sparse spectra."""
    if not len(left[0]) or not len(right[0]):
        return 0.0
    _common, left_index, right_index = np.intersect1d(
        left[0],
        right[0],
        assume_unique=True,
        return_indices=True,
    )
    if not len(left_index):
        return 0.0
    return float(np.dot(left[1][left_index], right[1][right_index]))


def rerank_parent_candidates(
    parent_indices: np.ndarray,
    parent_scores: np.ndarray,
    query_spectra: Sequence[SparseSpectrum],
    gallery_keys: Sequence[str],
    spectrum_lookup: dict[str, tuple[SparseSpectrum, ...]],
    *,
    top_k: int,
    spectral_weight: float,
    fingerprint_scores: np.ndarray | None = None,
    fingerprint_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend DreaMS, raw-spectrum cosine and optional fingerprint scores."""
    indices = np.asarray(parent_indices, dtype=np.int64)
    scores = np.asarray(parent_scores, dtype=np.float64)
    if indices.shape != scores.shape:
        raise ValueError("parent indices and scores must align")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not 0.0 <= spectral_weight <= 1.0:
        raise ValueError("spectral_weight must be between 0 and 1")
    if not 0.0 <= fingerprint_weight <= 1.0:
        raise ValueError("fingerprint_weight must be between 0 and 1")
    if fingerprint_scores is not None:
        fingerprint_scores = np.asarray(
            fingerprint_scores,
            dtype=np.float64,
        )
        if fingerprint_scores.shape != indices.shape:
            raise ValueError("fingerprint scores and parent indices must align")
    if not query_spectra or not spectrum_lookup:
        if fingerprint_scores is not None and fingerprint_weight > 0.0:
            values = (
                (1.0 - fingerprint_weight) * scores
                + fingerprint_weight * fingerprint_scores
            )
            order = np.argsort(-values, kind="stable")[:top_k]
            return indices[order], values[order]
        order = np.arange(min(top_k, len(indices)))
        return indices[order].copy(), scores[order].copy()

    values = []
    for position, (index, score) in enumerate(zip(indices, scores)):
        parent_spectra = spectrum_lookup.get(str(gallery_keys[int(index)]), ())
        peak_score = max(
            (
                spectral_cosine(query, parent)
                for query in query_spectra
                for parent in parent_spectra
            ),
            default=0.0,
        )
        value = (
            (1.0 - spectral_weight) * float(score)
            + spectral_weight * peak_score
        )
        if fingerprint_scores is not None:
            value = (
                (1.0 - fingerprint_weight) * value
                + fingerprint_weight * float(fingerprint_scores[position])
            )
        values.append(value)
    order = np.argsort(-np.asarray(values), kind="stable")[:top_k]
    return indices[order], np.asarray(values)[order]


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


def popcount(packed: np.ndarray) -> np.ndarray:
    """Số bit bật của từng fingerprint đã pack."""
    return _POPCOUNT[packed].sum(axis=1).astype(np.int32)


def binary_tanimoto(left, right) -> float:
    """Tanimoto between two dense binary fingerprint vectors."""
    a = np.asarray(left, dtype=bool).ravel()
    b = np.asarray(right, dtype=bool).ravel()
    if a.shape != b.shape:
        raise ValueError("binary fingerprints must have the same size")
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return float(intersection / union) if union else 0.0


def pairwise_tanimoto(
    a_packed: np.ndarray, a_counts: np.ndarray,
    b_packed: np.ndarray, b_counts: np.ndarray,
) -> np.ndarray:
    """Ma trận Tanimoto (len(a) × len(b)) giữa hai tập fingerprint đã pack bit.

    Dùng broadcasting thay vì gọi thư viện cho từng cặp: với vài chục ứng viên
    nhân vài chục hàng xóm, ma trận trung gian chỉ vài MB.
    """
    if a_packed.shape[0] == 0 or b_packed.shape[0] == 0:
        return np.zeros((a_packed.shape[0], b_packed.shape[0]), dtype=np.float32)
    inter = _POPCOUNT[
        np.bitwise_and(a_packed[:, None, :], b_packed[None, :, :])
    ].sum(axis=2).astype(np.float32)
    union = (
        a_counts[:, None].astype(np.float32)
        + b_counts[None, :].astype(np.float32)
        - inter
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0).astype(np.float32)
