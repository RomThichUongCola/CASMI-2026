"""Các chỉ mục tra cứu: kho phổ, chỉ mục khối lượng cấu trúc, tra cứu tham chiếu.

Thiết kế hướng tới tra cứu trong bể ứng viên nhỏ thay vì quét toàn bộ 2 triệu
phổ: mỗi truy vấn chỉ chạm tới phổ của vài chục cấu trúc cùng khối lượng.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .chem import monoisotopic_mass
from .data import enrich

DEFAULT_DIR = Path("artifacts")


@dataclass
class SpectrumStore:
    """Kho đỉnh phổ lưu phẳng, đọc bằng memmap nên chỉ nạp đoạn cần dùng."""

    meta: pd.DataFrame
    offsets: np.ndarray
    mz: np.memmap
    intensity: np.memmap

    @classmethod
    def load(cls, d: Path | str = DEFAULT_DIR) -> "SpectrumStore":
        d = Path(d)
        meta = enrich(pd.read_parquet(d / "spectra_meta.parquet"))
        offsets = np.load(d / "peaks_offsets.npy")
        mz = np.memmap(d / "peaks_mz.bin", dtype=np.float32, mode="r")
        inten = np.memmap(d / "peaks_int.bin", dtype=np.float32, mode="r")
        if len(offsets) != len(meta) + 1:
            raise ValueError(
                f"offsets lệch meta: {len(offsets)} vs {len(meta) + 1}"
            )
        return cls(meta=meta, offsets=offsets, mz=mz, intensity=inten)

    def __len__(self) -> int:
        return len(self.meta)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return np.asarray(self.mz[a:b]), np.asarray(self.intensity[a:b])

    def n_peaks(self, i: int) -> int:
        return int(self.offsets[i + 1] - self.offsets[i])


class StructureIndex:
    """Cơ sở dữ liệu cấu trúc, tra cứu theo khối lượng trung hòa.

    Đây là tương đương thu nhỏ của PubChem/COCONUT trong cuộc thi: ta dựng nó
    từ chính train nên độ phủ thấp hơn thực tế — mọi con số recall đo được là
    cận dưới so với cuộc thi thật.
    """

    def __init__(self, keys: np.ndarray, masses: np.ndarray,
                 smiles: np.ndarray, formulas: np.ndarray):
        order = np.argsort(masses, kind="stable")
        self.keys = keys[order]
        self.masses = masses[order]
        self.smiles = smiles[order]
        self.formulas = formulas[order]

    @classmethod
    def from_meta(cls, meta: pd.DataFrame) -> "StructureIndex":
        u = meta.drop_duplicates("inchikey14")
        formulas = u["molecular_formula"].to_numpy()
        masses = np.array(
            [monoisotopic_mass(f) for f in formulas], dtype=np.float64
        )
        ok = np.isfinite(masses)
        u = u.loc[ok]
        return cls(
            keys=u["inchikey14"].to_numpy(),
            masses=masses[ok],
            smiles=u["normalized_smiles"].to_numpy(),
            formulas=formulas[ok],
        )

    def __len__(self) -> int:
        return len(self.keys)

    def window(self, mass: float, tol_ppm: float) -> slice:
        """Đoạn chỉ số các cấu trúc trong dung sai ppm quanh `mass`."""
        w = mass * tol_ppm * 1e-6
        lo = np.searchsorted(self.masses, mass - w, side="left")
        hi = np.searchsorted(self.masses, mass + w, side="right")
        return slice(lo, hi)

    def candidates(self, mass: float, tol_ppm: float) -> np.ndarray:
        sl = self.window(mass, tol_ppm)
        return np.arange(sl.start, sl.stop)


class ReferenceIndex:
    """Tra cứu nhanh các phổ tham chiếu của một cấu trúc.

    Sắp xếp meta theo inchikey14 một lần, lưu ranh giới từng nhóm, nhờ đó tra
    cứu là O(1) thay vì groupby lặp lại.
    """

    def __init__(self, meta: pd.DataFrame, row_ids: np.ndarray | None = None):
        """`row_ids` ánh xạ vị trí trong `meta` về chỉ số dòng của SpectrumStore.

        Cần thiết khi chỉ mục được dựng trên một tập con đã lọc (ví dụ đã bỏ
        phổ của phân tử truy vấn) nhưng đỉnh phổ vẫn nằm trong kho chung.
        """
        self.meta = meta.reset_index(drop=True)
        self.row_ids = (
            np.arange(len(self.meta), dtype=np.int64)
            if row_ids is None
            else np.asarray(row_ids, dtype=np.int64)
        )
        order = np.argsort(self.meta["inchikey14"].to_numpy(), kind="stable")
        self.order = order
        self.sorted_keys = self.meta["inchikey14"].to_numpy()[order]
        uniq, starts = np.unique(self.sorted_keys, return_index=True)
        self.uniq_keys = uniq
        self.starts = starts
        self.ends = np.append(starts[1:], len(order))
        self._key_pos = {k: i for i, k in enumerate(uniq)}

    def __len__(self) -> int:
        return len(self.uniq_keys)

    def contains(self, key: str) -> bool:
        i = np.searchsorted(self.uniq_keys, key)
        return i < len(self.uniq_keys) and self.uniq_keys[i] == key

    def rows(self, key: str) -> np.ndarray:
        """Chỉ số dòng trong store cho mọi phổ tham chiếu của cấu trúc `key`."""
        i = np.searchsorted(self.uniq_keys, key)
        if i >= len(self.uniq_keys) or self.uniq_keys[i] != key:
            return np.empty(0, dtype=np.int64)
        return self.row_ids[self.order[self.starts[i]:self.ends[i]]]

    def has(self, keys) -> np.ndarray:
        """Vector hóa: khóa nào có mặt trong chỉ mục tham chiếu."""
        keys = np.asarray(keys)
        pos = np.searchsorted(self.uniq_keys, keys)
        pos_c = np.clip(pos, 0, len(self.uniq_keys) - 1)
        return (pos < len(self.uniq_keys)) & (self.uniq_keys[pos_c] == keys)
