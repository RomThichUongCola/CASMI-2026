"""Harness đánh giá cục bộ mô phỏng ba lớp phân tử của ban tổ chức.

Vì `test.parquet` là bản sao của train (đã kiểm chứng: 1213/1213 phổ trùng khít
từng byte), không thể suy ra gì về tập test ẩn từ nó. Thứ duy nhất dựng được là
các kịch bản từ train, và vì tỷ lệ ba lớp trong tập ẩn là ẩn số, harness phải
quét nhiều tỷ lệ thay vì chốt một.

Định nghĩa lớp theo ban tổ chức, diễn giải thành thao tác trên dữ liệu:
  Class 1  có phổ tham chiếu       -> giữ một phần phổ của phân tử làm tham chiếu
  Class 2  không có phổ tham chiếu,
           cấu trúc có trong CSDL  -> xóa hết phổ khỏi tham chiếu, giữ cấu trúc
  Class 3  cấu trúc vắng CSDL      -> xóa hết phổ VÀ loại cấu trúc khỏi bể ứng viên

Class 3 vì vậy là cận trên bằng 0 cho mọi hệ thống chỉ tra cứu: nó đo phần điểm
mà chỉ mô hình sinh cấu trúc mới chạm tới được.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CLASS1, CLASS2, CLASS3 = 1, 2, 3


@dataclass
class Harness:
    ref_rows: np.ndarray              # dòng làm tham chiếu trong SpectrumStore
    query_rows: np.ndarray            # dòng làm truy vấn
    query_class: np.ndarray           # lớp của từng dòng truy vấn
    answer_key: np.ndarray            # inchikey14 đúng của từng dòng truy vấn
    hidden_keys: set = field(default_factory=set)  # cấu trúc bị loại khỏi CSDL
    mix: tuple = (0.0, 0.0, 0.0)

    def describe(self) -> str:
        n = len(self.query_rows)
        out = [f"{n:,} phổ truy vấn"]
        for c in (CLASS1, CLASS2, CLASS3):
            k = int((self.query_class == c).sum())
            out.append(f"lớp {c}: {k:,} phổ ({100 * k / max(n, 1):.1f}%)")
        return " | ".join(out)


def build(
    meta: pd.DataFrame,
    n_molecules: int = 400,
    mix: tuple[float, float, float] = (0.4, 0.4, 0.2),
    mass_range: tuple[float, float] = (200.0, 500.0),
    frac_ref_class1: float = 0.5,
    seed: int = 0,
) -> Harness:
    """Chọn phân tử giống test và gán lớp theo tỷ lệ `mix`.

    `mix` là (tỷ lệ Class 1, Class 2, Class 3) và phải cộng lại bằng 1.
    """
    if abs(sum(mix) - 1.0) > 1e-6:
        raise ValueError(f"mix phải cộng bằng 1, nhận {mix}")

    rng = np.random.default_rng(seed)
    keys = meta["inchikey14"].to_numpy()
    instr = meta["instrument_type"].to_numpy()
    mass = meta["neutral_mass"].to_numpy()
    test_like = (instr == "timsTOF") & (mass >= mass_range[0]) & (mass <= mass_range[1])

    # Phân tử phải có ít nhất 2 phổ mới mô phỏng được Class 1 (cần tách ref/query).
    counts = pd.Series(keys[test_like]).value_counts()
    eligible = counts[counts >= 2].index.to_numpy()
    n = min(n_molecules, len(eligible))
    chosen = rng.choice(eligible, size=n, replace=False)

    n1 = int(round(n * mix[0]))
    n2 = int(round(n * mix[1]))
    cls_of = {}
    for k in chosen[:n1]:
        cls_of[k] = CLASS1
    for k in chosen[n1:n1 + n2]:
        cls_of[k] = CLASS2
    for k in chosen[n1 + n2:]:
        cls_of[k] = CLASS3

    is_chosen = pd.Series(keys).isin(cls_of).to_numpy()
    ref_mask = ~is_chosen
    query_mask = np.zeros(len(meta), dtype=bool)
    query_class = np.zeros(len(meta), dtype=np.int8)

    for k, c in cls_of.items():
        rows = np.flatnonzero((keys == k) & test_like)
        if c == CLASS1:
            n_ref = max(1, int(round(len(rows) * frac_ref_class1)))
            keep = rng.choice(rows, size=n_ref, replace=False)
            ref_mask[keep] = True
            q = np.setdiff1d(rows, keep)
        else:
            q = rows
        query_mask[q] = True
        query_class[q] = c

    hidden = {k for k, c in cls_of.items() if c == CLASS3}
    return Harness(
        ref_rows=np.flatnonzero(ref_mask),
        query_rows=np.flatnonzero(query_mask),
        query_class=query_class[query_mask],
        answer_key=keys[query_mask],
        hidden_keys=hidden,
        mix=mix,
    )


def evaluate(harness: Harness, rank_of, max_rank: int = 25) -> dict:
    """Tính MRR tổng và theo từng lớp.

    `rank_of(rows)` nhận chỉ số các dòng truy vấn của một phân tử và trả về
    thứ hạng 1-based của đáp án, hoặc None nếu không xếp được.
    """
    from .metrics import reciprocal_rank

    df = pd.DataFrame({
        "mol": pd.factorize(harness.answer_key)[0],
        "key": harness.answer_key,
        "cls": harness.query_class,
    })
    ranks, classes = [], []
    for mi, g in df.groupby("mol", sort=False):
        ranks.append(rank_of(g.index.to_numpy(), g["key"].iloc[0]))
        classes.append(int(g["cls"].iloc[0]))
    ranks = np.array([np.nan if r is None else r for r in ranks], dtype=float)
    classes = np.array(classes)

    rr = np.where(np.isnan(ranks), 0.0, 1.0 / np.clip(ranks, 1, max_rank))
    rr = np.where(np.isnan(ranks) | (ranks > max_rank), 0.0, rr)

    out = {"n_molecules": len(ranks), "mrr": float(rr.mean()),
           "ranked": int((~np.isnan(ranks)).sum()), "mix": harness.mix}
    for c in (CLASS1, CLASS2, CLASS3):
        m = classes == c
        out[f"n_class{c}"] = int(m.sum())
        out[f"mrr_class{c}"] = float(rr[m].mean()) if m.any() else float("nan")
        if m.any():
            r = ranks[m]
            out[f"top1_class{c}"] = float(np.mean(r == 1))
    return out
