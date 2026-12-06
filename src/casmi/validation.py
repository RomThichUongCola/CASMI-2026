"""Thước đo cục bộ có thanh sai số, dựng theo đúng quy tắc chọn truy vấn đo được.

`harness.py` dựng được kịch bản ba lớp nhưng thiếu hai thứ mà đêm nay cần:

  1. **Đúng hình dạng miền truy vấn.** Harness cũ rút phổ ngẫu nhiên trong mỗi
     phân tử và dùng cửa sổ khối lượng (200, 500). Đo trên placeholder cho thấy
     ban tổ chức chọn phổ *có trọng số theo số đỉnh* (xấp xỉ tỉ lệ số đỉnh^0,75)
     và chỉ lấy trong cửa sổ khối lượng trung hòa [246; 439,5]. Rút ngẫu nhiên
     làm truy vấn dễ hơn thực tế một cách hệ thống.

  2. **Thanh sai số.** Cỡ tập ẩn ~400 phân tử, độ lệch chuẩn của RR cỡ 0,30–0,45,
     nên sai số chuẩn của MRR cỡ 1,5–2,3 điểm. Không có khoảng tin cậy thì không
     phân biệt được cải tiến thật với nhiễu — và đây chính là lý do phải có module
     này trước khi làm bất cứ thí nghiệm nào.

Nguyên tắc thống kê: khi so hai biến thể trên CÙNG một miền truy vấn, dùng
bootstrap **có bắt cặp** theo phân tử (cùng một tập resample cho cả hai). So sánh
hai khoảng tin cậy biên với nhau là sai và kém nhạy hơn nhiều lần.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .harness import CLASS1, CLASS2, CLASS3, Harness

ARTIFACTS = Path("artifacts")

# Cửa sổ khối lượng trung hòa đo được từ placeholder.
NEUTRAL_MIN, NEUTRAL_MAX = 246.0, 439.5
# Trần số phổ mỗi phân tử theo phát biểu đề bài.
SPECTRA_CAP = 9
# Số mũ của trọng số chọn phổ. Đo trong miền cho KS(giữ, bỏ) = 0,098 — ưu tiên
# số đỉnh ở mức NHẸ. alpha = 0 cũng khớp phân phối quần thể; 0,25 giữ được cả
# hai đặc điểm (phân phối quần thể và chênh lệch nhẹ trong nội bộ phân tử).
PEAK_WEIGHT = 0.25


def _kept_frac_pool() -> np.ndarray:
    """Phân phối độ phủ mỗi phân tử, đo TRONG MIỀN truy vấn.

    `query_coverage.npy` là độ phủ của 400 phân tử placeholder, tính trên tập
    phổ timsTOF nằm trong cửa sổ khối lượng của chính phân tử đó — không phải
    trên mọi phổ của nó. Trung vị 0,80; 183/400 phân tử giữ hết; chỉ 1 chạm trần.

    Bản đầu của module này dùng `placeholder_provenance.csv` với mẫu số là mọi
    phổ của phân tử, kể cả phổ máy khác — sai, vì nhóm đó không bao giờ là truy
    vấn. Xem scripts/derive_query_domain.py.
    """
    p = ARTIFACTS / "query_coverage.npy"
    if p.exists():
        frac = np.load(p)
        if len(frac) >= 50:
            return frac
    return np.array([0.8])


@dataclass
class Domain:
    """Miền truy vấn dựng theo hình dạng đo được, kèm chỉ số phân tử.

    HỢP ĐỒNG BẮT BUỘC: `StructureIndex.from_meta(meta)` chứa cấu trúc của MỌI
    phân tử, kể cả Class 3. Bên chấm điểm PHẢI trừ `harness.hidden_keys` khỏi bể
    ứng viên, nếu không Class 3 sẽ luôn tìm thấy đáp án và mọi con số về Class 3
    là giả. `scripts/validate_harness.py` kiểm đúng hợp đồng này.
    """

    harness: Harness
    mol_index: np.ndarray      # chỉ số phân tử (0..n-1) của từng dòng truy vấn
    mol_keys: np.ndarray       # inchikey14 của từng phân tử
    seed: int
    peak_weight: float

    def describe(self) -> str:
        return self.harness.describe()


def build_test_shaped(
    meta: pd.DataFrame,
    n_molecules: int = 400,
    mix: tuple[float, float, float] = (0.4, 0.4, 0.2),
    seed: int = 0,
    peak_weight: float = PEAK_WEIGHT,
    mass_range: tuple[float, float] = (NEUTRAL_MIN, NEUTRAL_MAX),
    frac_pool: np.ndarray | None = None,
) -> Domain:
    """Dựng miền truy vấn giống tập ẩn về cỡ, lớp, khối lượng và cách chọn phổ."""
    if abs(sum(mix) - 1.0) > 1e-6:
        raise ValueError(f"mix phải cộng bằng 1, nhận {mix}")

    rng = np.random.default_rng(seed)
    keys = meta["inchikey14"].to_numpy()
    instr = meta["instrument_type"].to_numpy()
    mass = meta["neutral_mass"].to_numpy()
    peaks = meta["num_peaks"].to_numpy().astype(np.float64)

    in_domain = (instr == "timsTOF") & (mass >= mass_range[0]) & (mass <= mass_range[1])
    counts = pd.Series(keys[in_domain]).value_counts()
    eligible = counts[counts >= 2].index.to_numpy()
    n = min(n_molecules, len(eligible))
    chosen = rng.choice(eligible, size=n, replace=False)

    n1 = int(round(n * mix[0]))
    n2 = int(round(n * mix[1]))
    cls_of: dict[str, int] = {}
    for k in chosen[:n1]:
        cls_of[k] = CLASS1
    for k in chosen[n1:n1 + n2]:
        cls_of[k] = CLASS2
    for k in chosen[n1 + n2:]:
        cls_of[k] = CLASS3

    if frac_pool is None:
        frac_pool = _kept_frac_pool()

    is_chosen = pd.Series(keys).isin(cls_of).to_numpy()
    ref_mask = ~is_chosen
    query_mask = np.zeros(len(meta), dtype=bool)
    query_class = np.zeros(len(meta), dtype=np.int8)

    for k, c in cls_of.items():
        rows = np.flatnonzero((keys == k) & in_domain)
        # Số phổ truy vấn: theo tỉ lệ giữ quan sát được, chặn bởi trần đề bài.
        frac = float(rng.choice(frac_pool))
        hi = min(SPECTRA_CAP, len(rows))
        if c == CLASS1:
            # Class 1 nghĩa là phân tử CÒN phổ tham chiếu. Nếu lấy hết phổ làm
            # truy vấn thì nó thành Class 2 — và tự kiểm K1c bắt được đúng lỗi
            # này (136/218 phân tử "Class 1" không còn tham chiếu nào). Chừa lại
            # ít nhất một phổ.
            hi = min(hi, len(rows) - 1)
        kq = int(np.clip(round(frac * len(rows)), 1, max(hi, 1)))
        # Chọn phổ có trọng số theo số đỉnh — đây là điểm khác harness cũ.
        w = np.power(np.clip(peaks[rows], 1.0, None), peak_weight)
        w = w / w.sum()
        q = rng.choice(rows, size=kq, replace=False, p=w)
        if c == CLASS1:
            # Định nghĩa Class 1: phân tử CÓ phổ tham chiếu. Các phổ không được
            # chọn làm truy vấn phải được ĐƯA TRỞ LẠI thư viện. `ref_mask` khởi
            # tạo bằng ~is_chosen nên đã loại cả phân tử; ở đây phải bật lại.
            # (Bản đầu ghi ref_mask[q] = False — vô tác dụng vì q vốn đã False;
            # hậu quả là MỌI phân tử thành Class 2 và cosine luôn trả 0.)
            ref_mask[np.setdiff1d(rows, q)] = True
        query_mask[q] = True
        query_class[q] = c

    hidden = {k for k, c in cls_of.items() if c == CLASS3}
    h = Harness(
        ref_rows=np.flatnonzero(ref_mask),
        query_rows=np.flatnonzero(query_mask),
        query_class=query_class[query_mask],
        answer_key=keys[query_mask],
        hidden_keys=hidden,
        mix=mix,
    )
    codes, uniq = pd.factorize(h.answer_key)
    return Domain(harness=h, mol_index=codes, mol_keys=uniq, seed=seed,
                  peak_weight=peak_weight)


def per_molecule(domain: Domain, rank_of, max_rank: int = 25) -> dict:
    """RR từng phân tử, tách theo lớp và theo độ phủ.

    `rank_of(rows, true_key)` nhận chỉ số các dòng truy vấn của một phân tử trong
    `domain.harness.query_rows` và trả về thứ hạng 1-based, hoặc None.
    """
    h = domain.harness
    n_mol = len(domain.mol_keys)
    ranks = np.full(n_mol, np.nan)
    cls = np.zeros(n_mol, dtype=np.int8)
    for m in range(n_mol):
        rows = np.flatnonzero(domain.mol_index == m)
        cls[m] = h.query_class[rows[0]]
        ranks[m] = np.nan if (r := rank_of(rows, h.answer_key[rows[0]])) is None else r
    covered = ~np.isnan(ranks)
    rr = np.where(covered & (ranks <= max_rank), 1.0 / np.clip(ranks, 1, max_rank), 0.0)
    return {"rr": rr, "cls": cls, "ranks": ranks, "covered": covered,
            "n": n_mol, "n_mol": n_mol}


def _mrr(rr: np.ndarray) -> float:
    return float(rr.mean()) if len(rr) else float("nan")


def bootstrap(res: dict, n_boot: int = 2000, seed: int = 0,
              alpha: float = 0.05) -> dict:
    """Khoảng tin cậy bootstrap theo phân tử, cho MRR tổng và từng lớp."""
    rr, cls = res["rr"], res["cls"]
    rng = np.random.default_rng(seed)
    n = len(rr)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = rr[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    out = {"mrr": _mrr(rr), "lo": float(lo), "hi": float(hi),
           "se": float(boot.std(ddof=1)), "n_molecules": n,
           "coverage": float(res["covered"].mean())}
    for c in (CLASS1, CLASS2, CLASS3):
        m = cls == c
        out[f"n_class{c}"] = int(m.sum())
        if m.any():
            b = rr[idx][:, m].mean(axis=1)
            l, h = np.quantile(b, [alpha / 2, 1 - alpha / 2])
            out[f"mrr_class{c}"] = _mrr(rr[m])
            out[f"lo_class{c}"] = float(l)
            out[f"hi_class{c}"] = float(h)
            cond = res["rr"][m][res["covered"][m]]
            out[f"cond_mrr_class{c}"] = _mrr(cond)
        else:
            out[f"mrr_class{c}"] = float("nan")
    return out


def paired(a: dict, b: dict, n_boot: int = 4000, seed: int = 0) -> dict:
    """Bootstrap CÓ BẮT CẶP cho hiệu MRR của hai biến thể trên cùng miền truy vấn.

    Trả về hiệu (a - b), khoảng tin cậy và xác suất bootstrap rằng a tốt hơn b.
    Bắt cặp theo phân tử là điều kiện để phát hiện được cải tiến nhỏ: hai biến
    thể chia sẻ phần lớn phương sai, phần chung đó triệt tiêu khi lấy hiệu.
    """
    if a["n"] != b["n"]:
        raise ValueError("hai biến thể phải chấm trên cùng một miền truy vấn")
    rng = np.random.default_rng(seed)
    n = a["n"]
    idx = rng.integers(0, n, size=(n_boot, n))
    d = a["rr"][idx].mean(axis=1) - b["rr"][idx].mean(axis=1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    out = {"diff": float(a["rr"].mean() - b["rr"].mean()),
           "lo": float(lo), "hi": float(hi), "p_a_better": float((d > 0).mean()),
           "se": float(d.std(ddof=1))}
    for c in (CLASS1, CLASS2, CLASS3):
        m = a["cls"] == c
        if m.sum() >= 5:
            dd = a["rr"][idx][:, m].mean(axis=1) - b["rr"][idx][:, m].mean(axis=1)
            l, h = np.quantile(dd, [0.025, 0.975])
            out[f"diff_class{c}"] = float(a["rr"][m].mean() - b["rr"][m].mean())
            out[f"lo_class{c}"] = float(l)
            out[f"hi_class{c}"] = float(h)
            out[f"p_class{c}"] = float((dd > 0).mean())
    return out


def scenario_table(res: dict, mixes=None) -> pd.DataFrame:
    """MRR tổng theo các kịch bản tỉ lệ lớp, kèm khoảng tin cậy.

    Vì hành vi của engine với một phân tử chỉ phụ thuộc lớp của nó, MRR theo mọi
    tỉ lệ lớp là trung bình có trọng số của ba MRR theo lớp — đo một lần là đủ.
    """
    if mixes is None:
        mixes = [(1, 0, 0), (0.7, 0.3, 0), (0.5, 0.3, 0.2), (0.4, 0.35, 0.25),
                 (0.34, 0.33, 0.33), (0.3, 0.3, 0.4), (0.2, 0.4, 0.4), (0, 0.5, 0.5)]
    m = {c: res.get(f"mrr_class{c}", float("nan")) for c in (CLASS1, CLASS2, CLASS3)}
    rows = []
    for w1, w2, w3 in mixes:
        rows.append({
            "class1": w1, "class2": w2, "class3": w3,
            "mrr": w1 * m[1] + w2 * m[2] + w3 * m[3],
            "mrr_neu_class3_bang_0": w1 * m[1] + w2 * m[2],
        })
    return pd.DataFrame(rows)


def load_query_rule(path: str | Path = ARTIFACTS / "query_rule.json") -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}
