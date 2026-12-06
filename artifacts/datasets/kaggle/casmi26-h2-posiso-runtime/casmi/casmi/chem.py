"""Hóa học cơ bản: khối lượng đồng vị đơn, công thức, adduct, DBE.

Quy ước khối lượng: mọi giá trị đều là khối lượng đồng vị đơn (monoisotopic),
đơn vị Da. Khối lượng electron được tính tường minh vì với phân tử nhỏ
(~350 Da) bỏ qua nó tạo sai số ~1,5 ppm — lớn hơn cả dung sai ta dùng để lọc.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

# Khối lượng đồng vị đơn của nguyên tử trung hòa (CODATA/CIAAW).
ELEMENT_MASS: dict[str, float] = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "S": 31.97207100,
    "P": 30.97376163,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "Se": 79.9165213,
    "As": 74.9215965,
    "Fe": 55.9349375,
    "Mg": 23.985041700,
    "Ca": 39.96259098,
    "Zn": 63.9291422,
    "Cu": 62.9295975,
    "Mn": 54.9380451,
    "Co": 58.9331950,
    "Ni": 57.9353429,
    "Li": 7.01600455,
    "Al": 26.98153863,
    "Sn": 119.9021966,
    "Pb": 207.9766521,
    "Hg": 201.9706430,
    "Cd": 113.9033585,
    "Ag": 106.9050970,
    "Au": 196.9665687,
    "Pt": 194.9647917,
    "Ti": 47.9479463,
    "V": 50.9439595,
    "Cr": 51.9405075,
    "Mo": 97.9054048,
    "W": 183.9509312,
    "Sb": 120.9038157,
    "Te": 129.9062244,
    "Ba": 137.9052413,
    "Sr": 87.9056125,
    "Rb": 84.9117897,
    "Cs": 132.9054519,
    "Bi": 208.9803987,
    "Ar": 39.96238312,
    "He": 4.002603254,
}

ELECTRON_MASS = 0.00054857990946
PROTON_MASS = ELEMENT_MASS["H"] - ELECTRON_MASS  # 1.007276466

# Regex tách công thức dạng "C12H22O11", "C6H5Cl", "CH3COOH" (không hỗ trợ).
_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")

# Adduct: tên -> (công thức phần cộng thêm, điện tích).
# Điện tích dùng để trừ khối lượng electron: m/z = (M + m_mod − z·m_e) / |z|.
ADDUCTS: dict[str, tuple[str, int]] = {
    "[M+H]+": ("H", 1),
    "[M+Na]+": ("Na", 1),
    "[M+NH4]+": ("NH4", 1),
    "[M+K]+": ("K", 1),
    "[M+Li]+": ("Li", 1),
    "[M-H]-": ("-H", -1),
    "[M+Cl]-": ("Cl", -1),
    "[M+CH2O2-H]-": ("CHO2", -1),  # adduct formate
    "[M+CH3COO]-": ("C2H3O2", -1),  # adduct acetate
    "[M+HCOO]-": ("CHO2", -1),
    "[M+FA-H]-": ("CHO2", -1),
    "[M-H2O+H]+": ("-H2O+H", 1),  # mất nước
    "[M]+": ("", 1),
    "[M]-": ("", -1),
    "[M+H-H2O]+": ("-H2O+H", 1),
}

# Adduct nhị phân: ion mang HAI phân tử trung hòa, nên m/z = 2*M + delta.
#
# Cố ý KHÔNG đặt chúng vào ADDUCTS. Mọi caller của `adduct_delta` tự tính `mz - delta`, và với
# nhị phân phép đó cho ra gấp đôi khối lượng đúng — một con số sai nhưng trông hợp lệ, không
# phải None. Giữ chúng ngoài ADDUCTS thì `adduct_delta` vẫn trả None (hỏng to, thấy được), còn
# `neutral_mass` là entry point duy nhất biết chia đôi.
#
# Đo trên train: 14,1% phổ toàn cục và 28,7% phổ timsTOF thuộc nhóm này (`[2M+Na]+` 190k,
# `[2M+H]+` 92k). Trước bản vá, mọi kênh suy khối lượng trung hòa từ precursor + adduct đều
# bỏ trắng chúng.
MULTIMER_ADDUCTS: dict[str, tuple[str, int]] = {
    "[2M+H]+": ("H", 1),
    "[2M+Na]+": ("Na", 1),
    "[2M+K]+": ("K", 1),
    "[2M+NH4]+": ("NH4", 1),
    "[2M-H]-": ("-H", -1),
    "[2M+CH2O2-H]-": ("CHO2", -1),
}

# Các adduct chỉ có ở test (theo khảo sát phân phối) và adduct đơn phân tử.
MONO_ADDUCTS = frozenset(
    a for a in ADDUCTS if not a.startswith("[2M") and a not in ("[M]+", "[M]-")
)


def adduct_multimer(adduct: str) -> int | None:
    """Số phân tử trung hòa trong ion: 1 cho [M+...], 2 cho [2M+...], None nếu lạ."""
    if adduct in ADDUCTS:
        return 1
    if adduct in MULTIMER_ADDUCTS:
        return 2
    return None


class FormulaError(ValueError):
    """Công thức không đọc được."""


def parse_formula(formula: str) -> dict[str, int]:
    """Tách công thức hóa học thành dict nguyên tố -> số lượng.

    Chấp nhận dạng phẳng "C12H22O11" và dạng có dấu cộng/trừ ở đầu để biểu diễn
    phần sửa đổi (ví dụ "-H2O+H"). Trả về dict rỗng nếu chuỗi rỗng.
    """
    if formula is None:
        raise FormulaError("công thức rỗng")
    f = formula.strip().replace(" ", "")
    if not f:
        return {}
    # Chuẩn hóa các đoạn nối bằng +/- thành dấu của từng đoạn.
    counts: dict[str, int] = {}
    sign = 1
    if f[0] in "+-":
        sign = -1 if f[0] == "-" else 1
        f = f[1:]
    for chunk in re.split(r"([+-])", f):
        if chunk == "+":
            sign = 1
            continue
        if chunk == "-":
            sign = -1
            continue
        if not chunk:
            continue
        for el, num in _FORMULA_TOKEN.findall(chunk):
            if not el:
                continue
            if el not in ELEMENT_MASS:
                raise FormulaError(f"nguyên tố không hỗ trợ: {el!r} trong {formula!r}")
            counts[el] = counts.get(el, 0) + sign * (int(num) if num else 1)
    return counts


@lru_cache(maxsize=200_000)
def monoisotopic_mass(formula: str) -> float | None:
    """Khối lượng đồng vị đơn của công thức, None nếu không phân tích được."""
    try:
        counts = parse_formula(formula)
    except FormulaError:
        return None
    if not counts:
        return None
    return sum(ELEMENT_MASS[el] * n for el, n in counts.items())


def adduct_delta(adduct: str) -> float | None:
    """Chênh lệch m/z giữa ion và phân tử trung hòa: m/z = M + delta.

    delta = khối lượng phần cộng thêm − z · m_e. Với [M+H]+ cho 1.007276,
    với [M+Na]+ cho 22.989221 (không phải 21.982 như khi trừ nhầm proton).
    """
    if adduct not in ADDUCTS:
        return None
    mod, charge = ADDUCTS[adduct]
    try:
        mod_mass = sum(ELEMENT_MASS[el] * n for el, n in parse_formula(mod).items())
    except FormulaError:
        return None
    return (mod_mass - charge * ELECTRON_MASS) / abs(charge)


def _adduct_offset(adduct: str) -> tuple[float, int] | None:
    """(delta, số phân tử) với m/z = multimer*M + delta; None nếu adduct lạ."""
    if adduct in ADDUCTS:
        mod, charge = ADDUCTS[adduct]
        mult = 1
    elif adduct in MULTIMER_ADDUCTS:
        mod, charge = MULTIMER_ADDUCTS[adduct]
        mult = 2
    else:
        return None
    try:
        mod_mass = sum(ELEMENT_MASS[el] * n for el, n in parse_formula(mod).items())
    except FormulaError:
        return None
    return (mod_mass - charge * ELECTRON_MASS) / abs(charge), mult


def neutral_mass(precursor_mz, adduct):
    """Khối lượng phân tử trung hòa suy ra từ m/z precursor và loại adduct.

    Nhận cả scalar lẫn mảng. Với adduct nhị phân `[2M+...]` phải CHIA số phân tử, không chỉ
    trừ delta; đây là lý do hàm này không thể chỉ là `precursor_mz - adduct_delta(adduct)`.
    Phần tử có adduct lạ nhận `nan` thay vì làm hỏng cả mảng.
    """
    if isinstance(adduct, str) or not hasattr(adduct, "__len__"):
        spec = _adduct_offset(str(adduct))
        if spec is None:
            return None
        delta, mult = spec
        return (precursor_mz - delta) / mult
    offsets = [_adduct_offset(str(a)) for a in adduct]
    out = np.full(len(adduct), np.nan, dtype=np.float64)
    mz = np.asarray(precursor_mz, dtype=np.float64)
    for i, spec in enumerate(offsets):
        if spec is not None:
            out[i] = (mz[i] - spec[0]) / spec[1]
    return out


def dbe(formula: str) -> float | None:
    """Số liên kết đôi tương đương (vòng + liên kết pi).

    DBE = C − H/2 − X/2 + N/2 + 1, với X là halogen. Dùng để loại công thức
    bất khả thi về mặt hóa trị khi liệt kê ứng viên theo khối lượng.
    """
    try:
        c = parse_formula(formula)
    except FormulaError:
        return None
    if "C" not in c:
        return None
    halogens = sum(c.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    return c["C"] - (c.get("H", 0) + halogens) / 2 + c.get("N", 0) / 2 + 1


def ppm_error(observed: float, theoretical: float) -> float:
    """Sai số tương đối theo ppm."""
    return (observed - theoretical) / theoretical * 1e6
