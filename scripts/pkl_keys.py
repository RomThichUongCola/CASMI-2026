"""Trích xuất 'keys' (InChIKey14) và 'smiles' từ .pkl mà KHÔNG thực thi pickle.

Lý do: các tệp .pkl tải từ Kaggle là dữ liệu của bên thứ ba; `pickle.load` mặc định
có thể thực thi mã tuỳ ý. Ở đây dùng `pickletools.genops` — trình phân tích opcode
thuần túy, không gọi bất kỳ hàm nào được pickle trỏ tới — nên không có rủi ro thực thi.

Hai kiểu lưu đã gặp:
  * list Python:  {'keys': ['AAAA...', ...], 'smiles': ['CCO', ...]}
  * mảng numpy object: {'keys': ndarray(object), 'smiles': ndarray(object)}
Cả hai đều tồn tại các chuỗi phần tử riêng lẻ trong luồng opcode, nên cùng một cách
đọc là được.

Kiểm tra tự thân: số phần tử phải khớp số dòng của mảng mass tương ứng.
"""

from __future__ import annotations

import pickletools
from pathlib import Path

import numpy as np

_KEY_LEN = 14


def looks_like_ik(s: str) -> bool:
    """InChIKey-14 = 14 ký tự A-Z (thực tế InChIKey loại I/O/U, nhưng ta chấp nhận
    cả 26 chữ cái rồi kiểm bằng độ khớp với số dòng mass)."""
    return len(s) == _KEY_LEN and all("A" <= c <= "Z" for c in s)


def extract(path: str | Path, expect: int | None = None) -> dict[str, list[str]]:
    """Đọc 'keys' và 'smiles' bằng phân tích opcode thuần túy.

    expect: nếu biết trước số phần tử (từ mảng mass), dừng ngay khi đủ — tránh
    lẫn phần tử của các mục dict khác.
    """
    data = Path(path).read_bytes()
    out: dict[str, list[str]] = {"keys": [], "smiles": []}
    cur: str | None = None
    for op, arg, _pos in pickletools.genops(data):
        name = op.name
        if name not in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            continue
        if not isinstance(arg, str):
            continue
        if arg == "keys":
            cur = "keys"
            continue
        if arg == "smiles":
            cur = "smiles"
            continue
        if cur == "keys" and looks_like_ik(arg):
            out["keys"].append(arg)
            if expect and len(out["keys"]) >= expect:
                cur = None
        elif cur == "smiles" and arg:
            out["smiles"].append(arg)
            if expect and len(out["smiles"]) >= expect:
                cur = None
    return out


def load_pool(prefix: str, d: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (mass, keys) cho bể có tên prefix (ví dụ 'coco')."""
    d = Path(d)
    mass = np.load(d / f"{prefix}_mass.npy")
    keys = extract(d / f"{prefix}_meta.pkl", expect=len(mass))["keys"]
    if len(keys) != len(mass):
        raise SystemExit(f"{prefix}: số key {len(keys)} != số dòng mass {len(mass)}")
    return mass, np.asarray(keys, dtype=object)


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        r = extract(p)
        print(f"{p}: keys={len(r['keys']):,} smiles={len(r['smiles']):,}")
        if r["keys"]:
            print(f"   keys: {r['keys'][0]} … {r['keys'][-1]}")
        if r["smiles"]:
            print(f"   smiles: {r['smiles'][0][:60]}")
