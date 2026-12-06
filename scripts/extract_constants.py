"""Rút các HẰNG SỐ CẤU HÌNH từ notebook công khai để so với notebook nền của ta.

Vì sao không diff theo ô: notebook điểm cao thường viết lại toàn bộ nên diff theo ô chỉ
ra hàng nghìn dòng nhiễu. Thứ thực sự khác nhau và đáng bắt chước là **hằng số**: ngân
sách ICE/GLACIER, các ngưỡng, cờ bật/tắt kênh, dataset nguồn.

Chỉ đọc mã, KHÔNG chạy notebook của người khác.

    python scripts/extract_constants.py <notebook|thư mục> [...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAT = re.compile(r"^\s*([A-Z][A-Z0-9_]{2,})\s*=\s*(.+?)\s*(?:#.*)?$")

# Hằng số đáng so
WANT = re.compile(
    r"(BUDGET|LAM|TAU|TH|TOPN|ALPHA|KRR|LAMBDA|POP|ICE|GL_|N1|REL|DEPTH|WINDOW|"
    r"TOPN|PSIM|FRAG|GATE|SHIELD|UNION|LOTUS|C3|R3|E2|TOP)")
SKIP = re.compile(r"(SEED|SHA|PATH|DIR|FILE|URL|VERSION|PYTHON|RDKIT|_H$)")


def cells(p: Path) -> list[str]:
    nb = json.loads(p.read_text())
    return ["".join(c.get("source", [])) for c in nb.get("cells", [])]


def consts(src: str) -> dict[str, str]:
    out = {}
    for line in src.splitlines():
        m = PAT.match(line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if not WANT.search(k) or SKIP.search(k):
            continue
        if len(v) > 60:
            v = v[:57] + "..."
        out[k] = v
    return out


def main() -> None:
    for arg in sys.argv[1:]:
        folder = Path(arg)
        nb = next(iter(folder.glob("*.ipynb")), None) if folder.is_dir() else folder
        if nb is None:
            print(f"✗ {arg}: không có .ipynb"); continue
        allc: dict[str, str] = {}
        for src in cells(nb):
            for k, v in consts(src).items():
                allc.setdefault(k, v)
        print(f"\n===== {folder.name} ({len(allc)} hằng số)")
        for k in sorted(allc):
            print(f"  {k:24s} = {allc[k]}")


if __name__ == "__main__":
    main()
