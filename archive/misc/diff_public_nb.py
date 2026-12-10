"""So sánh notebook công khai mới với notebook nền của ta, theo TỪNG Ô.

Mục đích: trả lời "họ đổi gì để từ 0,456 lên 0,47–0,50?" bằng bằng chứng, không phỏng đoán.
Chỉ ĐỌC mã, không chạy notebook của người khác (dữ liệu tải về là dữ liệu không tin cậy).

Cách dùng:
    python scripts/diff_public_nb.py artifacts/public_nb/<thư mục> [...]
"""
from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASE = REPO / "kaggle/submit-apexfull_ds_pub/notebook.ipynb"


def cells(p: Path) -> list[str]:
    nb = json.loads(p.read_text())
    out = []
    for c in nb.get("cells", []):
        s = "".join(c.get("source", []))
        out.append(s)
    return out


def find_nb(folder: Path) -> Path | None:
    for p in folder.glob("*.ipynb"):
        return p
    for p in folder.glob("*.py"):
        return p
    return None


def main() -> None:
    if not BASE.exists():
        print(f"không thấy notebook nền: {BASE}")
        return
    base = cells(BASE)
    print(f"nền: {BASE.parent.name} ({len(base)} ô)\n")

    for arg in sys.argv[1:]:
        folder = Path(arg)
        nb = find_nb(folder)
        if nb is None:
            print(f"✗ {folder.name}: không có notebook")
            continue
        if nb.suffix == ".py":
            print(f"== {folder.name}: tệp .py (bỏ qua so sánh theo ô)")
            continue
        other = cells(nb)
        print(f"===== {folder.name}  ({len(other)} ô) =====")

        # Căn ô theo nội dung: dùng đặc trưng đầu mỗi ô để ghép
        sig = lambda s: s.strip().splitlines()[0][:70] if s.strip() else ""
        sm = difflib.SequenceMatcher(a=[sig(x) for x in base], b=[sig(x) for x in other], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                # vẫn kiểm tra nội dung có đổi không
                for bi, oj in zip(range(i1, i2), range(j1, j2)):
                    if base[bi].strip() != other[oj].strip():
                        d = list(difflib.unified_diff(
                            base[bi].splitlines(), other[oj].splitlines(),
                            lineterm="", n=1))
                        chg = [l for l in d if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
                        print(f"  ô nền {bi} ~ ô {oj}: ĐỔI NỘI DUNG ({len(chg)} dòng khác)")
                        for l in chg[:14]:
                            print("     ", l[:150])
                continue
            if tag == "replace":
                print(f"  ô nền {i1}..{i2-1} THAY bằng ô {j1}..{j2-1}:")
                d = list(difflib.unified_diff(
                    "\n".join(base[i1:i2]).splitlines(),
                    "\n".join(other[j1:j2]).splitlines(), lineterm="", n=0))
                chg = [l for l in d if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
                for l in chg[:24]:
                    print("     ", l[:150])
                if len(chg) > 24:
                    print(f"      ... ({len(chg)} dòng khác)")
            elif tag == "delete":
                print(f"  ô nền {i1}..{i2-1} BỊ BỎ")
            elif tag == "insert":
                print(f"  ô {j1}..{j2-1} THÊM MỚI:")
                for j in range(j1, j2):
                    head = other[j].strip().splitlines()[:3]
                    for l in head:
                        print("     ", l[:150])
        print()


if __name__ == "__main__":
    main()
