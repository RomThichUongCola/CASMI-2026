"""Dựng notebook biến thể từ notebook holdout, bằng cách vá vài hằng số cụ thể.

Mục đích: khi đã có phép đo đầu-cuối trên holdout, muốn so một biến thể thì phải
chạy nó trên ĐÚNG holdout đó — holdout là tất định (danh sách phân tử nằm trong
dataset `casmi26-holdout-h1`), nên hai lần chạy cho một phép so bắt cặp theo phân
tử. Đó là điều kiện để phát hiện được thay đổi nhỏ, thứ mà bảng điểm LB không làm
được vì trần nhiễu ~3 điểm.

Mỗi bản vá là (chỉ số ô, chuỗi cũ, chuỗi mới) và được kiểm tra phải khớp ĐÚNG MỘT
LẦN trong ô đó — vá im lặng trượt là cách chắc chắn nhất để đốt một lượt chạy GPU
mà không biết.

Các hằng số đáng vá, theo bản đồ tầng fusion (đều nằm trong ô 07 trừ khi ghi khác):

    LIB_TAU = 0.9        ngưỡng cổng chặn thư viện phổ (ô 07)
    REL_TH  = 600.0      ngưỡng "bằng chứng PubChem vượt trội" (ô 07)
    ALPHA   = 0.6        trọng số engine 2 trong RRF (ô 25)
    KRR     = 3.0        hằng số làm trơn RRF (ô 25)
    POP_LAM = 0.25       trọng số popularity của kênh PubChem (ô 07)
    POOLPOP_MU = 0.15    trọng số popularity hậu xếp hạng (ô 19)
    ICE_LAM / GL_LAM     trọng số mô phỏng xuôi (ô 07, dùng ở ô 21)
    S_TAU, POP_TAU       ngưỡng thăng hạng PubChem (ô 23)
    SLOTS_AGG / SLOTS_GENTLE  vị trí chèn ứng viên PubChem (ô 07)

Ví dụ:
    uv run python scripts/build_variant_notebook.py --name libtau085 \
        --set '07|LIB_TAU, REL_TH = 0.9, 600.0|LIB_TAU, REL_TH = 0.85, 600.0'
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BASE_NB = Path("kaggle/holdout/casmi26-holdout-h1.ipynb")
BASE_META = Path("kaggle/holdout/kernel-metadata.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="tên biến thể, cũng là slug kernel")
    ap.add_argument("--set", action="append", default=[],
                    metavar="CELL|OLD|NEW", help="bản vá, lặp lại được nhiều lần")
    ap.add_argument("--note", default="", help="ghi chú đưa vào đầu ô 00")
    args = ap.parse_args()

    nb = json.loads(BASE_NB.read_text())
    cells = nb["cells"]
    applied = []
    for spec in args.set:
        parts = spec.split("|")
        if len(parts) != 3:
            raise SystemExit(f"bản vá sai định dạng (cần CELL|OLD|NEW): {spec}")
        ci, old, new = int(parts[0]), parts[1], parts[2]
        src = "".join(cells[ci]["source"])
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"ô {ci}: chuỗi cũ xuất hiện {n} lần, cần đúng 1: {old!r}")
        cells[ci]["source"] = src.replace(old, new, 1).splitlines(keepends=True)
        applied.append(f"ô {ci}: {old!r} -> {new!r}")

    if args.note:
        cells.insert(0, {"cell_type": "markdown", "metadata": {},
                         "source": f"# Biến thể {args.name}\n\n{args.note}\n".splitlines(True)})

    out_dir = Path("kaggle") / f"var-{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9-]", "-", args.name.lower())
    (out_dir / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta["id"] = f"cngnguynhuuz/casmi26-{slug}"
    meta["title"] = f"casmi26-{slug}"
    meta["code_file"] = "notebook.ipynb"
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    print(f"-> {out_dir}/ (id {meta['id']})")
    for a in applied:
        print("   vá:", a)
    if not applied:
        print("   (không có bản vá — bản sao y hệt, dùng để chạy lại đối chứng)")
    print(f"\nĐẩy lên bằng:  kaggle kernels push -p {out_dir}/")


if __name__ == "__main__":
    main()
