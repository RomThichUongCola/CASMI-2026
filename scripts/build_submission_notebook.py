"""Dựng notebook NỘP BÀI từ bản gốc, có vá hằng số — khác hẳn notebook holdout.

Phân biệt hai loại notebook, và đừng lẫn:

  - `kaggle/holdout/` và `kaggle/var-*`  -> để ĐO. Chúng thay `test.parquet` bằng
    tập tổng hợp của ta, nên **nộp là sai định danh** (xem mục 4 của sổ).
  - `kaggle/submit-*` (script này)       -> để NỘP. Dựng từ bản gốc
    `kaggle/casmi26-v7c-e006-fraggap.ipynb`, KHÔNG có ô holdout, nên Kaggle chạy
    nó trên tập ẩn thật.

Vá phải khớp ĐÚNG MỘT LẦN trong ô mục tiêu; vá trượt im lặng là cách chắc nhất để
nộp nhầm một bài không thay đổi gì.

    uv run python scripts/build_submission_notebook.py --name libtau080 \\
        --note "..." --set '7|LIB_TAU, REL_TH = 0.9, 600.0|LIB_TAU, REL_TH = 0.8, 600.0'
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

BASE_NB = Path("kaggle/casmi26-v7c-e006-fraggap.ipynb")
BASE_META = Path("kaggle/kernel-metadata.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--set", action="append", default=[], metavar="CELL|OLD|NEW")
    ap.add_argument("--dataset-drop", action="append", default=[], metavar="OWNER/SLUG",
                    help="bỏ một dataset khỏi dataset_sources (ví dụ bản ChEBI cũ)")
    ap.add_argument("--dataset-add", action="append", default=[], metavar="OWNER/SLUG",
                    help="thêm một dataset; notebook tìm tệp bằng find() nên đổi nguồn "
                         "cùng tên tệp là đủ, không phải sửa mã")
    ap.add_argument("--replace-cell", action="append", default=[], metavar="FILE:INDEX",
                    help="THAY ô tại chỉ số đó bằng ô của notebook khác, nguyên văn. Dùng khi "
                         "ô của notebook công khai là BẢN SIÊU TẬP của ô ta (ví dụ ô 21 của "
                         "v465 = ô 21 của ta + 1164 dòng N1A): nối thêm sẽ trùng nội dung, "
                         "thay cả ô thì không. Thứ tự áp: replace-cell TRƯỚC set.")
    ap.add_argument("--append-code", action="append", default=[], metavar="FILE.py",
                    help="nối nội dung một tệp .py làm ô code cuối cùng (dùng cho overlay "
                         "tự viết, không phải mã chép từ notebook ngoài)")
    ap.add_argument("--append-cell", action="append", default=[], metavar="FILE:INDEX",
                    help="chép NGUYÊN VĂN một ô từ notebook khác vào cuối. Dùng cho các ô "
                         "hậu xử lý tự chứa (ví dụ E2R2 của v465) — chép tay là cách chắc "
                         "nhất để làm sai lệch một bản vá đã được đo.")
    args = ap.parse_args()

    nb = json.loads(BASE_NB.read_text())
    cells = nb["cells"]
    applied = []

    for spec in args.replace_cell:
        src_path, _, idx = spec.rpartition(":")
        donor = json.loads(Path(src_path).read_text())["cells"][int(idx)]
        if donor["cell_type"] != "code":
            raise SystemExit(f"ô {idx} của donor không phải code")
        old_cell = cells[int(idx)]
        cells[int(idx)] = {"cell_type": "code", "execution_count": None,
                           "metadata": {}, "outputs": [], "source": donor["source"]}
        applied.append(f"thay ô {idx} bằng ô {idx} của {Path(src_path).name} "
                       f"({len(''.join(donor['source']))} ký tự, thay {len(''.join(old_cell['source']))})")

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

    for spec in args.append_cell:
        src_path, _, idx = spec.rpartition(":")
        donor = json.loads(Path(src_path).read_text())
        cell = donor["cells"][int(idx)]
        cells.append(cell)
        applied.append(f"nối ô {idx} của {Path(src_path).name} "
                       f"({len(''.join(cell['source']))} ký tự, {cell['cell_type']})")

    for f in args.append_code:
        src = Path(f).read_text()
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": src.splitlines(keepends=True)})
        applied.append(f"nối tệp mã {f} ({len(src)} ký tự)")

    if args.note:
        cells.insert(0, {"cell_type": "markdown", "metadata": {},
                         "source": f"# Biến thể nộp bài: {args.name}\n\n{args.note}\n"
                                   .splitlines(True)})

    out_dir = Path("kaggle") / f"submit-{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9-]", "-", args.name.lower())
    (out_dir / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))

    meta = json.loads(BASE_META.read_text())
    meta["id"] = f"cngnguynhuuz/casmi26-sub-{slug}"
    meta["title"] = f"casmi26-sub-{slug}"
    meta["code_file"] = "notebook.ipynb"
    # Bỏ machine_shape: giữ nó thì SaveKernel trả 409 Conflict (xem mục 2.12 của sổ).
    # Giữ docker_image để chạy đúng ảnh Python 3.12 của bản gốc.
    meta.pop("machine_shape", None)
    srcs = list(meta.get("dataset_sources", []))
    for d in args.dataset_drop:
        if d not in srcs:
            raise SystemExit(f"--dataset-drop {d}: không có trong dataset_sources")
        srcs.remove(d)
        applied.append(f"bỏ dataset {d}")
    for d in args.dataset_add:
        if d in srcs:
            raise SystemExit(f"--dataset-add {d}: đã có trong dataset_sources")
        srcs.append(d)
        applied.append(f"thêm dataset {d}")
    meta["dataset_sources"] = srcs
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    print(f"-> {out_dir}/  (id {meta['id']})")
    for a in applied:
        print("   vá:", a)
    if not applied:
        print("   (không vá gì — bản sao y hệt bản gốc)")
    print(f"\nĐẩy:   kaggle kernels push -p {out_dir}/")
    print(f"Nộp:   kaggle competitions submit "
          f"-c enveda-CASMI26-molecule-id-mass-spectra -k {meta['id']}")


if __name__ == "__main__":
    main()
