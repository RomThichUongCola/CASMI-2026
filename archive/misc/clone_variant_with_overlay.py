"""Tạo biến thể nộp mới từ một biến thế có sẵn, bằng cách NỐI thêm một ô overlay.

Dùng cho: biến thể frontier + overlay xếp lại hạng-1 bằng mô hình phổ dự đoán.
Ô overlay tự chứa và tự bảo vệ (thiếu dữ liệu thì giữ nguyên danh sách cũ).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="biến thể nguồn, ví dụ kaggle/submit-apexfull_ds_pub")
    ap.add_argument("--dst", required=True, help="biến thể đích, ví dụ kaggle/submit-apexfull_ds_pub_gre")
    ap.add_argument("--slug", required=True, help="slug kernel đích (không có tiền tố cngnguynhuuz/)")
    ap.add_argument("--code", required=True, help="tệp .py overlay")
    ap.add_argument("--params", default="",
                    help="tham số ghi đè cho overlay, dạng NAME=VAL,NAME=VAL "
                         "(ví dụ GRE_D=2.0,GRE_G=0.0)")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    nb = json.load(open(src / "notebook.ipynb"))
    code = Path(args.code).read_text()
    if args.params.strip():
        prelude = "".join(f"{p.strip()}\n" for p in args.params.split(",") if p.strip())
        nb["cells"].append({
            "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": prelude.splitlines(keepends=True),
        })
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    })

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    json.dump(nb, open(dst / "notebook.ipynb", "w"), indent=1, ensure_ascii=False)
    m = json.load(open(dst / "kernel-metadata.json"))
    m["id"] = f"cngnguynhuuz/{args.slug}"
    m["title"] = args.slug
    m.pop("id_no", None)
    json.dump(m, open(dst / "kernel-metadata.json", "w"), indent=2, ensure_ascii=False)
    print(f"✓ {dst}: slug={m['id']}  ô={len(nb['cells'])}  datasets={len(m['dataset_sources'])}")
    print(f"  overlay: {args.code}")


if __name__ == "__main__":
    main()
