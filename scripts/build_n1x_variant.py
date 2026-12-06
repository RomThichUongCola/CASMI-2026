"""Dựng biến thể "N1X": tái hiện bước 16 của thang công khai (LB 0,464).

Bằng chứng: bảng thang bậc trong `guhongbin/casmi26-v497-dg-gate-loose` (ô 57):

    | 13 | GLACIER proxies for molecules without an [M+H]+ spectrum      | 0,456 |
    | 16 | GLACIER proxies kept where ICEBERG scores exist; joint       | 0,464 |
    |    | ICEBERG and GLACIER re-ordering of proxy-covered lists       |       |

Tức hai thay đổi so với bản nền `apexfull_ds_pub` (đang 0,456):

  1. `N1_COMPLEMENT = True` -> `False`
     Bản nền VỨT điểm proxy GLACIER ở những phân tử ICEBERG đã chấm
     (`n1_complement` lọc bỏ chúng). Bước 16 GIỮ lại.
  2. Ô trộn truyền `[{}, _gl]` -> `[_ice, _gl]`
     Bản nền để ICEBERG rỗng nên nó không bao giờ tham gia xếp lại; bước 16 xếp
     lại CHUNG hai mô hình.

Cả hai vá đều phải khớp ĐÚNG MỘT LẦN trong notebook — lệch là dừng, không đoán.

    python scripts/build_n1x_variant.py            # dựng bản nộp
    python scripts/build_n1x_variant.py --holdout  # dựng bản holdout để đo offline
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent
SRC = REPO.parent / "kaggle/submit-apexfull_ds_pub"

PATCHES = [
    ("N1_COMPLEMENT = True", "N1_COMPLEMENT = False",
     "giữ điểm proxy GLACIER ở nơi ICEBERG đã chấm"),
    ("[_form2(s) for s in _candidates], [{}, _gl], [ICE_LAM, GL_LAM]",
     "[_form2(s) for s in _candidates], [_ice, _gl], [ICE_LAM, GL_LAM]",
     "cho ICEBERG tham gia xếp lại chung với GLACIER (ô trộn chính, ô 30)"),
    # Ô 34 dựng lại danh sách TRƯỚC overlay để đối chiếu với bản E004 gốc:
    #     assert ";".join(rebuilt) == controls[mid], "E004 control reconstruction mismatch"
    # Nếu chỉ vá ô 30 mà bỏ ô này, phép dựng lại vẫn dùng luật CŨ (ICEBERG rỗng) nên
    # KHÔNG khớp với danh sách mới ⇒ kernel chết ở ô 34. Đã mắc đúng lỗi này ở lượt
    # chạy n1x v1 ngày 24/10: "AssertionError: E004 control reconstruction mismatch".
    ("        [{}, gl],\n", "        [ice, gl],\n",
     "dựng lại đối chứng E004 phải dùng CÙNG luật trộn (ô 34)"),
]


def apply(nb_path: Path) -> int:
    nb = json.loads(nb_path.read_text())
    changed = 0
    for old, new, why in PATCHES:
        hits = 0
        for cell in nb["cells"]:
            src = "".join(cell.get("source", []))
            n = src.count(old)
            if n:
                cell["source"] = src.replace(old, new).splitlines(keepends=True)
                hits += n
        assert hits == 1, f"vá '{why}': khớp {hits} lần (cần đúng 1) — notebook đổi cấu trúc"
        changed += 1
        print(f"  ✓ {why}")
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    return changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true", help="dựng bản holdout thay vì bản nộp")
    ap.add_argument("--name", default="n1x")
    args = ap.parse_args()

    if args.holdout:
        dst = REPO.parent / "kaggle/holdout" / f"casmi26-ho-apexfull-ds-pub-{args.name}"
        dst.mkdir(parents=True, exist_ok=True)
        nb_dst = dst / "notebook.ipynb"
        # Dựng bản nộp trước (nếu chưa có), rồi chuyển thành bản holdout.
        submit_dir = REPO.parent / "kaggle/submit-apexfull_ds_pub_n1x"
        if not submit_dir.exists():
            print("chưa có bản nộp — chạy không kèm --holdout trước")
            return
        import subprocess
        subprocess.run(
            ["uv", "run", "--no-project", "python", "scripts/build_holdout_notebook.py",
             "--src", str(submit_dir / "notebook.ipynb"), "--name", dst.name],
            check=True, cwd=REPO.parent)
        print(f"→ {nb_dst}")
        return

    dst = REPO.parent / "kaggle/submit-apexfull_ds_pub_n1x"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst)
    print(f"nền: {SRC.name} → {dst.name}")
    apply(dst / "notebook.ipynb")
    meta = json.loads((dst / "kernel-metadata.json").read_text())
    slug = f"casmi26-sub-apexfull-ds-pub-{args.name}"
    meta["id"] = f"cngnguynhuuz/{slug}"
    meta["title"] = slug
    meta.pop("id_no", None)
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"✓ {dst}: {meta['id']}  datasets={len(meta.get('dataset_sources', []))}")


if __name__ == "__main__":
    main()
