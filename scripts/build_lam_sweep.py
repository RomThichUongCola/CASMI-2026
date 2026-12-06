"""Dựng biến thể N-1c chỉ đổi đúng một số: trọng số mạng ``LAM``.

Vì sao có script này
--------------------
Notebook ``casmi26-l4-lam035`` (của ta) đã cho 0,492 trên LB, tái lập đúng con số công
khai của ``mathleteutd``. Toàn bộ khác biệt so với nền 0,488 là một dòng gọi
``_n1c(LAM=0.35, TAU=0.6)``. Bảng "What we tried that did not work" của tác giả đã đo
trên LB: LAM 0,25 -> 0,488 ; 0,50 -> 0,484 ; TAU 0,60 -> 0,50 không đổi. Khoảng 0,25-0,50
chỉ có 5 điểm của mathleteutd và đỉnh ở 0,35, nên phần chưa đo là 0,30 / 0,40 / 0,45.

Script này băm đúng một chuỗi neo, khẳng định nó xuất hiện ĐÚNG MỘT LẦN (quy tắc bắt buộc
của repo: patch trượt mà im lặng sẽ nộp lại y nguyên nền và trông như một kết quả null),
rồi ghi ra thư mục kernel mới với id riêng.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "_n1c(LAM=0.35, TAU=0.6)"
REPLACE = "_n1c(LAM={lam}, TAU={tau})"


def build(source: Path, output: Path, kernel_id: str, lam: float, tau: float) -> None:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    nbs = sorted(output.glob("*.ipynb"))
    if len(nbs) != 1:
        raise ValueError(f"expected one notebook in {output}, found {len(nbs)}")
    nb_path = nbs[0]
    if nb_path.name != "notebook.ipynb":
        nb_path.replace(output / "notebook.ipynb")
        nb_path = output / "notebook.ipynb"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    hits = 0
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        hits += src.count(ANCHOR)
    if hits != 1:
        raise ValueError(f"anchor {ANCHOR!r} must occur exactly once, found {hits}")

    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if ANCHOR in src:
            src = src.replace(ANCHOR, REPLACE.format(lam=lam, tau=tau))
            cell["source"] = src.splitlines(keepends=True)
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    meta_path = output / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["id"] = kernel_id
    meta.pop("id_no", None)
    meta["title"] = kernel_id.split("/")[-1]
    meta["code_file"] = "notebook.ipynb"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"wrote {output}\n  id     : {kernel_id}\n  neo    : {ANCHOR}  -> {REPLACE.format(lam=lam, tau=tau)}"
          f"\n  datasets: {len(meta.get('dataset_sources') or [])} (kế thừa nguyên)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="artifacts/pull-l4-lam035")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernel-id", required=True)
    ap.add_argument("--lam", type=float, default=0.35)
    ap.add_argument("--tau", type=float, default=0.6)
    args = ap.parse_args()
    build(ROOT / args.source, ROOT / args.out, args.kernel_id, args.lam, args.tau)


if __name__ == "__main__":
    main()
