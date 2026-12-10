"""Fork the verified 0.487 notebook and attach a longer-trained neural scorer.

Vì sao có script này
--------------------
Chẩn đoán ngày 2026-11-13 (docs/holdout-diagnosis-400.md) cho thấy mọi luật chỉ chạm
hạng 2-25 đều có trần tác động dưới ngưỡng nhiễu LB (0,008). So cấu trúc ba notebook
công khai 0,500+ với bản 0,487 của ta, khác biệt DUY NHẤT có mặt ở cả ba là phụ thuộc:

    bản 0,487      : dataset bgunshui/casmi26-scorer-v2-model
    cả ba 0,500+   : kernel_sources popwenman/casmi26-scorer-train-v80

``casmi26-scorer-train-v80`` là bản công khai ``sanpier/casmi-spectrum-model-v1``
(Apache-2.0) chạy đúng cấu hình gốc, chỉ đổi ``epochs 16 -> 80``. Nó đã COMPLETE,
đầu ra public (``final_model.pt`` + ``config_used.json``), nên gắn được miễn phí.

Chính markdown của notebook gốc đã ghi kết quả đo: **thay** model riêng cho 0,460
(tệ đi rõ rệt), **trộn** ``0.5*z(public) + 0.5*z(ours)`` mới là hướng đúng. Notebook
gốc đã có sẵn đoạn trộn trong ô 14; nó chỉ suy biến vì không có bundle "ours" nào
được gắn, nên ``_swap_to_ours`` rơi về chính model công khai.

Script này KHÔNG đổi gì khác: cùng 30 ô, cùng danh sách dataset, cùng COMMIT_MODE,
cùng biến thể CUSTOM. Chỉ hai vá, mỗi vá khẳng định khớp đúng một lần:

1. ``rglob`` -> ``sorted(rglob)`` để thứ tự dò không phụ thuộc hệ thống tệp;
2. chọn bundle có ``scorer-train-v80`` trong đường dẫn trước, thay vì ``_hits[0]``.

Vá 2 là bắt buộc: dataset ``bgunshui/casmi26-scorer-v2-model`` vẫn được gắn, nên
không có nó thì bundle "ours" là ai sẽ tuỳ thứ tự rglob.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KERNEL_SOURCE = "popwenman/casmi26-scorer-train-v80"
PREFER_TOKEN = "scorer-train-v80"

OLD_RGLOB = "    for _p in _P('/kaggle/input').rglob('final_model.pt'):"
NEW_RGLOB = "    for _p in sorted(_P('/kaggle/input').rglob('final_model.pt')):"

OLD_PICK = "    _src = _hits[0].parent"
NEW_PICK = (
    "    _prefer = [p for p in _hits if %r in str(p)]\n"
    "    _src = (_prefer or _hits)[0].parent\n"
    "    print('OURS SELECTION:', len(_hits), 'candidates,', len(_prefer), 'preferred', flush=True)"
) % PREFER_TOKEN


def _patch_cell(source: str) -> str:
    for old, new in ((OLD_RGLOB, NEW_RGLOB), (OLD_PICK, NEW_PICK)):
        hits = source.count(old)
        if hits != 1:
            raise ValueError(
                f"anchor must occur exactly once, found {hits}: {old!r}"
            )
        source = source.replace(old, new)
    return source


def build(source: Path, output: Path, kernel_id: str) -> None:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("refusing to build inside the source notebook")
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    notebooks = sorted(output.glob("*.ipynb"))
    if len(notebooks) != 1:
        raise ValueError(f"expected exactly one notebook in {output}, found {len(notebooks)}")
    notebook_path = notebooks[0]
    if notebook_path.name != "notebook.ipynb":
        notebook_path.replace(output / "notebook.ipynb")
        notebook_path = output / "notebook.ipynb"

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    patched = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        text = "".join(cell.get("source", []))
        if OLD_RGLOB in text or OLD_PICK in text:
            cell["source"] = _patch_cell(text).splitlines(keepends=True)
            patched += 1
    if patched != 1:
        raise ValueError(f"expected to patch exactly one cell, patched {patched}")
    notebook_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    original_datasets = list(metadata.get("dataset_sources") or [])
    if "alexchilton/rdkit-2025-3-6-cp313" in original_datasets:
        raise ValueError("source already carries the second RDKit wheel; use a clean source")
    if list(metadata.get("kernel_sources") or []):
        raise ValueError("source already has kernel sources")

    metadata["kernel_sources"] = [KERNEL_SOURCE]
    metadata["id"] = kernel_id
    metadata.pop("id_no", None)
    metadata["title"] = kernel_id.split("/")[-1].replace("-", " ")
    metadata["code_file"] = "notebook.ipynb"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"wrote {output}\n  kernel id      : {kernel_id}\n"
        f"  cells          : {len(nb['cells'])} (1 patched)\n"
        f"  datasets       : {len(original_datasets)} unchanged\n"
        f"  kernel_sources : {KERNEL_SOURCE}\n"
        f"  commit mode    : unchanged ({'fast' if 'COMMIT_MODE' in ''.join(nb['cells'][4]['source']) else '?'})"
    )


def main() -> None:
    source = Path(os.environ.get("V80_SRC", ROOT / "kaggle/pulled-487"))
    output = Path(os.environ.get("V80_OUT", ROOT / "kaggle/fork-v80ens-487"))
    kernel_id = os.environ.get("V80_ID", "nguynhucng/casmi26-v80ens-487")
    build(source, output, kernel_id)


if __name__ == "__main__":
    main()
