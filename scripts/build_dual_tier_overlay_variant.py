"""Fork v80ens-487 và thay ô overlay APEX bằng bản hai tầng biết adduct.

Giả thuyết cần đo
-----------------
Trong ba notebook công khai đã khảo sát, phụ thuộc ``popwenman/casmi26-scorer-train-v80``
có mặt ở CẢ BA, nhưng ``ionwraith`` (0,487) và ``v589`` (0,484) đều đã gắn nó mà vẫn
ngang bản của ta. Nên v80 không phải nguồn +0,013. Thứ chỉ ``ozertuu`` (tự công bố
0,500+) có là overlay thư viện ngoài **hai tầng, biết adduct**.

Khác biệt so với overlay đang dùng trong ô 23 của ta:

    bản ta        : nm = prec -/+ 1.007276 (+ vài adduct hard-code), TAU=0.82 một tầng,
                    chỉ đẩy lên hạng 1, không kiểm khối lượng chính xác của ứng viên.
    bản ozertuu   : bảng ADDUCT_DELTA đầy đủ, ép tương thích adduct, cổng ExactMolWt
                    <= 15 ppm, ba tầng: >=0.80 đẩy hạng 1 (cựu leader giữ hạng 2),
                    0.72-0.80 chèn hạng 2, 0.65-0.72 nâng ứng viên trong bể lên hạng 2.
                    Audit ghi tier1/tier2/tier3.

Vì sao KHÔNG lấy luôn ``V8='BOTH'`` của ozertuu: bảng công khai mà ``ionwraith`` trích
lại từ alex chilton đo ``V8='BOTH'`` = 0,461 và ``V8='MASS'`` = 0,481, tức bật lại bộ
xếp lại đồng phân làm mất 0,02. Giữ ``MASS`` để biến thể này chỉ đổi đúng một thứ.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE_CELL_HEAD = "# ===== 0.500 APEX OVERLAY: DUAL-BAND EXTERNAL SPECTRAL LIBRARY RANK-1"
TARGET_CELL_HEAD = "# ===== 0.500+ APEX OVERLAY: DUAL-TIER ADDUCT-AWARE CALIBRATED"
OVERLAY_PATH = ROOT / "kaggle/research-ozertuu-0500/0-500-casmi26-dual-neural-physical-isomer.ipynb"


def _load_cells(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cells"]


def build(source: Path, output: Path, kernel_id: str, overlay_source: Path) -> None:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("refusing to build inside the source notebook")
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    notebooks = sorted(output.glob("*.ipynb"))
    if len(notebooks) != 1:
        raise ValueError(f"expected one notebook in {output}, found {len(notebooks)}")
    notebook_path = notebooks[0]
    if notebook_path.name != "notebook.ipynb":
        notebook_path.replace(output / "notebook.ipynb")
        notebook_path = output / "notebook.ipynb"

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    hits = [
        i for i, c in enumerate(nb["cells"])
        if c.get("cell_type") == "code" and "".join(c["source"]).lstrip().startswith(SOURCE_CELL_HEAD)
    ]
    if len(hits) != 1:
        raise ValueError(f"source overlay anchor must match exactly once, matched {len(hits)}")

    overlay = [
        c for c in _load_cells(overlay_source)
        if c.get("cell_type") == "code" and "".join(c["source"]).lstrip().startswith(TARGET_CELL_HEAD)
    ]
    if len(overlay) != 1:
        raise ValueError(f"expected one dual-tier overlay cell, found {len(overlay)}")

    index = hits[0]
    old_len = len("".join(nb["cells"][index]["source"]))
    new_cell = json.loads(json.dumps(overlay[0]))
    new_len = len("".join(new_cell["source"]))
    if new_len <= old_len:
        raise ValueError(f"replacement should be larger ({new_len} vs {old_len}); wrong cell?")
    nb["cells"][index] = new_cell
    notebook_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("kernel_sources"):
        raise ValueError("source must already carry the v80 kernel source")
    metadata["id"] = kernel_id
    metadata.pop("id_no", None)
    metadata["title"] = kernel_id.split("/")[-1].replace("-", " ")
    metadata["code_file"] = "notebook.ipynb"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"wrote {output}\n  kernel id : {kernel_id}\n"
        f"  ô thay    : {index} ({old_len} -> {new_len} ký tự)\n"
        f"  giữ nguyên: V8, LIB_HIT_GATE, NP_PROMO_MARGIN, datasets, kernel_sources"
    )


def main() -> None:
    source = Path(os.environ.get("DT_SRC", ROOT / "kaggle/fork-v80ens-487"))
    output = Path(os.environ.get("DT_OUT", ROOT / "kaggle/fork-v80apex-487"))
    kernel_id = os.environ.get("DT_ID", "nguynhucng/casmi26-v80apex-487")
    build(source, output, kernel_id, OVERLAY_PATH)


if __name__ == "__main__":
    main()
