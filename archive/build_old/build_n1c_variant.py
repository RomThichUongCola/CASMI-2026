"""Chèn ô N-1c (mạng phân tử transductive trên tập test) vào nền 0,487.

Vì sao có script này
--------------------
``analyticaobscura/casmi-2026`` (LB 0,488) là ``guhongbin/casmi26-v589-alex0484-extlib``
(0,484) **cộng đúng một ô**, không sửa gì khác. Ô đó là N-1c: dựng mạng tương đồng
phổ GIỮA CÁC TRUY VẤN TEST với nhau, rồi cộng điểm lân cận vào thứ hạng ứng viên.

Cơ chế, đọc từ ô:
  - chỉ dùng adduct [M+H]+ / [M-H]-;
  - cắt đỉnh dưới precursor - 1,5; làm tròn 0,01 Da; giữ 120 đỉnh mạnh nhất;
  - cosine có dịch cửa sổ theo chênh precursor, cần >= 6 đỉnh khớp và cos >= 0,6;
  - điểm lân cận của ứng viên = tổng qua hàng xóm của w^4 * sum(trọng số hạng 1-5 của
    hàng xóm * Tanimoto Morgan của ứng viên với từng ứng viên đó);
  - thứ tự cuối = z(-log hạng cũ) + LAM * z(điểm lân cận), LAM = 0,25;
  - chạy TRƯỚC overlay APEX, lỗi thì giữ nguyên submission.

Đây là cơ chế transductive duy nhất đã thấy ở dòng notebook công khai này, và là cơ chế
DUY NHẤT trong toàn bộ khảo sát chạm hạng 1 mà không cần thêm thư viện ngoài.

Bằng chứng: v589 0,484 -> analyticaobscura 0,488 là +0,004, tức khoảng gấp đôi nhiễu
giữa các lượt chạy (±0,002 theo ionwraith) nhưng vẫn dưới bước lượng tử LB (0,008).
Đây là so sánh CHÉO notebook, không phải so bắt cặp. Vì vậy script này dựng bản cô lập:
nền 0,487 đã tái lập ba lần + đúng một ô.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

N1C_SOURCE = ROOT / "kaggle/research-analyticao/casmi-2026.ipynb"
N1C_HEAD = "# ===== N-1c (Fable EK-18)"
# Ô overlay có hai phiên bản trong dòng notebook này: bản một tầng (0.487) và bản
# hai tầng biết adduct (ozertuu). N-1c phải nằm TRƯỚC cả hai, nên nhận cả hai đầu ô
# và khẳng định đúng một ô khớp — không phải "một trong hai xuất hiện".
OVERLAY_HEADS = (
    "# ===== 0.500 APEX OVERLAY: DUAL-BAND EXTERNAL SPECTRAL LIBRARY RANK-1",
    "# ===== 0.500+ APEX OVERLAY: DUAL-TIER ADDUCT-AWARE CALIBRATED",
)


def build(source: Path, output: Path, kernel_id: str) -> None:
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("refusing to build inside the source notebook")
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    notebooks = sorted(output.glob("*.ipynb"))
    if len(notebooks) != 1:
        raise ValueError(f"expected one notebook in {output}, found {len(notebooks)}")
    nb_path = notebooks[0]
    if nb_path.name != "notebook.ipynb":
        nb_path.replace(output / "notebook.ipynb")
        nb_path = output / "notebook.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    texts = ["".join(c["source"]) for c in nb["cells"]]
    if any(t.lstrip().startswith(N1C_HEAD) for t in texts):
        raise ValueError("source already carries the N-1c cell")
    overlay = [
        i for i, t in enumerate(texts)
        if t.lstrip().startswith(OVERLAY_HEADS)  # tuple: khớp một trong hai phiên bản
    ]
    if len(overlay) != 1:
        raise ValueError(f"overlay anchor must match exactly once, matched {len(overlay)}")

    n1c = [
        c for c in json.loads(N1C_SOURCE.read_text(encoding="utf-8"))["cells"]
        if c.get("cell_type") == "code" and "".join(c["source"]).lstrip().startswith(N1C_HEAD)
    ]
    if len(n1c) != 1:
        raise ValueError(f"expected one N-1c cell in the source notebook, found {len(n1c)}")

    # N-1c phải chạy TRƯỚC overlay, đúng như notebook gốc.
    index = overlay[0]
    nb["cells"].insert(index, json.loads(json.dumps(n1c[0])))
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["id"] = kernel_id
    metadata.pop("id_no", None)
    metadata["title"] = kernel_id.split("/")[-1].replace("-", " ")
    metadata["code_file"] = "notebook.ipynb"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"wrote {output}\n  kernel id : {kernel_id}\n"
        f"  chèn ô N-1c tại vị trí {index} (trước overlay ô gốc {index})\n"
        f"  tổng ô   : {len(nb['cells'])}\n"
        f"  nền      : {source.name}\n"
        f"  datasets : {len(metadata.get('dataset_sources') or [])} (kế thừa nguyên)\n"
        f"  kernels  : {metadata.get('kernel_sources') or []} (kế thừa nguyên)"
    )


def main() -> None:
    source = Path(os.environ.get("N1C_SRC", ROOT / "kaggle/pulled-487"))
    output = Path(os.environ.get("N1C_OUT", ROOT / "kaggle/fork-n1c-487"))
    kernel_id = os.environ.get("N1C_ID", "nguynhucng/casmi26-n1c-487")
    build(source, output, kernel_id)


if __name__ == "__main__":
    main()
