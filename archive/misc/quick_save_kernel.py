#!/usr/bin/env python3
"""Lưu một phiên bản kernel bằng QUICK_SAVE — KHÔNG chạy, KHÔNG tốn hạn mức GPU.

Vì sao đây là đường đúng cho code competition:
  * Hạn mức GPU tuần chỉ tính cho các phiên kernel TA tự chạy. Ngày 22/10 hạn mức đã
    cạn (29.815 s / 21.600 s) mà 5 lượt nộp vẫn chấm xong bình thường — vì code
    competition KHÔNG dùng bản chạy của ta: khi nộp, Kaggle **tự chạy lại notebook
    trên tập ẩn** bằng hạ tầng của họ (~4,5 giờ), và lần chạy đó không trừ hạn mức.
  * Nên ta chỉ cần một *phiên bản* kernel tồn tại để nộp. `kaggle kernels push` mặc
    định là SAVE_AND_RUN_ALL nên bị chặn khi hết hạn mức; `KernelExecutionType.
    QUICK_SAVE` chỉ lưu mã, không chạy.

Dùng:  python scripts/quick_save_kernel.py kaggle/submit-apexfull_ds_pub_g075
In ra số phiên bản để đem đi nộp.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KAGGLE_API_TOKEN", os.path.expanduser("~/.kaggle/access_token_289"))

from kaggle.api.kaggle_api_extended import KaggleApi          # noqa: E402
from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest  # noqa: E402
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType          # noqa: E402


def quick_save(folder: Path) -> tuple[int | None, str]:
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    code_file = folder / meta.get("code_file", "notebook.ipynb")

    # Chuẩn hóa notebook y như CLI: xoá output, gộp source thành một chuỗi.
    nb = json.loads(code_file.read_text())
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
    text = json.dumps(nb)

    owner, _, slug = meta["id"].partition("/")

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        req = ApiSaveKernelRequest()
        req.id = meta.get("id_no")
        # CLI truyền NGUYÊN chuỗi "owner/tên" vào trường slug (không phải phần sau
        # dấu "/") — truyền thiếu owner thì server trả "Invalid slug".
        req.slug = meta["id"]
        req.new_title = meta.get("title")
        req.text = text
        req.language = meta.get("language", "python")
        req.kernel_type = meta.get("kernel_type", "notebook")
        req.is_private = bool(meta.get("is_private", True))
        req.enable_gpu = bool(meta.get("enable_gpu", False))
        req.enable_tpu = bool(meta.get("enable_tpu", False))
        req.enable_internet = bool(meta.get("enable_internet", True))
        req.dataset_data_sources = list(meta.get("dataset_sources", []))
        req.competition_data_sources = list(meta.get("competition_sources", []))
        req.kernel_data_sources = list(meta.get("kernel_sources", []))
        req.model_data_sources = list(meta.get("model_sources", []))
        req.category_ids = list(meta.get("keywords", []))
        req.docker_image = meta.get("docker_image")
        # ĐIỂM KHÁC BIỆT DUY NHẤT so với `kaggle kernels push`:
        req.kernel_execution_type = KernelExecutionType.QUICK_SAVE
        resp = k.kernels.kernels_api_client.save_kernel(req)

    if resp.error:
        return None, f"LỖI: {resp.error}"
    return resp.versionNumber, resp.url or ""


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    for arg in sys.argv[1:]:
        folder = Path(arg)
        ver, info = quick_save(folder)
        if ver is None:
            print(f"✗ {folder.name}: {info}")
            continue
        print(f"✓ {folder.name}: QUICK_SAVE version {ver}  {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
