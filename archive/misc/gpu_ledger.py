#!/usr/bin/env python3
"""Sổ ghi hạn mức GPU và nhịp chạy/nộp trong tuần.

VÌ SAO CẦN: hai hạn mức khác nhau đang chi phối, và chúng KHÔNG cùng độ khan hiếm.

  * 5 lượt NỘP mỗi ngày  -> 35 lượt/tuần. Rẻ.
  * Hạn mức GPU theo tuần -> ~108.000 s (30 h) => **~10 lượt CHẠY/tuần** ở 10.411 s/lượt.

Mỗi bài nộp MỚI đều cần một phiên bản kernel đã chạy xong (phiên bản chưa chạy bị
CreateCodeSubmission trả 400). Nên **số lượt chạy là nút thắt, không phải số lượt nộp**:
trần thực tế là ~10 bài nộp mới/tuần ≈ 1,4/ngày, KHÔNG phải 5/ngày.

Một điểm bất đối xứng quan trọng: lần chạy CHẤM ĐIỂM của Kaggle (khi nộp) không trừ hạn
mức của ta — ngày 22/10, 5 lượt nộp vẫn chạy xong trong lúc hạn mức đã cạn. Chỉ những
lượt TA tự chạy để tạo phiên bản mới mới bị tính.

Dùng:
    python scripts/gpu_ledger.py            # tình trạng + số lượt chạy còn lại
    python scripts/gpu_ledger.py --json     # cho script khác đọc
"""
from __future__ import annotations

import json
import re
import os
import subprocess
import sys

TOKEN = os.path.expanduser("~/.kaggle/access_token_289")
KAGGLE_PY = "/home/nguyenhuucong/.local/share/uv/tools/kaggle/bin/python"

# Đo từ artifacts/holdout_runs/apexfull-ds-pub-tb/run_manifest.json (secs 10411).
SECS_PER_RUN = 10411
# Trần tuần theo thông điệp lỗi của Kaggle ("Maximum weekly GPU quota of 30.00 hours").
WEEK_CAP_S = 30 * 3600
# API trả totalTimeAllowed 21600 s; con số đó KHÔNG khớp thực tế (tuần trước đã dùng
# tới 29.815 s rồi mới bị chặn), nên dùng nó làm mốc tham khảo, không làm trần.
API_ALLOWED_S = 6 * 3600

CODE = (
    "import json\n"
    "from kaggle.api.kaggle_api_extended import KaggleApi\n"
    "a=KaggleApi();a.authenticate()\n"
    "with a.build_kaggle_client() as k:\n"
    "    r=k.kernels.kernels_api_client.get_accelerator_quota_statistics()\n"
    "    print(json.dumps({'gpu': str(r.gpu_quota), 'tpu': str(r.tpu_quota),\n"
    "                      'refresh': str(r.quota_refresh_time)}))\n"
)


def quota() -> dict:
    env = dict(os.environ, KAGGLE_API_TOKEN=TOKEN)
    p = subprocess.run([KAGGLE_PY, "-c", CODE], capture_output=True, text=True, env=env)
    for line in (p.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(((p.stderr or p.stdout or "không đọc được hạn mức")[-300:]))


def parse_secs(field: str) -> float:
    """API trả chuỗi DỊ DẠNG: '322.750194.0s', '43047.783402.0s', '0s'.

    Số thật là phần trước dấu 's', nhưng dính thêm một đuôi '.0' lạ. Bỏ 's', nếu còn
    từ hai dấu chấm trở lên thì cắt đuôi cuối, rồi đổi sang float.
    """
    m = re.search(r'"%s":\s*"([0-9.]+)s"' % field, str(_RAW[0]))
    t = m.group(1) if m else "0"
    if t.count(".") >= 2:
        t = t.rsplit(".", 1)[0]
    try:
        return float(t)
    except ValueError:
        return 0.0


_RAW: list = [""]


def main() -> None:
    q = quota()
    _RAW[0] = q["gpu"]
    used = parse_secs("timeUsed")
    reserved = parse_secs("timeReserved")
    left = max(0.0, WEEK_CAP_S - used - reserved)
    runs_left = left // SECS_PER_RUN
    per_day = runs_left / 7.0
    if "--json" in sys.argv:
        print(json.dumps(dict(used=used, reserved=reserved, left=left,
                              runs_left=runs_left, refresh=q["refresh"])))
        return
    print(f"đã dùng      : {used:>9,.0f} s  ({used/3600:.2f} h)")
    print(f"đang giữ chỗ : {reserved:>9,.0f} s  ({reserved/3600:.2f} h)  <- phiên đang chạy")
    print(f"trần tuần    : {WEEK_CAP_S:>9,.0f} s  ({WEEK_CAP_S/3600:.0f} h)")
    print(f"còn dùng được: {left:>9,.0f} s  ({left/3600:.2f} h)")
    print(f"mốc reset    : {q['refresh']}")
    print(f"một lượt chạy: {SECS_PER_RUN:>9,.0f} s  ({SECS_PER_RUN/3600:.2f} h)")
    print(f"-> còn {runs_left:.0f} lượt chạy  =  {per_day:.1f} lượt/ngày nếu rải đều 7 ngày")
    print()
    print("NHỊP KHUYẾN NGHỊ")
    print("  * Nút thắt là LƯỢT CHẠY (~10/tuần), không phải lượt nộp (35/tuần).")
    print("  * Vì mỗi bài nộp mới cần một lượt chạy, trần thực tế ~1,4 bài/ngày.")
    print("  * Đẩy với `-t 14400` (4 h) thay vì mặc định 12 h: Kaggle GIỮ CHỖ toàn bộ")
    print("    timeout của phiên, nên timeout 12 h khoá 12 h hạn mức cho một lượt chạy")
    print("    chỉ dùng ~2,9 h. Hai phiên song song 12 h = 24 h bị khoá trong trần 30 h.")
    print("  * KHÔNG nộp lại kernel đã nộp — cùng notebook, cùng tập ẩn, ra đúng điểm cũ.")
    print("  * Lượt nộp thừa trong ngày để trống; đừng nộp bài cũ cho đủ KPI.")


if __name__ == "__main__":
    main()
