#!/usr/bin/env python3
"""Thử MỘT lượt nộp để biết lệnh cấm tốc độ còn hiệu lực không.

Vì sao cần script riêng: lệnh cấm 429 ngày 20/10 xảy ra vì BỐN tiến trình cùng gọi API
mỗi 3 phút. Một phép thử duy nhất thì an toàn; dò dồn thì không. Script này:
  * gọi ĐÚNG MỘT lần, không thử lại;
  * ghi rõ kết quả và `Retry-After` nếu có;
  * nếu thành công thì GHI VÀO artifacts/submitted.txt và xoá `retry_until` để vòng
    nộp tiếp tục phần còn lại, thay vì để hai nơi cùng nộp trùng.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_loop as sl  # noqa: E402


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else None
    lines = [ln.strip() for ln in sl.TARGETS.read_text().splitlines() if ln.strip()]
    done = set(sl.DONE.read_text().split())
    pick = None
    for ln in lines:
        parts = ln.split(None, 2)
        if len(parts) < 2 or parts[0] in done:
            continue
        if target and parts[0] != target:
            continue
        pick = parts
        break
    if pick is None:
        print("không có mục tiêu nào đang chờ")
        return 1
    name, ver = pick[0], pick[1]
    msg = pick[2] if len(pick) > 2 else name

    print(f"gọi API ĐÚNG MỘT LẦN: {name} v{ver} -> {sl.slug_for(name)}")
    kind, info = sl.submit(name, ver, msg)
    now = datetime.now(timezone.utc)
    print(f"[{now:%m-%d %H:%M} UTC] kết quả: {kind} | {info}")

    if kind == "ok":
        with sl.DONE.open("a") as f:
            f.write(name + "\n")
        st = sl.load_state()
        st.pop("retry_until", None)
        sl.save_state(st)
        print(f"✓ ĐÃ NỘP {name} — đã ghi submitted.txt và xoá retry_until")
        return 0
    if kind == "ratelimit":
        st = sl.load_state()
        st["retry_until"] = now.timestamp() + int(info) + sl.BAN_MARGIN
        sl.save_state(st)
        print(f"✗ còn bị cấm thêm {int(info)}s — giữ nguyên lịch")
        return 2
    if kind == "quota":
        print("✗ hết lượt nộp trong cửa sổ này")
        return 3
    print("✗ lỗi khác — không thử lại")
    return 4


if __name__ == "__main__":
    sys.exit(main())
