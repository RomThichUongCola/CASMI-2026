#!/usr/bin/env python3
"""Vòng nộp bài — MỘT tiến trình, và NGHE LỜI Retry-After.

Vì sao viết lại bằng Python thay vì bash: API của Kaggle trả header `Retry-After` khi
bị giới hạn tốc độ (429). Ngày 21/10 ta bị cấm **29 giờ** (`Retry-After: 105450`) vì
bốn tiến trình cùng gọi API mỗi 3 phút. Script bash không đọc được header đó nên
chỉ biết "thử lại sau 45 phút" — tức tiếp tục gọi và có thể kéo dài lệnh cấm.

Nguyên tắc:
  * 429  -> đọc Retry-After, NGỦ ĐÚNG số giây đó (+2 phút đệm), rồi mới thử lại.
  * 403 'competitions.participate' -> hết lượt trong ngày; ngủ tới 17:00 UTC (mốc
    reset của tài khoản, giờ địa phương UTC+7) rồi thử lại.
  * 403 khác / lỗi khác -> thử lại sau 10 phút, KHÔNG tăng tần suất.
  * chỉ MỘT tiến trình chạy bản này. Tự chống trùng bằng artifacts/submitted.txt.
"""

import json
import re
import subprocess
import sys
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
ART = Path("artifacts")
TARGETS = ART / "submit_targets.txt"
DONE = ART / "submitted.txt"
LOG = ART / "submit_loop.log"
STATE = ART / "submit_state.json"
TOKEN_PATH = Path(os.path.expanduser("~/.kaggle/access_token_289"))

BASE_WAIT = 600      # 10 phút giữa hai vòng thử khi không có lý do đặc biệt
BAN_MARGIN = 120     # đệm thêm 2 phút sau Retry-After
GAP = 90             # nghỉ GIỮA hai lượt nộp trong cùng một vòng (chống 429)

# LỊCH NỘP TRONG NGÀY: 2 đợt, 3 lượt rồi 2 lượt, cách nhau nhiều tiếng.
# "Ngày" của hạn mức là cửa sổ [17:00 UTC hôm nay, 17:00 UTC mai) — mốc reset là
# 17:00 UTC (tức 00:00 giờ địa phương UTC+7).
BATCH_PLAN = [3, 2]
# 8 giờ giữa đợt 1 và đợt 2 — người dùng chốt 22/10. Đợt 1 chạy ngay khi hết lệnh cấm
# (~07:45 UTC) nên đợt 2 rơi vào ~15:45, vẫn còn hơn 1 giờ trước khi cửa sổ hạn mức
# đóng lúc 17:00 UTC. Nếu đợt 1 trượt muộn hơn 09:00 thì phải xem lại con số này.
BATCH_GAP_S = 8 * 3600


def window_start(now: datetime) -> datetime:
    """Mốc 17:00 UTC gần nhất — cửa sổ hạn mức hiện tại."""
    nxt = now.replace(hour=17, minute=0, second=0, microsecond=0)
    if now < nxt:
        nxt -= timedelta(days=1)
    return nxt


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def save_state(st: dict) -> None:
    try:
        STATE.write_text(json.dumps(st, indent=1))
    except Exception:
        pass


def slug_for(name: str) -> str:
    """Slug THẬT của kernel.

    KHÔNG được ghép từ tên: `apexfull_ds` có slug `casmi26-sub-apexfull-ds`
    (dấu gạch nối), còn tên trong hàng nộp dùng gạch dưới. Ghép tay sẽ gửi tới
    kernel không tồn tại và bài nộp hỏng âm thầm — đúng lỗi đã mắc.
    Đọc thẳng từ kernel-metadata.json của biến thể tương ứng.
    """
    meta = Path(f"kaggle/submit-{name}/kernel-metadata.json")
    if meta.exists():
        try:
            kid = json.loads(meta.read_text()).get("id")
            if kid:
                return kid
        except Exception:
            pass
    return f"cngnguynhuuz/casmi26-sub-{name}"


def say(msg: str) -> None:
    line = f"[{datetime.now(timezone.utc):%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def submit(name: str, ver: str, msg: str):
    """Trả về ('ok'|'quota'|'ratelimit'|'other', thông tin).

    DÙNG CLI `kaggle competitions submit`, KHÔNG gọi REST `api/v1/...CreateCodeSubmission`.
    Ngày 22/10 phát hiện endpoint REST cũ trả 403 `Permission 'competitions.participate'
    was denied` cho MỌI lần gọi, trong khi CLI (đi qua SDK mới api.kaggle.com/v1) nộp
    được bình thường và trả "N submissions remaining today". Suốt từ 20/10 vòng nộp
    Python chưa từng nộp được lượt nào — toàn bộ lượt nộp thành công đều do các script
    bash gọi CLI. Ghi nhớ: đừng tự dựng lại đường REST.

    `ver` = "latest" ⇒ BỎ `-v` ⇒ Kaggle lấy phiên bản mới nhất của kernel.
    """
    env = dict(os.environ, KAGGLE_API_TOKEN=str(TOKEN_PATH))
    cmd = ["kaggle", "competitions", "submit", "-c", COMP,
           "-k", slug_for(name), "-f", "submission.csv"]
    if str(ver).strip().lower() not in ("latest", "auto", ""):
        cmd += ["-v", str(int(str(ver).lstrip("vV")))]
    cmd += ["-m", msg[:250]]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    except Exception as e:
        return "other", f"{type(e).__name__}: {e}"[:160]
    out = (p.stdout or "") + (p.stderr or "")
    low = out.lower()
    if "submissions remaining" in low or "successfully submitted" in low:
        return "ok", out.strip()[:200]
    if "exceeded" in low or "has been reached" in low or "maximum number of submissions" in low:
        return "quota", out.strip()[:200]
    if "429" in out or "too many requests" in low:
        m = re.search(r"retry[- ]after[:\s]+(\d+)", low)
        return "ratelimit", int(m.group(1)) if m else 3600
    return "other", f"exit={p.returncode} {out.strip()[:160]}"


def next_quota_reset() -> int:
    """Mốc reset lượt nộp: 17:00 UTC (tức 00:00 giờ địa phương UTC+7)."""
    now = datetime.now(timezone.utc)
    nxt = now.replace(hour=17, minute=0, second=0, microsecond=0)
    if now >= nxt:
        nxt += timedelta(days=1)
    return int((nxt - now).total_seconds())


def main() -> None:
    ART.mkdir(exist_ok=True)
    TARGETS.touch(exist_ok=True)
    DONE.touch(exist_ok=True)
    if "--check" in sys.argv:
        print("MỤC TIÊU → slug thật (kiểm tra, KHÔNG nộp):")
        done = DONE.read_text().split()
        for raw in TARGETS.read_text().splitlines():
            parts = raw.strip().split(None, 2)
            if len(parts) < 2:
                continue
            name, ver = parts[0], parts[1]
            state = "đã nộp" if name in done else "CHỜ"
            print(f"  [{state:7s}] {name:16s} v{ver:3s} -> {slug_for(name)}")
        now = datetime.now(timezone.utc)
        ws = window_start(now)
        print(f"\nLỊCH: cửa sổ hạn mức [{ws:%m-%d %H:%M} → {ws + timedelta(days=1):%m-%d %H:%M} UTC)")
        print(f"  đợt 1: {BATCH_PLAN[0]} lượt · đợt 2: {BATCH_PLAN[1]} lượt · "
              f"cách nhau {BATCH_GAP_S // 3600} giờ")
        print(f"  cửa sổ kế tiếp mở lúc {ws + timedelta(days=1):%m-%d %H:%M} UTC; "
              f"đợt 1 chạy ngay khi hết lệnh cấm")
        st = load_state()
        print(f"  trạng thái hiện tại: {st}")
        return
    say("bắt đầu vòng nộp (một tiến trình, tôn trọng Retry-After)")
    # Lệnh cấm còn hiệu lực thì NGỦ nguyên xi — không dò API sớm. Việc này
    # quan trọng khi supervisor khởi động lại vòng nộp: không có nó, mỗi lần
    # khởi động lại là một lần gọi API thừa trong lúc đang bị cấm.
    st0 = load_state()
    try:
        retry_until = float(st0.get("retry_until", 0) or 0)
    except (TypeError, ValueError):
        retry_until = 0.0
    delay = retry_until - time.time()
    if delay > 0:
        say(f"còn lệnh cấm {int(delay)}s — ngủ tới "
            f"{datetime.fromtimestamp(retry_until, timezone.utc):%m-%d %H:%M} UTC")
        time.sleep(delay)
    while True:
        now = datetime.now(timezone.utc)
        ws = window_start(now)
        st = load_state()
        if st.get("window") != ws.isoformat():
            # cửa sổ hạn mức mới -> reset lịch: đợt 1 (3 lượt), đợt 2 (2 lượt)
            st = {"window": ws.isoformat(), "batch": 0, "in_batch": 0,
                  "batch_start": now.isoformat()}
            if retry_until > time.time():
                st["retry_until"] = retry_until
            save_state(st)
            say(f"cửa sổ hạn mức mới (từ {ws:%m-%d %H:%M} UTC) — đợt 1: {BATCH_PLAN[0]} lượt")
        bidx = int(st.get("batch", 0))
        if bidx >= len(BATCH_PLAN):
            # đã xong cả hai đợt của cửa sổ này -> ngủ tới cửa sổ kế tiếp
            nxt = ws + timedelta(days=1)
            secs = max(60, int((nxt - now).total_seconds()))
            say(f"đã xong {sum(BATCH_PLAN)} lượt của cửa sổ này — ngủ {secs}s "
                f"tới {nxt:%m-%d %H:%M} UTC")
            time.sleep(secs)
            continue
        limit = BATCH_PLAN[bidx]
        if int(st.get("in_batch", 0)) == 0 and bidx > 0:
            # chờ đủ khoảng cách giữa hai đợt
            try:
                bstart = datetime.fromisoformat(st["batch_start"])
            except Exception:
                bstart = now
            ready = bstart + timedelta(seconds=BATCH_GAP_S)
            if now < ready:
                secs = int((ready - now).total_seconds())
                say(f"đợt {bidx + 1} chưa tới giờ — ngủ {secs}s (tới {ready:%m-%d %H:%M} UTC)")
                time.sleep(secs)
                continue

        done_names = DONE.read_text().split()
        pending = 0
        submitted_here = 0
        for raw in TARGETS.read_text().splitlines():
            parts = raw.strip().split(None, 2)
            if len(parts) < 2:
                continue
            name, ver = parts[0], parts[1]
            msg = parts[2] if len(parts) > 2 else name
            if name in done_names:
                continue
            pending += 1
            if submitted_here >= limit:
                break                     # hết lượt của đợt này — phần còn lại đợt sau
            kind, info = submit(name, ver, msg)
            if kind == "ok":
                with DONE.open("a") as f:
                    f.write(name + "\n")
                done_names.append(name)
                submitted_here += 1
                st["in_batch"] = int(st.get("in_batch", 0)) + 1
                if int(st["in_batch"]) == 1:
                    st["batch_start"] = now.isoformat()      # mốc để tính khoảng cách
                say(f"ĐÃ NỘP {name} v{ver}  (đợt {bidx + 1}, "
                    f"{st['in_batch']}/{limit} của đợt)")
                save_state(st)
                # Nghỉ giữa hai lượt: 20/10 ta gọi API liên tục mỗi 3 phút và bị 429
                # (cấm 29 giờ). 5 lượt nộp liền nhau cũng là kiểu gọi dồn — nghỉ cho an toàn.
                time.sleep(GAP)
            elif kind == "ratelimit":
                secs = int(info) + BAN_MARGIN
                retry_until = time.time() + secs
                st["retry_until"] = retry_until
                save_state(st)
                say(f"BỊ GIỚI HẠN TỐC ĐỘ khi nộp {name} — Retry-After {int(info)}s, "
                    f"NGỦ {secs}s (tới {datetime.now(timezone.utc)+timedelta(seconds=secs):%m-%d %H:%M} UTC)")
                time.sleep(secs)
                break
            elif kind == "quota":
                secs = next_quota_reset()
                retry_until = time.time() + secs
                st["retry_until"] = retry_until
                save_state(st)
                say(f"HẾT LƯỢT nộp khi thử {name} — ngủ {secs}s tới mốc reset 17:00 UTC")
                time.sleep(secs)
                break
            else:
                # Lỗi khác 429: KHÔNG break — thử mục tiêu tiếp theo, nếu không thì một
                # mục tiêu hỏng sẽ chặn tất cả (sai lầm đã mắc ở bản tuần tự).
                say(f"chưa được {name} v{ver} ({slug_for(name)}): {info}")
        if int(st.get("in_batch", 0)) >= limit:
            # đợt này đủ lượt -> chuyển sang đợt sau, mốc thời gian tính từ lúc đợt kết thúc
            st["batch"] = bidx + 1
            st["in_batch"] = 0
            st["batch_start"] = datetime.now(timezone.utc).isoformat()
            save_state(st)
            say(f"xong đợt {bidx + 1} ({limit} lượt) — đợt {bidx + 2} sau "
                f"{BATCH_GAP_S // 3600} giờ")
            continue
        if pending == 0:
            say("hết mục tiêu — ngủ 30 phút rồi kiểm lại")
            time.sleep(1800)
            continue
        time.sleep(BASE_WAIT)
        continue


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
