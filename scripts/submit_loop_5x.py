#!/usr/bin/env python3
"""Vòng nộp CASMI: 5 lượt/ngày, mỗi lượt cách 5 giờ, bắt đầu 07:00 HN (00:00 UTC).

Đọc artifacts/submit_targets.txt (name ver message). Chỉ nộp khi kernel COMPLETE.
Ghi ledger vào artifacts/submitted.txt và log vào artifacts/submit_loop5.log.
"""

import json, os, re, subprocess, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
ART = Path("artifacts")
TARGETS = ART / "submit_targets.txt"
DONE = ART / "submitted.txt"
LOG = ART / "submit_loop5.log"
TOKEN_PATH = Path(os.path.expanduser("~/.kaggle/access_token_289"))

SLOTS_HN = [7, 12, 17, 22, 3]


def log(msg):
    line = "[%s] %s" % (datetime.now(timezone.utc).strftime("%m-%d %H:%M"), msg)
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def slug_for(name):
    meta = Path("kaggle/submit-%s/kernel-metadata.json" % name)
    if meta.exists():
        try:
            kid = json.loads(meta.read_text()).get("id")
            if kid:
                return kid
        except Exception:
            pass
    return "cngnguynhuuz/casmi26-sub-%s" % name


def kernel_complete(slug):
    try:
        p = subprocess.run(
            ["kaggle", "kernels", "status", slug],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return "COMPLETE" in (p.stdout or "") + (p.stderr or "")
    except Exception:
        return False


def submit(name, ver, msg):
    env = dict(os.environ, KAGGLE_API_TOKEN=str(TOKEN_PATH))
    cmd = [
        "kaggle",
        "competitions",
        "submit",
        "-c",
        COMP,
        "-k",
        slug_for(name),
        "-f",
        "submission.csv",
    ]
    if str(ver).strip().lower() not in ("latest", "auto", ""):
        cmd += ["-v", str(int(str(ver).lstrip("vV")))]
    cmd += ["-m", msg[:250]]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    except Exception as e:
        return "other", ("%s: %s" % (type(e).__name__, e))[:160]
    out = (p.stdout or "") + (p.stderr or "")
    low = out.lower()
    if "submissions remaining" in low or "successfully submitted" in low:
        return "ok", out.strip()[:200]
    if (
        "exceeded" in low
        or "has been reached" in low
        or "maximum number of submissions" in low
    ):
        return "quota", out.strip()[:200]
    if "429" in out or "too many requests" in low:
        m = re.search(r"retry[- ]after[:\s]+(\d+)", low)
        return "ratelimit", int(m.group(1)) if m else 3600
    return "other", "exit=%d %s" % (p.returncode, out.strip()[:160])


def next_slot():
    # Ngày nộp bắt đầu 07:00 HN. Slots: 7h, 12h, 17h, 22h, 3h (mai).
    now_hn = datetime.now(timezone(timedelta(hours=7)))
    day_start = now_hn.replace(hour=7, minute=0, second=0, microsecond=0)
    if now_hn < day_start:
        day_start = day_start - timedelta(days=1)
    seq = [day_start + timedelta(hours=h) for h in (0, 5, 10, 15, 20)]
    for c in seq:
        if c > now_hn:
            return c, c.hour
    return day_start + timedelta(days=1), 7


def main():
    ART.mkdir(exist_ok=True)
    DONE.touch(exist_ok=True)
    log("vòng nộp 5-lượt/ngày (slots 7/12/17/22/3 HN) khởi động")
    while True:
        targets = []
        for raw in TARGETS.read_text().splitlines():
            parts = raw.strip().split(None, 2)
            if len(parts) >= 2:
                targets.append(
                    (parts[0], parts[1], parts[2] if len(parts) > 2 else parts[0])
                )
        done = set(DONE.read_text().split())
        pending = [(n, v, m) for n, v, m in targets if n not in done]
        if not pending:
            log("hết mục tiêu — chờ thêm targets")
            time.sleep(1800)
            continue
        slot, sh = next_slot()
        now_hn = datetime.now(timezone(timedelta(hours=7)))
        wait = int((slot - now_hn).total_seconds())
        if wait > 0:
            log("chờ slot %02d:00 HN — %d phút nữa" % (sh, wait // 60))
            time.sleep(min(wait, 3600))
            continue
        name, ver, msg = pending[0]
        slug = slug_for(name)
        if not kernel_complete(slug):
            log("%s (%s) chưa COMPLETE — chờ 10 phút" % (name, slug))
            time.sleep(600)
            continue
        kind, info = submit(name, ver, msg)
        if kind == "ok":
            with DONE.open("a") as f:
                f.write(name + "\n")
            log("ĐÃ NỘP %s v%s -> %s | %s" % (name, ver, slug, info[:120]))
        elif kind == "quota":
            log("hết lượt — đợi slot sau: %s" % info[:100])
            time.sleep(1800)
        elif kind == "ratelimit":
            log("429 — Retry-After %s s" % info)
            time.sleep(min(int(info) + 120, 3600))
        else:
            log("nộp %s lỗi: %s" % (name, info[:150]))
            time.sleep(900)


if __name__ == "__main__":
    main()
