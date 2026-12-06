"""Theo doi 2 luot nop 2026-11-12 (baseline repro + union sach), in 1 dong moi khi co ket qua.

Chay boi Monitor. Moi dong stdout = 1 thong bao.
"""

import json
import time
import urllib.request

TOK = open("/home/nguyenhuucong/.kaggle/access_token").read().strip()
URL = (
    "https://www.kaggle.com/api/v1/competitions/submissions/list/"
    "enveda-CASMI26-molecule-id-mass-spectra"
)
WATCH = {58280382: "baseline_repro", 58279637: "c2union_clean"}
DEADLINE = time.time() + 21600

solved = {}
while time.time() < DEADLINE:
    try:
        req = urllib.request.Request(URL, headers={"Authorization": "Bearer " + TOK})
        data = json.load(urllib.request.urlopen(req, timeout=60))
    except Exception as exc:  # noqa: BLE001 - phai bao loi, khong duoc im lang
        print(f"POLL_FAIL {type(exc).__name__}: {exc}", flush=True)
        time.sleep(180)
        continue
    for row in data:
        ref = row.get("ref")
        if ref in WATCH and ref not in solved and row.get("status") != "pending":
            solved[ref] = row.get("status")
            print(
                f"{WATCH[ref]} ref={ref} -> {row.get('status')} "
                f"score={row.get('publicScore')} err={row.get('errorDescription')}",
                flush=True,
            )
    if len(solved) == len(WATCH):
        break
    time.sleep(180)
else:
    print(f"WATCH_TIMEOUT con pending: {sorted(set(WATCH) - set(solved))}", flush=True)
