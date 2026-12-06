"""Dựng biến thể của bản fork 0,472 với trọng số neural khác.

Ô cấu hình của notebook gốc: `CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)`.
Chỉ đổi hai số đó; mọi thứ khác giữ nguyên (đúng tinh thần phép quét một-biến của tác giả).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.environ.get("SRC_DIR", "fork-lb472")
SRC = os.path.join(ROOT, "kaggle", SRC_DIR, "notebook.ipynb")

W_TOP = float(os.environ.get("W_TOP", "0.25"))
W_MID = float(os.environ.get("W_MID", "0.75"))
RESCUE = int(os.environ.get("RESCUE", "0"))
TAG = os.environ.get("TAG") or f"w{int(round(W_MID*100)):03d}" + (f"r{RESCUE}" if RESCUE else "")
DST = os.path.join(ROOT, "kaggle", f"fork-{TAG}")

nb = json.load(open(SRC))
OLD = "CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)"
NEW = f"CUSTOM = dict(w_top={W_TOP}, w_mid={W_MID}, rescue={RESCUE})"
done = 0
for c in nb["cells"]:
    s = "".join(c["source"])
    if OLD in s:
        c["source"] = s.replace(OLD, NEW).splitlines(keepends=True)
        done += 1
assert done == 1, f"anchor CUSTOM khop {done} lan (phai dung 1)"

os.makedirs(DST, exist_ok=True)
with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(ROOT, "kaggle", SRC_DIR, "kernel-metadata.json")))
meta["id"] = f"cngnguynhuuz/casmi26-fork-{TAG}"
meta["title"] = f"casmi26 fork {TAG}"
meta["code_file"] = "notebook.ipynb"
meta.pop("id_no", None)
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, "|", NEW)
