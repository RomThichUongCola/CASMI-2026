"""Ghép gk20 (cổng mở 20 parent) + overlay Enveda 0,90 thành một notebook.

Hai cơ chế tác động lên hai tập phân tử khác nhau:
  - overlay Enveda: ca có khớp thư viện mạnh (thường là Class 1/2) — đặt lại hạng 1
  - gk20: ca analog yếu (Class 3) — mở rộng parent cho generator
Nên kỳ vọng cộng dồn. Notebook overlay lấy nguyên văn từ kaggle/submit-pubv28-ev2
(đã chạy smoke) để không lệch mã đã kiểm.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATE = os.path.join(ROOT, "kaggle", "submit-pubv28-gk20")
EV = os.path.join(ROOT, "kaggle", "submit-pubv28-ev2")
DST = os.path.join(ROOT, "kaggle", "submit-pubv28-gk20-ev")
os.makedirs(DST, exist_ok=True)

nb = json.load(open(os.path.join(GATE, "notebook.ipynb")))
evnb = json.load(open(os.path.join(EV, "notebook.ipynb")))
overlay = [c for c in evnb["cells"] if "BEGIN Enveda-180 external reference overlay" in "".join(c["source"])]
assert len(overlay) == 1, "khong tim thay dung 1 o overlay trong ev2"
nb["cells"].append(overlay[0])

with open(os.path.join(DST, "notebook.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False)

meta = json.load(open(os.path.join(GATE, "kernel-metadata.json")))
meta["id"] = "cngnguynhuuz/casmi26-sub-gk20-ev"
meta["title"] = "casmi26-sub-gk20-ev"
meta["code_file"] = "notebook.ipynb"
ds = [d for d in meta.get("dataset_sources", []) if d != "cngnguynhuuz/enveda180-index"]
ds.append("cngnguynhuuz/enveda180-index")
meta["dataset_sources"] = ds
with open(os.path.join(DST, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("wrote", DST, "| cells", len(nb["cells"]), "| datasets", len(ds))
