"""Đo trên holdout: thứ hạng THÔ của engine (`BASE_TAIL_CANDIDATES`) so với
submission cuối và với PREFUSION_LISTS.

Lý do: trên benchmark enveda-180, base_tail đạt MRR 0,853 còn submission 0,538.
Hai tầng sau có thể đang phá thứ tự — hoặc enveda-180 bị rò rỉ. Holdout CASMI
được dựng bằng cách BỎ phân tử khỏi train (xem holdout/spec.json), nên nó không
rò rỉ và là trọng tài sạch cho câu hỏi này.

Builder chỉ thêm MỘT cell ghi JSON vào cuối notebook holdout; không đổi gì khác.
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "holdout", "casmi26-ho-apexfull_ds_pub_tb5")
OUT = os.path.join(ROOT, "kaggle", "ho-basetail")
KID = "cngnguynhuuz/casmi26-ho-basetail"
ANCHOR = "# [btp] dump"

CELL = '''# [btp] dump thứ hạng thô của engine để phân xử BASE vs FUSION
import json as _j
try:
    _bt = {str(k): list(v) for k, v in BASE_TAIL_CANDIDATES.items()}
except Exception as _e:
    _bt = {}; print('[btp] LOI base_tail', repr(_e))
try:
    _pf = {str(k): list(v) for k, v in PREFUSION_LISTS.items()}
except Exception as _e:
    _pf = {}; print('[btp] LOI prefusion', repr(_e))
try:
    _ids = [str(x) for x in te.molecule_id.unique()]
except Exception as _e:
    _ids = []; print('[btp] LOI ids', repr(_e))
_j.dump({'base_tail': _bt, 'prefusion': _pf, 'ids': _ids},
        open('/kaggle/working/basetail_probe.json', 'w'))
# phai co it nhat mot danh sach khong rong, neu khong phep do vo nghia
assert _bt or _pf, 'ca hai danh sach deu rong — bien khong ton tai trong scope'
print('[btp] base_tail', len(_bt), '| prefusion', len(_pf), '| ids', len(_ids),
      '| do dai TB', round(sum(len(v) for v in _bt.values()) / max(1, len(_bt)), 1))
'''


def main() -> None:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)

    p = os.path.join(OUT, "notebook.ipynb")
    with open(p, encoding="utf-8") as f:
        nb = json.load(f)

    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert joined.count(ANCHOR) == 0, "anchor da ton tai"
    assert "BASE_TAIL_CANDIDATES" in joined, "notebook nguon khong dinh nghia base_tail"

    nb["cells"].append(
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": CELL.splitlines(keepends=True)}
    )
    for c in nb["cells"]:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)

    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    mp = os.path.join(OUT, "kernel-metadata.json")
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    meta["id"] = KID
    meta["title"] = "casmi26-ho-basetail"
    meta["code_file"] = "notebook.ipynb"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    size = os.path.getsize(p)
    print(f"-> {OUT} | {len(nb['cells'])} cells | {size/1e6:.2f} MB | {KID}")
    assert size < 1e6, "qua 1 MB — Kaggle tu choi"


if __name__ == "__main__":
    main()
