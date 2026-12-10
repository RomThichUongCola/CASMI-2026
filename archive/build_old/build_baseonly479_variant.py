"""Port thí nghiệm base-only lên nền 0,479.

Nền 0,479 đã có sẵn `e004_candidate_inputs.json` (do runner.py sinh) và module
`outsiders.py`, nhưng nó chỉ dùng `base_tail` làm nguồn `main_tail` để LẤP ĐUÔI
(baseline_rank 26, 27, ...) — không bao giờ đụng hạng 1. Đây là bản dùng thẳng
thứ hạng thô của engine ở mọi hạng.

CHỈ push sau khi lượt nộp 57885906 (trên nền psim8) xác nhận cơ chế.
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "fork-479fch")   # nen 0.479 (da do = 0.479)
OUT = os.path.join(ROOT, "kaggle", "fork-baseonly479")
KID = "cngnguynhuuz/casmi26-fork-baseonly479"
ANCHOR = "# [bto479]"

CELL = '''# [bto479] base-only tren nen 0.479: dung thang thu hang THO cua engine
import json as _j
import os as _os
import pandas as _pd
_c = [_p for _p in ('e004_candidate_inputs.json', '/kaggle/working/e004_candidate_inputs.json')
      if _os.path.exists(_p)]
assert _c, 'khong thay e004_candidate_inputs.json — dung lai'
_payload = _j.load(open(_c[0]))
assert 'base_tail' in _payload, 'payload thieu base_tail'
assert _payload['base_tail'], 'base_tail rong'
_bt = _payload['base_tail']
_sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
_rows, _chg, _short, _n1 = [], 0, 0, 0
for _r in _sub.itertuples(index=False):
    _mid = str(_r.molecule_id)
    _old = [s for s in str(_r.smiles).split(';') if s]
    _b = [x for x in (_bt.get(_mid) or []) if x and x != 'CCO']
    _new = list(dict.fromkeys(_b))[:25]
    if len(_new) < 25:
        _short += 1
    for _x in _old:
        if len(_new) >= 25:
            break
        if _x not in _new:
            _new.append(_x)
    if _new != _old:
        _chg += 1
        if _new and _old and _new[0] != _old[0]:
            _n1 += 1
    _rows.append((_r.molecule_id, ';'.join(_new)))
_pd.DataFrame(_rows, columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
_j.dump({'changed': _chg, 'changed_top1': _n1, 'short': _short, 'rows': len(_rows),
         'base_tail_ids': len(_bt)},
        open('basetail479_overlay.json', 'w'))
print('[bto479] overlay changed', _chg, '/', len(_rows), '| doi hang 1:', _n1, '| thieu 25:', _short)
'''


def main() -> None:
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT)

    p = os.path.join(OUT, "notebook.ipynb")
    with open(p, encoding="utf-8") as f:
        nb = json.load(f)
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert joined.count(ANCHOR) == 0
    assert "outsiders" in joined, "nen nay khong co outsiders — kiem lai nguon"

    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                        "outputs": [], "source": CELL.splitlines(keepends=True)})
    for c in nb["cells"]:
        if isinstance(c["source"], str):
            c["source"] = c["source"].splitlines(keepends=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    mp = os.path.join(OUT, "kernel-metadata.json")
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    meta["id"] = KID
    meta["title"] = "casmi26 fork baseonly479"
    meta["code_file"] = "notebook.ipynb"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    size = os.path.getsize(p)
    print(f"-> {OUT} | {len(nb['cells'])} cells | {size/1e6:.2f} MB | {KID}")
    assert size < 1e6


if __name__ == "__main__":
    main()
