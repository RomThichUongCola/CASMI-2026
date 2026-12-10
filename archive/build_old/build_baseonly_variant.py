"""Biến thể nộp: dùng THẲNG thứ hạng thô của engine (BASE_TAIL_CANDIDATES) thay
cho toàn bộ hậu xử lý (fusion, ICEBERG/GLACIER, tail fill).

Vì sao: trên hai tập độc lập, thứ hạng thô thắng submission cuối rất đậm —
  holdout 400 phân tử (dựng bằng cách BỎ phân tử khỏi train): MRR 0,980 vs 0,830,
  105 ca chỉ BASE đúng, 7 ca ngược lại;
  enveda-180: MRR 0,853 vs 0,538, 75 ca bị đẩy khỏi hạng 1 và 0 ca được cứu.
Nhưng cả hai tập đều "dễ" (tín hiệu thư viện mạnh), nên câu hỏi BASE-vs-fusion
trên tập ẩn chưa từng được trả lời bằng LB. Đây là lượt nộp trả lời nó.

Overlay chạy SAU mọi cell ghi submission.csv; nếu biến không tồn tại thì assert
nổ và submission giữ nguyên bản nền (không im lặng).
"""
from __future__ import annotations

import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "kaggle", "submit-psim8")
OUT = os.path.join(ROOT, "kaggle", "fork-baseonly")
KID = "cngnguynhuuz/casmi26-fork-baseonly"
ANCHOR = "# [bto] base-only"

CELL = '''# [bto] base-only: dung thang thu hang THO cua engine thay cho hau xu ly
import json as _j
import pandas as _pd
assert 'BASE_TAIL_CANDIDATES' in globals(), 'thieu BASE_TAIL_CANDIDATES — dung lai'
_sub = _pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
_rows, _chg, _short = [], 0, 0
for _r in _sub.itertuples(index=False):
    _mid = str(_r.molecule_id)
    _old = [s for s in str(_r.smiles).split(';') if s]
    _b = [x for x in (BASE_TAIL_CANDIDATES.get(_mid) or []) if x and x != 'CCO']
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
    _rows.append((_r.molecule_id, ';'.join(_new)))
_pd.DataFrame(_rows, columns=['molecule_id', 'smiles']).to_csv('submission.csv', index=False)
_j.dump({'changed': _chg, 'short': _short, 'rows': len(_rows)},
        open('basetail_overlay.json', 'w'))
print('[bto] base-only overlay changed', _chg, '/', len(_rows), '| thieu 25:', _short)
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
    meta["title"] = "casmi26 fork baseonly"
    meta["code_file"] = "notebook.ipynb"
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    size = os.path.getsize(p)
    print(f"-> {OUT} | {len(nb['cells'])} cells | {size/1e6:.2f} MB | {KID}")
    assert size < 1e6


if __name__ == "__main__":
    main()
