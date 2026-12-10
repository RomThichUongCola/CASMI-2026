"""Kiểm tra lãng phí slot trong một submission.csv theo đúng định nghĩa metric.

Metric của ban tổ chức so khớp bằng **14 ký tự đầu InChIKey sau khi chuẩn hóa tautomer**.
Nghĩa là hai ứng viên khác nhau về stereo hoặc tautomer nhưng cùng khung liên kết được
tính là CÙNG một đáp án. Danh sách chỉ có 25 slot, nên mỗi slot trùng khóa là một slot
bị đốt: nó không thể mang lại điểm nào, và nó đã đẩy một ứng viên khác ra khỏi danh sách.

Script chỉ ĐO, không sửa: với mỗi phân tử, đếm số khóa metric phân biệt và số slot lãng
phí; tổng hợp toàn bộ; và ước lượng trần lợi ích nếu thay các slot trùng bằng một ứng
viên đúng (1/rank mới) — con số này là trần, không phải dự đoán.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
MAX_RANK = 25

_te = rdMolStandardize.TautomerEnumerator()
_cache: dict[str, str | None] = {}


def metric_key(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    if smiles in _cache:
        return _cache[smiles]
    key = None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is not None:
            m = _te.Canonicalize(m)
            k = inchi.MolToInchiKey(m)
            if k:
                key = k[:14]
    except Exception:
        key = None
    _cache[smiles] = key
    return key


def canonical(smiles: str) -> str | None:
    try:
        m = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    sub = pd.read_csv(a.sub, dtype=str, keep_default_na=False)
    print(f"{len(sub)} phân tử | {a.sub}")

    rows = []
    for mid, smi in zip(sub.molecule_id, sub.smiles):
        cands = [s for s in str(smi).split(";") if s][:MAX_RANK]
        keys = [metric_key(s) for s in cands]
        ok = [k for k in keys if k]
        smis = [canonical(s) for s in cands]
        sok = [s for s in smis if s]
        uniq_metric = len(set(ok))
        uniq_exact = len(set(sok))
        # slot thứ i có bị "vô dụng" không: khóa của nó đã xuất hiện ở slot trước đó
        seen, dead = set(), 0
        first_dead_rank = None
        for i, k in enumerate(keys, start=1):
            if k is None:
                continue
            if k in seen:
                dead += 1
                if first_dead_rank is None:
                    first_dead_rank = i
            else:
                seen.add(k)
        rows.append(dict(molecule_id=mid, n_cand=len(cands), n_metric=uniq_metric,
                         n_exact=uniq_exact, dead_slots=dead, first_dead_rank=first_dead_rank,
                         unparsable=sum(1 for k in keys if k is None)))

    r = pd.DataFrame(rows)
    print("\n=== slot lãng phí theo metric InChIKey14 ===")
    print(f"  slot trung bình/phân tử      : {r.n_cand.mean():.2f}")
    print(f"  khóa metric phân biệt (TB)   : {r.n_metric.mean():.2f}")
    print(f"  slot chết (TB)               : {r.dead_slots.mean():.2f}")
    print(f"  phân tử có >=1 slot chết     : {(r.dead_slots > 0).sum()} / {len(r)} "
          f"({(r.dead_slots > 0).mean():.1%})")
    print(f"  slot chết ở hạng 1           : {(r.first_dead_rank == 1).sum()}")
    print(f"  SMILES không đọc được        : {int(r.unparsable.sum())}")
    print(f"  trùng theo SMILES chuẩn nhiều hơn theo metric: "
          f"{(r.n_exact < r.n_metric).sum()} phân tử")

    # trần lợi ích: nếu mỗi slot chết (trừ slot 1) được thay bằng một ứng viên đúng
    dead_ranks = []
    for mid, smi in zip(sub.molecule_id, sub.smiles):
        cands = [s for s in str(smi).split(";") if s][:MAX_RANK]
        seen = set()
        for i, s in enumerate(cands, start=1):
            k = metric_key(s)
            if k is None:
                continue
            if k in seen:
                dead_ranks.append(i)
            else:
                seen.add(k)
    dead_ranks = np.asarray(dead_ranks)
    if len(dead_ranks):
        ceiling = float((1.0 / dead_ranks).sum()) / len(r)
        print(f"\n  TRẦN nếu mọi slot chết thành đúng: +{ceiling:.4f} MRR trên tập này")
        print(f"  (trung bình {len(dead_ranks)} slot chết, hạng {dead_ranks.min()}-{dead_ranks.max()})")

    if a.out:
        r.to_csv(a.out, index=False)
        print("->", a.out)


if __name__ == "__main__":
    main()
