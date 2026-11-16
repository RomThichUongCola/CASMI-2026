"""Bộ chọn cho kênh sửa-đoạn: bằng chứng PHỔ có xếp được đáp án lên đầu không?

Vì sao có script này
--------------------
`docs/c3-edit-selector.md` đặt ra một phép kiểm phá bác trước khi bỏ công dựng bộ chọn học
được: nếu phần lớn ca trúng chỉ có MỘT ứng viên thì không có gì để chọn. Phép kiểm đó ĐẠT —
mỗi ca trúng nằm lẫn trong trung vị 17-28 ứng viên, chỉ 1/41 (seed 0) và 1/32 (seed 2) có
một ứng viên duy nhất, và trần chọn hoàn hảo là 0,2135 so với 0,0968 hiện tại.

Nhưng "có tập để chọn" không bằng "chọn được". Mọi đặc trưng mô tả PHÂN TỬ đều vô dụng hoặc
đổi dấu giữa các seed (support +0,012/-0,011/-0,016; sai khối -0,016/-0,004/-0,013;
Tanimoto tới parent -0,018/-0,004/-0,022; steps là no-op). Điều đó dễ hiểu: `score` của kênh
là điểm của PARENT truy hồi được, không phải điểm của ứng viên.

Lớp tín hiệu còn lại là **bằng chứng phổ**: chấm từng ứng viên bằng bộ chấm MetFrag-lite của
pipeline (`casmi.frag_rescore.score_molecule`), rồi xếp hạng theo điểm đó.

Đại lượng đo: MRR@25 trên 192 truy vấn, so với (a) thứ tự hiện tại và (b) trần chọn hoàn hảo.
Báo thêm theo nhóm adduct vì bộ chấm chỉ được kiểm định trên adduct proton hoá: `_carriers`
không có nhánh cho `[2M+Na]+`, `[2M+H]+`, `[2M-H]-`, nên các phổ nhị phân bị chiếu sai khối
lượng và mọi đỉnh trượt.

Chạy:
  .venv/bin/python scripts/eval_c3_edit_selector.py \
      --report artifacts/timstof_fragment_editing_adapter_top200_seed0.json \
      --out artifacts/c3_edit_selector_seed0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Gốc repo cũng phải có trên sys.path: kernel numba của frag_rescore dùng cache=True và nạp
# lại module theo tên đầy đủ khi khởi động. Thiếu dòng này, `fragment_levels` trả None cho
# MỌI ứng viên, mọi điểm thành None, phép sắp xếp thành no-op, và bộ chọn phổ trông bằng
# đúng baseline — một thất bại hoàn toàn im lặng. Đã gặp đúng lỗi này khi viết script.
sys.path.insert(0, str(ROOT))

from casmi import frag_rescore  # noqa: E402

MONO_ADDUCTS = ("[M+H]+", "[M-H]-")


def load_spectra(path: Path, wanted: set[str]):
    """Phổ truy vấn + adduct theo khoá: lấy phổ nhiều đỉnh nhất cho mỗi khoá.

    Nhiều phổ cho một cấu trúc là bình thường (nhiều mức va chạm); lấy phổ nhiều đỉnh nhất là
    quy ước sẵn có của `scripts/eval_isomer_separability.py`, giữ hai phép đo so được.
    """
    frame = pd.read_parquet(path)
    frame = frame[frame["key"].astype(str).isin(wanted)]
    best: dict[str, tuple[int, dict, str]] = {}
    for row in frame.itertuples(index=False):
        mz = np.asarray(getattr(row, "mz"), float)
        it = np.asarray(getattr(row, "intensity"), float)
        if not mz.size:
            continue
        it = it / max(float(np.max(it)), 1e-9)
        adduct = str(getattr(row, "adduct", "") or "")
        spectrum = {
            "mz": mz,
            "it": it,
            "prec": float(row.precursor_mz),
            "adduct": adduct or None,
            "mode": -1 if adduct.endswith("-") else 1,
        }
        key = str(row.key)
        if key not in best or mz.size > best[key][0]:
            best[key] = (int(mz.size), spectrum, adduct)
    return {k: (v[1], v[2]) for k, v in best.items()}


def _bucket(adduct: str | None) -> str:
    return "proton" if adduct in MONO_ADDUCTS else "dimer/other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--spectra", type=Path,
                    default=ROOT / "artifacts/gen_train_timstof_30k_meta.parquet")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    report = json.loads(args.report.read_text())
    rows = report["rows"]
    spectra = load_spectra(args.spectra, {str(r["key"]) for r in rows})
    print(f"[sel] {len(rows)} truy vấn, {len(spectra)} có phổ", flush=True)

    cache: dict = {}
    totals = {"all": [0.0, 0.0, 0.0, 0], "proton": [0.0, 0.0, 0.0, 0],
              "dimer/other": [0.0, 0.0, 0.0, 0]}
    spread_totals = {"proton": [0.0, 0.0, 0.0, 0], "dimer/other": [0.0, 0.0, 0.0, 0]}
    per_query = []

    for i, row in enumerate(rows):
        cands = row.get("generated_top25") or []
        truth_key = row["metric_key"]
        if not cands:
            continue
        base_rank = next((j + 1 for j, c in enumerate(cands) if c["key"] == truth_key), None)

        entry = spectra.get(str(row["key"]))
        if entry is None:
            continue
        spectrum, adduct = entry
        scores = frag_rescore.score_molecule(
            [spectrum], [c["smiles"] for c in cands], cache=cache)
        values = [s if s is not None else -1e9 for s in scores]
        spread = max(values) - min(values)
        if all(x is None for x in scores):
            print(f"  [CANH BAO] {row['key']}: moi ung vien tra None "
                  f"(kernel numba nap that bai?)", flush=True)
        order = sorted(range(len(cands)), key=lambda j: (-values[j], j))
        frag_rank = next((p + 1 for p, j in enumerate(order) if cands[j]["key"] == truth_key), None)

        base_rr = 1.0 / base_rank if base_rank else 0.0
        frag_rr = 1.0 / frag_rank if frag_rank else 0.0
        found = 1.0 if base_rank else 0.0
        b = _bucket(adduct)
        for name in ("all", b):
            totals[name][0] += base_rr
            totals[name][1] += frag_rr
            totals[name][2] += found
            totals[name][3] += 1
        if spread > 1e-3:
            spread_totals[b][0] += base_rr
            spread_totals[b][1] += frag_rr
            spread_totals[b][2] += found
            spread_totals[b][3] += 1

        per_query.append(dict(
            key=row["key"], truth=truth_key, n=len(cands), adduct=adduct,
            base_rank=base_rank, frag_rank=frag_rank, score_spread=round(spread, 6),
        ))
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)

    def summarize(name, t):
        n = t[3]
        return {
            "n": n,
            "baseline_mrr": round(t[0] / n, 6) if n else None,
            "fragment_mrr": round(t[1] / n, 6) if n else None,
            "oracle_mrr": round(t[2] / n, 6) if n else None,
            "delta": round((t[1] - t[0]) / n, 6) if n else None,
        }

    result = {
        "report": str(args.report),
        "splits": {k: summarize(k, v) for k, v in totals.items()},
        "discriminating": {k: summarize(k, v) for k, v in spread_totals.items()},
        "per_query": per_query,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    dead = sum(1 for q in per_query if q["score_spread"] == 0.0)
    result["queries_with_zero_spread"] = dead
    if dead == len(per_query):
        print("[CANH BAO NGHIEM TRONG] moi truy van co spread = 0. Bo chon khong lam gi ca; "
              "ket qua 'delta = 0' la loi dung cu, khong phai ket luan.")
    print(json.dumps({k: result[k] for k in ("splits", "discriminating",
                                             "queries_with_zero_spread")}, indent=1,
                     ensure_ascii=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
