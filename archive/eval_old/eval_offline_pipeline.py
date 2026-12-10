"""Official-Metric Offline Pipeline Evaluator (MRR@25, Top-1, Top-5, Hit@25 per class C1/C2/C3).

Uses RDKit Tautomer-Canonicalized InChIKey14 matching (matching official CASMI-2026 evaluation).
Can compare a candidate `submission.csv` against a baseline `submission_base_val.csv` to measure exact ΔMRR!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()


def _taut_ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    Chem.RemoveStereochemistry(m)
    try:
        m = _TAUT_ENUM.Canonicalize(m)
    except Exception:
        pass
    return Chem.MolToInchiKey(m)[:14]


def score_submission(sub_csv: Path, gt_parquet: Path) -> dict:
    gt = pd.read_parquet(gt_parquet)
    sub = pd.read_csv(sub_csv, dtype=str, keep_default_na=False)
    pred_map = dict(zip(sub["molecule_id"].astype(str), sub["smiles"].astype(str)))

    cache: dict[str, str] = {}

    def _ik(s: str) -> str:
        if s not in cache:
            cache[s] = _taut_ik14(s)
        return cache[s]

    rows = []
    for r in gt.itertuples(index=False):
        mid = str(r.molecule_id)
        cls = str(r.class_label)
        t_ik = _ik(str(r.smiles))
        cands = [s for s in pred_map.get(mid, "").split(";") if s][:25]
        seen_iks = []
        for s in cands:
            cik = _ik(s)
            if cik and cik not in seen_iks:
                seen_iks.append(cik)
        if t_ik in seen_iks:
            rank = seen_iks.index(t_ik) + 1
            mrr = 1.0 / rank
        else:
            rank = 999
            mrr = 0.0
        rows.append({"molecule_id": mid, "class_label": cls, "rank": rank, "mrr": mrr})

    res_df = pd.DataFrame(rows)

    def _agg(sub_df: pd.DataFrame) -> dict:
        n = len(sub_df)
        return {
            "n": n,
            "mrr25": round(float(sub_df["mrr"].mean()), 5),
            "top1": round(float((sub_df["rank"] == 1).mean()), 4),
            "top5": round(float((sub_df["rank"] <= 5).mean()), 4),
            "hit25": round(float((sub_df["rank"] <= 25).mean()), 4),
        }

    out = {"overall": _agg(res_df)}
    for cls in ("C1", "C2", "C3"):
        out[cls] = _agg(res_df.loc[res_df["class_label"] == cls])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True, help="Submission CSV to evaluate")
    ap.add_argument("--base", default="", help="Optional baseline CSV to show per-class delta")
    ap.add_argument("--gt", default="artifacts/offline_pipeline_val/ground_truth.parquet")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    res = score_submission(Path(args.sub), Path(args.gt))
    if args.base and Path(args.base).is_file():
        base_res = score_submission(Path(args.base), Path(args.gt))
        for k in ("overall", "C1", "C2", "C3"):
            res[k]["delta_mrr25"] = round(res[k]["mrr25"] - base_res[k]["mrr25"], 5)
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
