"""Dựng lại bảng phá hòa 1<->2 từ output của một lượt holdout, và phân rã theo đặc trưng.

Vì sao có script này: hai lần liền dữ liệu holdout nằm ở /tmp (tmpfs) và bị xoá khi
phiên kết thúc, mất luôn phép đo. Script ghi ra CSV BỀN trong artifacts/holdout_runs/
để mọi phân tích sau chạy lại được mà không tốn lượt GPU nào.

Đầu vào (đều là output kernel, tải bằng `kaggle kernels output`):
  baseline_submission.csv   danh sách TRƯỚC overlay
  submission.csv            danh sách SAU overlay
  fwd_tiebreak_audit.json   d_rrf / d_gl / fired cho từng phân tử
  holdout_groups.json       nhóm FULL / PART
  holdout/truth.csv         đáp án (smiles)

Đầu ra:
  artifacts/holdout_runs/<run>/tiebreak_table.csv
  in bảng phân rã: sửa / phá / bỏ sót, tách theo nhóm và theo lý do bỏ sót.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "artifacts/holdout_runs"


def rank_of(lst, s):
    for i, x in enumerate(lst):
        if x == s:
            return i + 1
    return 0


def load_sub(p):
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x] for m, s in zip(df.molecule_id, df.smiles)}


def build(run: Path) -> pd.DataFrame:
    truth = pd.read_csv(REPO / "data/holdout/truth.csv", dtype={"molecule_id": str})
    tmap = dict(zip(truth.molecule_id, truth.smiles))
    nq = dict(zip(truth.molecule_id, truth.n_query))
    groups = {str(k): str(v) for k, v in json.load(open(run / "holdout_groups.json")).items()}
    aud = json.load(open(run / "fwd_tiebreak_audit.json"))
    rep = aud.get("report", {})
    rows = {str(r["molecule_id"]): r for r in aud.get("rows", [])}
    base = load_sub(run / "baseline_submission.csv")
    post = load_sub(run / "submission.csv")

    recs = []
    for mid, smi in tmap.items():
        r = rows.get(mid, {})
        recs.append(dict(
            molecule_id=mid, group=groups.get(mid, "?"), n_query=nq.get(mid),
            rank_base=rank_of(base.get(mid, []), smi),
            rank_post=rank_of(post.get(mid, []), smi),
            fired=bool(r.get("fired", False)),
            d_rrf=r.get("d_rrf"), d_gl=r.get("d_gl"),
            d_ice=r.get("d_ice"), d_comb=r.get("d_comb"),
        ))
    df = pd.DataFrame(recs)
    df["outcome"] = np.select(
        [(df.rank_base == 1) & (df.rank_post == 1),
         (df.rank_base > 1) & (df.rank_post == 1),
         (df.rank_base == 1) & (df.rank_post > 1),
         (df.rank_base > 1) & (df.rank_post > 1)],
        ["giu", "sua", "pha", "bo_sot"], default="khac")
    df.attrs["report"] = rep
    return df


def mrr(df, col):
    return float((1.0 / df[col].where(df[col] > 0, np.nan)).fillna(0).mean())


def report(df: pd.DataFrame, name: str) -> None:
    print(f"\n{'='*70}\n{name}  (n={len(df)})  report={df.attrs.get('report')}")
    print(f"  MRR trước={mrr(df,'rank_base'):.4f}  sau={mrr(df,'rank_post'):.4f}  "
          f"chênh={mrr(df,'rank_post')-mrr(df,'rank_base'):+.4f}")
    print("\n  --- hạng đáp án TRƯỚC overlay ---")
    for k, c in df.rank_base.value_counts().sort_index().items():
        print(f"    hạng {k:3d}: {c}")
    at2 = df[df.rank_base == 2]
    print(f"\n  đáp án ở hạng 2: {len(at2)}  | sửa {int((at2.outcome=='sua').sum())} "
          f"| phá {int(((df.rank_base==1)&(df.rank_post>1)).sum())}")
    miss = at2[at2.outcome == "bo_sot"]
    if len(miss):
        blk_rrf = miss[miss.d_rrf >= 2.0]
        blk_gl = miss[miss.d_rrf < 2.0]
        print(f"  bỏ sót {len(miss)}: chặn bởi d_rrf>=2: {len(blk_rrf)} | "
              f"GLACIER không ủng hộ: {len(blk_gl)}")
        if len(blk_gl):
            print(f"    nhóm GLACIER: d_gl median={blk_gl.d_gl.median():.3f} "
                  f"| d_rrf median={blk_gl.d_rrf.median():.3f}")
        if len(blk_rrf):
            print(f"    nhóm RRF   : d_gl median={blk_rrf.d_gl.median():.3f}")
    print("\n  --- theo nhóm ---")
    for g, sub in df.groupby("group"):
        a2 = sub[sub.rank_base == 2]
        print(f"    {g:5s} n={len(sub):3d} | hạng1 đúng {int((sub.rank_base==1).sum()):3d} "
              f"| ở hạng2 {len(a2):3d} | sửa {int((a2.outcome=='sua').sum()):3d} "
              f"| phá {int(((sub.rank_base==1)&(sub.rank_post>1)).sum()):3d} "
              f"| MRR {mrr(sub,'rank_base'):.4f}->{mrr(sub,'rank_post'):.4f}")


def main() -> None:
    for run in sorted(RUNS.iterdir()):
        if not (run / "fwd_tiebreak_audit.json").exists():
            print(f"bỏ {run.name}: không có fwd_tiebreak_audit.json")
            continue
        df = build(run)
        out = run / "tiebreak_table.csv"
        df.to_csv(out, index=False)
        report(df, run.name)
        print(f"  -> {out.relative_to(REPO)}  ({len(df)} dòng, {len(df.columns)} cột)")


if __name__ == "__main__":
    main()
