"""Chẩn đoán holdout 400 phân tử h0: mất điểm ở đâu và vì sao.

Ba câu hỏi, trả lời bằng số đo chứ không bằng giả thuyết:

1. **Độ phủ hay xếp hạng?** Với mỗi phân tử, đáp án có nằm trong danh sách
   cuối không, ở hạng mấy, và mỗi *nguồn* ứng viên (prefusion / engine2 /
   pubchem / base_tail / fusion_overflow) có chứa đáp án không.
2. **Nếu chọn nguồn tốt nhất thì được bao nhiêu?** MRR trần khi hạng = hạng
   tốt nhất trong các nguồn. Chênh giữa trần này và MRR thật là phần *trộn*
   làm mất, không phải phần *sinh ứng viên* thiếu.
3. **Kẻ thắng đáp án là ai?** Cùng công thức (nhầm đồng phân) hay khác công
   thức, Tanimoto bao nhiêu, lệch khối lượng bao nhiêu ppm.

Đáp án được so bằng InChIKey14 sau chuẩn hóa tautomer — đúng định nghĩa metric
của ban tổ chức (dùng cùng hàm với ``scripts/score_holdout.py``).

    .venv/bin/python scripts/diagnose_holdout_400.py \
        --run-dir artifacts/holdout_runs/apexfull-ds-pub \
        --results artifacts/holdout_e2e_ho_apexfull_ds_pub.csv \
        --out artifacts/holdout_diag_400
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from score_holdout import metric_key  # noqa: E402  (cùng định nghĩa metric)

RDLogger.DisableLog("rdApp.*")

MAX_RANK = 25
SOURCES = ("prefusion", "engine2", "pubchem", "base_tail", "fusion_overflow")
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _smiles_list(source: str, payload) -> list[str]:
    if payload is None:
        return []
    if source == "engine2":
        return list(payload.get("smiles") or [])
    if source == "pubchem":
        return list(payload.get("pc") or [])
    return list(payload or [])


def _formula(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        return rdMolDescriptors.CalcMolFormula(m)
    except Exception:
        return None


def _exact_mass(smiles: str) -> float | None:
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        return float(Descriptors.ExactMolWt(m))
    except Exception:
        return None


def _tanimoto(a: str, b: str) -> float | None:
    ma = Chem.MolFromSmiles(a) if isinstance(a, str) else None
    mb = Chem.MolFromSmiles(b) if isinstance(b, str) else None
    if ma is None or mb is None:
        return None
    return float(DataStructs.TanimotoSimilarity(_FP.GetFingerprint(ma),
                                                _FP.GetFingerprint(mb)))


def _rank_of(keys: list[str], want: str | None):
    if not want:
        return None
    for i, k in enumerate(keys[:MAX_RANK], start=1):
        if k == want:
            return i
    return None


def _diag_one(job) -> dict:
    mid, truth_smiles, group, n_query, final, sources = job
    want = metric_key(truth_smiles)
    final_keys = [metric_key(s) for s in final]
    rank_final = _rank_of(final_keys, want)

    row = {
        "molecule_id": mid,
        "group": group,
        "n_query": n_query,
        "truth_key": want,
        "truth_smiles": truth_smiles,
        "n_final": len(final),
        "rank_final": rank_final,
        "rr_final": 0.0 if rank_final is None else 1.0 / rank_final,
    }
    for src in SOURCES:
        keys = [metric_key(s) for s in _smiles_list(src, sources.get(src))]
        row[f"n_{src}"] = len(keys)
        row[f"rank_{src}"] = _rank_of(keys, want)
        row[f"has_{src}"] = row[f"rank_{src}"] is not None

    present = [row[f"rank_{s}"] for s in SOURCES if row[f"rank_{s}"] is not None]
    row["best_source_rank"] = min(present) if present else None
    row["best_source"] = (
        min((row[f"rank_{s}"], s) for s in SOURCES if row[f"rank_{s}"] is not None)[1]
        if present else None
    )
    row["rr_oracle_source"] = 0.0 if row["best_source_rank"] is None else 1.0 / row["best_source_rank"]

    # Ai đứng trên đáp án ở danh sách cuối?
    leader = final[0] if final else None
    row["leader_smiles"] = leader
    row["leader_key"] = final_keys[0] if final_keys else None
    truth_formula = _formula(truth_smiles)
    leader_formula = _formula(leader) if leader else None
    row["truth_formula"] = truth_formula
    row["leader_formula"] = leader_formula
    row["tanimoto_leader_truth"] = _tanimoto(leader, truth_smiles) if leader else None
    mt = _exact_mass(truth_smiles)
    ml = _exact_mass(leader) if leader else None
    row["mass_truth"] = mt
    row["mass_leader"] = ml
    row["mass_diff_da"] = (None if (mt is None or ml is None) else ml - mt)
    row["mass_diff_ppm"] = (
        None if (mt in (None, 0) or ml is None) else (ml - mt) / mt * 1e6
    )

    if rank_final == 1:
        row["error_type"] = "correct"
    elif not want:
        row["error_type"] = "unkeyable_truth"
    elif rank_final is None:
        row["error_type"] = "not_covered"
    elif leader_formula is not None and leader_formula == truth_formula:
        row["error_type"] = "same_formula"
    else:
        row["error_type"] = "different_formula"

    # Kẻ thắng có mặt trong nguồn nào, ở hạng mấy? (dùng để biết nó từ đâu tới)
    for src in SOURCES:
        keys = [metric_key(s) for s in _smiles_list(src, sources.get(src))]
        row[f"leader_rank_{src}"] = _rank_of(keys, row["leader_key"])
    return row


def _boot_ci(values: np.ndarray, n_boot: int = 8000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot = values[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi), float(boot.std(ddof=1))


def _pct(x: float) -> float:
    return round(100.0 * float(x), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="artifacts/holdout_runs/apexfull-ds-pub")
    ap.add_argument("--results", default="artifacts/holdout_e2e_ho_apexfull_ds_pub.csv")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--out", default="artifacts/holdout_diag_400")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    truth = pd.read_csv(args.truth)
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    cands = json.loads((run / "e004_candidate_inputs.json").read_text())
    prev = pd.read_csv(args.results)

    sub_map = dict(zip(sub.molecule_id, sub.smiles))
    truth_map = {r.molecule_id: (r.smiles, r.group, r.n_query) for r in truth.itertuples()}

    jobs = []
    for mid, (smiles, group, nq) in truth_map.items():
        final = [s for s in str(sub_map.get(mid, "")).split(";") if s]
        sources = {src: cands.get(src, {}).get(mid) for src in SOURCES}
        jobs.append((mid, smiles, group, nq, final, sources))

    with mp.Pool(args.workers) as pool:
        rows = pool.map(_diag_one, jobs, chunksize=8)

    d = pd.DataFrame(rows)
    d = d.sort_values("molecule_id").reset_index(drop=True)
    d.to_csv(out / "per_molecule.csv", index=False)

    # --- 0. Kiểm chứng chéo: chẩn đoán phải tái lập đúng tệp kết quả đã có ----
    merged = d[["molecule_id", "rank_final", "group"]].merge(
        prev[["molecule_id", "rank", "group"]], on="molecule_id", how="inner", suffixes=("", "_prev")
    )
    same = (merged.rank_final.fillna(-1).astype(int) == merged["rank"].fillna(-1).astype(int))
    check = {
        "n_merged": int(len(merged)),
        "rank_mismatch": int((~same).sum()),
        "mrr_recomputed": round(float(d.rr_final.mean()), 6),
        "mrr_previous": round(float(prev.rr.mean()), 6),
        "group_mismatch": int((merged.group != merged.group_prev).sum()),
    }

    # --- 1. Phân rã MRR theo lớp -------------------------------------------
    by_group = {}
    for g, sub_g in d.groupby("group"):
        lo, hi, se = _boot_ci(sub_g.rr_final.to_numpy())
        ranks = sub_g.rank_final.dropna().astype(int)
        by_group[g] = {
            "n": int(len(sub_g)),
            "mrr": round(float(sub_g.rr_final.mean()), 4),
            "mrr_ci": [round(lo, 4), round(hi, 4)],
            "top1": round(float((sub_g.rank_final == 1).mean()), 4),
            "coverage": round(float(sub_g.rank_final.notna().mean()), 4),
            "rank_hist": {int(k): int(v) for k, v in ranks.value_counts().sort_index().items()},
            "error_types": {k: int(v) for k, v in sub_g.error_type.value_counts().items()},
        }

    # --- 2. Độ phủ theo nguồn + trần oracle --------------------------------
    source_stats = {}
    for src in SOURCES:
        rr_src = d[f"rank_{src}"].apply(lambda r: 0.0 if pd.isna(r) else 1.0 / r)
        source_stats[src] = {
            "contains_truth": int(d[f"has_{src}"].sum()),
            "contains_truth_pct": _pct(d[f"has_{src}"].mean()),
            "truth_at_rank1": int((d[f"rank_{src}"] == 1).sum()),
            "mrr_if_used_alone": round(float(rr_src.mean()), 4),
            "median_n_candidates": float(d[f"n_{src}"].median()),
        }

    real_mrr = float(d.rr_final.mean())
    oracle_mrr = float(d.rr_oracle_source.mean())
    oracle_gap = {
        "mrr_final": round(real_mrr, 4),
        "mrr_oracle_best_source": round(oracle_mrr, 4),
        "headroom": round(oracle_mrr - real_mrr, 4),
        "molecules_best_source_rank1": int((d.best_source_rank == 1).sum()),
        "molecules_final_rank_gt1_but_source_rank1": int(
            ((d.rank_final.fillna(99) > 1) & (d.best_source_rank == 1)).sum()
        ),
    }

    # --- 3. Kẻ thắng đáp án -------------------------------------------------
    wrong = d[d.rank_final.fillna(99) > 1]
    near = wrong[wrong.rank_final.notna()]
    leader_stats = {
        "n_wrong": int(len(wrong)),
        "n_covered_but_rank_gt1": int(len(near)),
        "error_types": {k: int(v) for k, v in wrong.error_type.value_counts().items()},
        "tanimoto_leader_truth_median": (
            round(float(near.tanimoto_leader_truth.median()), 4)
            if near.tanimoto_leader_truth.notna().any() else None
        ),
        "tanimoto_ge_0.7": int((near.tanimoto_leader_truth >= 0.7).sum()),
        "tanimoto_lt_0.4": int((near.tanimoto_leader_truth < 0.4).sum()),
        "mass_ppm_abs_median": (
            round(float(near.mass_diff_ppm.abs().median()), 2)
            if near.mass_diff_ppm.notna().any() else None
        ),
        "mass_ppm_abs_gt_5": int((near.mass_diff_ppm.abs() > 5).sum()),
        "loss_by_group": {
            g: round(float((1.0 - sub_g.rr_final).sum()), 3)
            for g, sub_g in d.groupby("group")
        },
    }

    # Bao nhiêu phần mất nằm ở cặp hạng 1→2 so với phần đuôi
    loss_total = float((1.0 - d.rr_final).sum())
    loss_rank2 = float((d.rr_final == 0.5).sum() * 0.5)
    loss_tail = loss_total - loss_rank2 - float((d.rank_final.isna()).sum())
    loss_split = {
        "total": round(loss_total, 3),
        "rank2_flip": round(loss_rank2, 3),
        "rank3_plus": round(loss_tail, 3),
        "uncovered": int(d.rank_final.isna().sum()),
    }

    # --- 4. Rò rỉ: đáp án đã được bể tĩnh xếp hạng 1 sẵn chưa? --------------
    # ``prefusion`` và ``base_tail`` là bể ứng viên TĨNH: trên holdout chúng còn
    # chứa chính cấu trúc đánh giá, nên "đúng" ở đây có thể chỉ là ăn may. Tập
    # SẠCH = đáp án không được hai nguồn đó xếp hạng 1 — chỉ trên tập này con số
    # MRR mới nói về năng lực xếp hạng thật.
    leak = (d.rank_prefusion == 1) | (d.rank_base_tail == 1)
    clean = d[~leak]
    d["rr_prefusion"] = d.rank_prefusion.apply(
        lambda r: 0.0 if pd.isna(r) else 1.0 / r
    )
    d["delta_overlay"] = d.rr_final - d.rr_prefusion
    d.to_csv(out / "per_molecule.csv", index=False)

    leak_report = {
        "leaked_molecules": int(leak.sum()),
        "leaked_pct": _pct(leak.mean()),
        "by_group": {
            g: {
                "n": int(len(s)),
                "prefusion_truth_at_1": int((s.rank_prefusion == 1).sum()),
                "base_tail_truth_at_1": int((s.rank_base_tail == 1).sum()),
                "engine2_coverage": int(s.has_engine2.sum()),
                "pubchem_coverage": int(s.has_pubchem.sum()),
            }
            for g, s in d.groupby("group")
        },
        "clean_subset": {
            "n": int(len(clean)),
            "groups": {k: int(v) for k, v in clean.group.value_counts().items()},
            "mrr": None if not len(clean) else round(float(clean.rr_final.mean()), 4),
            "top1": None if not len(clean) else round(float((clean.rank_final == 1).mean()), 4),
            "error_types": {k: int(v) for k, v in clean.error_type.value_counts().items()},
        },
        "overlay_effect": {
            "mrr_before": round(float(d.rr_prefusion.mean()), 4),
            "mrr_after": round(float(d.rr_final.mean()), 4),
            "delta": round(float(d.delta_overlay.mean()), 4),
            "rows_better": int((d.delta_overlay > 0).sum()),
            "rows_worse": int((d.delta_overlay < 0).sum()),
            "rows_same": int((d.delta_overlay == 0).sum()),
            "by_group": {
                g: {
                    "mrr_before": round(float(s.rr_prefusion.mean()), 4),
                    "mrr_after": round(float(s.rr_final.mean()), 4),
                    "better": int((s.delta_overlay > 0).sum()),
                    "worse": int((s.delta_overlay < 0).sum()),
                }
                for g, s in d.groupby("group")
            },
        },
        "clean_subset_rows": clean[
            ["molecule_id", "group", "rank_prefusion", "rank_final", "rank_engine2", "error_type"]
        ].to_dict("records"),
    }

    report = {
        "run_dir": str(run),
        "results": args.results,
        "cross_check": check,
        "overall": {
            "n": int(len(d)),
            "mrr": round(real_mrr, 4),
            "top1": round(float((d.rank_final == 1).mean()), 4),
            "coverage": round(float(d.rank_final.notna().mean()), 4),
        },
        "by_group": by_group,
        "sources": source_stats,
        "oracle": oracle_gap,
        "leaders": leader_stats,
        "loss_split": loss_split,
        "leakage": leak_report,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # --- in báo cáo ---------------------------------------------------------
    print(f"chạy: {run}")
    print(f"kiểm chứng chéo: {check['n_merged']} phân tử, "
          f"lệch hạng = {check['rank_mismatch']}, "
          f"MRR tính lại = {check['mrr_recomputed']:.4f} (tệp cũ {check['mrr_previous']:.4f})")
    if check["rank_mismatch"] or check["group_mismatch"]:
        print("  !! chẩn đoán KHÔNG tái lập được tệp kết quả — đừng đọc các số dưới đây.")
    print(f"\ntổng: n={report['overall']['n']} MRR={report['overall']['mrr']:.4f} "
          f"top1={report['overall']['top1']:.3f} phủ={report['overall']['coverage']:.3f}")
    for g, s in by_group.items():
        hist = " ".join(f"{k}:{v}" for k, v in list(s["rank_hist"].items())[:8])
        print(f"  {g:5s} n={s['n']:3d} MRR={s['mrr']:.4f} [{s['mrr_ci'][0]:.4f},{s['mrr_ci'][1]:.4f}] "
              f"top1={s['top1']:.3f} phủ={s['coverage']:.3f}  hạng: {hist}")
        print(f"        lỗi: {s['error_types']}")
    print("\nnguồn ứng viên:")
    for src, s in source_stats.items():
        print(f"  {src:16s} có đáp án {s['contains_truth']:3d}/{s['contains_truth_pct']:5.1f}%  "
              f"hạng1 {s['truth_at_rank1']:3d}  MRR-nếu-dùng-riêng {s['mrr_if_used_alone']:.4f}")
    print(f"\noracle tốt nhất trong các nguồn: MRR {oracle_gap['mrr_oracle_best_source']:.4f} "
          f"(+{oracle_gap['headroom']:.4f} so với {oracle_gap['mrr_final']:.4f})")
    print(f"  phân tử mà nguồn nào đó xếp đáp án hạng 1 nhưng bản cuối tụt: "
          f"{oracle_gap['molecules_final_rank_gt1_but_source_rank1']}")
    print("\nkẻ thắng đáp án:")
    for k, v in leader_stats.items():
        print(f"  {k}: {v}")
    print(f"\nchia phần mất: {loss_split}")
    print("\nrò rỉ bể tĩnh:")
    for g, s_ in leak_report["by_group"].items():
        print(f"  {g:5s} đáp án@1 trong prefusion {s_['prefusion_truth_at_1']:3d}/{s_['n']}  "
              f"base_tail {s_['base_tail_truth_at_1']:3d}/{s_['n']}  "
              f"engine2 phủ {s_['engine2_coverage']:3d}  pubchem phủ {s_['pubchem_coverage']:3d}")
    cs = leak_report["clean_subset"]
    print(f"  tập SẠCH (không được bể tĩnh xếp hạng 1): n={cs['n']} {cs['groups']} "
          f"MRR={cs['mrr']} top1={cs['top1']} lỗi={cs['error_types']}")
    ov = leak_report["overlay_effect"]
    print(f"\noverlay: MRR {ov['mrr_before']:.4f} -> {ov['mrr_after']:.4f} "
          f"(delta {ov['delta']:+.4f}; tốt lên {ov['rows_better']}, xấu đi {ov['rows_worse']}, "
          f"không đổi {ov['rows_same']})")
    print(f"\n-> {out/'per_molecule.csv'}\n-> {out/'report.json'}")


if __name__ == "__main__":
    main()
