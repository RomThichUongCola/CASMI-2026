"""Evaluate sodium-salt tail rescue on proxy and key-disjoint Class-3 splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.casmi.salt_injection import inject_sodium_salts  # noqa: E402
from src.casmi.tail_injection import inject_tail_candidates  # noqa: E402
from scripts.eval_c3_tail_injection import (  # noqa: E402
    _candidate_lists,
    _rrf_candidates,
)


REPORT_PAIRS = {
    "massbank_a": (
        "artifacts/massbank_class3_holdout_vocab_p16.json",
        "artifacts/massbank_class3_holdout_p16.json",
    ),
    "massbank_b": (
        "artifacts/massbank_class3_holdout2_vocab_p16.json",
        "artifacts/massbank_class3_holdout2_p16.json",
    ),
    "timstof_seed0": (
        "artifacts/timstof_fragment_editing_spectral025_pool256.json",
        "artifacts/timstof_fragment_editing_adapter_seed0.json",
    ),
    "timstof_seed1": (
        "artifacts/timstof_fragment_editing_seed1_spectral025_pool256.json",
        "artifacts/timstof_fragment_editing_adapter_seed1.json",
    ),
    "timstof_seed2": (
        "artifacts/timstof_fragment_editing_allgallery_dreams_seed2.json",
        "artifacts/timstof_fragment_editing_allgallery_adapter_seed2.json",
    ),
}


def _rank(candidates: Sequence[Mapping[str, Any]], target: str) -> int | None:
    for index, candidate in enumerate(candidates, start=1):
        if str(candidate.get("key", "")) == str(target):
            return index
    return None


def _rr(rank: int | None, cutoff: int = 25) -> float:
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def _metrics(ranks: Sequence[int | None], cutoff: int = 25) -> dict:
    covered = sum(rank is not None and rank <= cutoff for rank in ranks)
    return {
        "queries": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(sum(rank == 1 for rank in ranks) / len(ranks))
        if ranks
        else 0.0,
        "mrr": float(
            np.mean([_rr(rank, cutoff) for rank in ranks])
        )
        if ranks
        else 0.0,
    }


def _paired_bootstrap(
    before: Sequence[int | None],
    after: Sequence[int | None],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    if len(before) != len(after):
        raise ValueError("paired rank lists must have equal length")
    deltas = np.asarray(
        [_rr(right) - _rr(left) for left, right in zip(before, after)],
        dtype=np.float64,
    )
    if not len(deltas):
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.0, "queries": 0}
    rng = np.random.default_rng(seed)
    samples = deltas[
        rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    ].mean(axis=1)
    return {
        "delta": float(deltas.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
        "queries": len(deltas),
    }


def _salt_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = frame.copy()
    if "candidate_key" in records and "key" not in records:
        records["key"] = records["candidate_key"]
    return records.to_dict("records")


def _result(
    *,
    baseline_ranks: Sequence[int | None],
    treatment_ranks: Sequence[int | None],
    rows: list[dict],
    audit: Mapping[str, int],
    n_boot: int,
    seed: int,
) -> dict:
    baseline_hits = {
        index
        for index, rank in enumerate(baseline_ranks)
        if rank is not None and rank <= 25
    }
    treatment_hits = {
        index
        for index, rank in enumerate(treatment_ranks)
        if rank is not None and rank <= 25
    }
    return {
        "baseline": _metrics(baseline_ranks),
        "treatment": _metrics(treatment_ranks),
        "paired": _paired_bootstrap(
            baseline_ranks,
            treatment_ranks,
            n_boot=n_boot,
            seed=seed,
        ),
        "new_hits": len(treatment_hits - baseline_hits),
        "lost_hits": len(baseline_hits - treatment_hits),
        "salt_queries": int(audit["salt_queries"]),
        "salt_candidates": int(audit["selected"]),
        "prefix_changed": int(audit["prefix_changed"]),
        "rows": rows,
    }


def evaluate_report_pair(
    base: dict,
    expanded: dict,
    salt_pool: pd.DataFrame,
    *,
    preserve_top: int = 19,
    max_candidates: int = 2,
    ppm: float = 2.0,
    n_boot: int = 50_000,
    seed: int = 2026,
) -> dict:
    """Evaluate on a pair whose merged RRF list is the deployable baseline."""
    base_rows = {str(row["key"]): row for row in base.get("rows", [])}
    expanded_rows = {str(row["key"]): row for row in expanded.get("rows", [])}
    salts = _salt_records(salt_pool)
    baseline_ranks: list[int | None] = []
    treatment_ranks: list[int | None] = []
    rows: list[dict] = []
    audit = defaultdict(int)

    for query_key in sorted(set(base_rows) | set(expanded_rows)):
        base_row = base_rows.get(query_key, {})
        expanded_row = expanded_rows.get(query_key, {})
        reference = expanded_row or base_row
        if not reference:
            continue
        target = str(reference.get("metric_key", query_key))
        try:
            target_mass = float(reference.get("neutral_mass"))
        except (TypeError, ValueError):
            target_mass = float("nan")
        merged = _rrf_candidates(
            _candidate_lists(base_row),
            _candidate_lists(expanded_row),
            base_weight=0.5,
            rank_constant=2.0,
        )
        baseline, _ = inject_tail_candidates(
            merged,
            [],
            None,
            preserve_top=0,
            tail_size=25,
            ppm=0.0,
        )
        if np.isfinite(target_mass) and target_mass > 0:
            treatment, injection_audit = inject_sodium_salts(
                baseline,
                salts,
                target_mass,
                preserve_top=preserve_top,
                max_candidates=max_candidates,
                ppm=ppm,
                limit=25,
            )
        else:
            treatment = baseline
            injection_audit = {
                "selected": 0,
                "injected": 0,
                "prefix_changed": 0,
            }
        baseline_rank = _rank(baseline, target)
        treatment_rank = _rank(treatment, target)
        baseline_ranks.append(baseline_rank)
        treatment_ranks.append(treatment_rank)
        if injection_audit.get("selected", 0):
            audit["salt_queries"] += 1
        audit["selected"] += int(injection_audit.get("selected", 0))
        audit["injected"] += int(injection_audit.get("injected", 0))
        audit["prefix_changed"] += int(
            injection_audit.get("prefix_changed", 0)
        )
        rows.append(
            {
                "key": query_key,
                "target": target,
                "rank_baseline": baseline_rank,
                "rank_treatment": treatment_rank,
                "salt_selected": int(injection_audit.get("selected", 0)),
            }
        )

    return _result(
        baseline_ranks=baseline_ranks,
        treatment_ranks=treatment_ranks,
        rows=rows,
        audit=audit,
        n_boot=n_boot,
        seed=seed,
    )


def evaluate_frozen_proxy(
    evidence: pd.DataFrame,
    proxy: pd.DataFrame,
    salt_pool: pd.DataFrame,
    *,
    preserve_top: int = 19,
    max_candidates: int = 2,
    ppm: float = 2.0,
    n_boot: int = 50_000,
    seed: int = 2026,
) -> dict:
    """Evaluate on the exported 31-molecule end-to-end candidate lists."""
    evidence = evidence.copy()
    evidence["molecule_id"] = evidence["molecule_id"].astype(str)
    salts = _salt_records(salt_pool)
    baseline_ranks: list[int | None] = []
    treatment_ranks: list[int | None] = []
    rows: list[dict] = []
    audit = defaultdict(int)

    for index, query in enumerate(proxy.itertuples(index=False)):
        molecule_id = f"c3p{index:03d}"
        target = str(query.key14)
        group = evidence[evidence["molecule_id"] == molecule_id].sort_values(
            ["baseline_rank", "candidate_key"],
            kind="stable",
        )
        baseline = [
            {
                "key": str(row.candidate_key),
                "smiles": str(row.smiles),
                "score": float(getattr(row, "rrf_score", 0.0)),
            }
            for row in group.itertuples(index=False)
        ]
        treatment, injection_audit = inject_sodium_salts(
            baseline,
            salts,
            float(query.neutral_mass),
            preserve_top=preserve_top,
            max_candidates=max_candidates,
            ppm=ppm,
            limit=25,
        )
        baseline_rank = _rank(baseline, target)
        treatment_rank = _rank(treatment, target)
        baseline_ranks.append(baseline_rank)
        treatment_ranks.append(treatment_rank)
        if injection_audit["selected"]:
            audit["salt_queries"] += 1
        audit["selected"] += int(injection_audit["selected"])
        audit["injected"] += int(injection_audit["injected"])
        audit["prefix_changed"] += int(injection_audit["prefix_changed"])
        rows.append(
            {
                "molecule_id": molecule_id,
                "target": target,
                "rank_baseline": baseline_rank,
                "rank_treatment": treatment_rank,
                "salt_selected": int(injection_audit["selected"]),
            }
        )

    return _result(
        baseline_ranks=baseline_ranks,
        treatment_ranks=treatment_ranks,
        rows=rows,
        audit=audit,
        n_boot=n_boot,
        seed=seed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salt-pool",
        type=Path,
        default=Path(
            "artifacts/datasets/kaggle/c3_salt_candidates/"
            "salt_candidates.parquet"
        ),
    )
    parser.add_argument(
        "--proxy",
        type=Path,
        default=Path("artifacts/class3_proxy.parquet"),
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path("artifacts/c3export_out/frozen_candidate_evidence.parquet"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/c3_salt_injection_report.json"),
    )
    parser.add_argument("--preserve-top", type=int, default=19)
    parser.add_argument("--max-candidates", type=int, default=2)
    parser.add_argument("--ppm", type=float, default=2.0)
    parser.add_argument("--n-boot", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    salt_pool = pd.read_parquet(args.salt_pool)
    proxy = pd.read_parquet(args.proxy).reset_index(drop=True)
    evidence = pd.read_parquet(args.evidence)
    report: dict[str, Any] = {
        "config": {
            "salt_pool": str(args.salt_pool),
            "preserve_top": args.preserve_top,
            "max_candidates": args.max_candidates,
            "ppm": args.ppm,
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        "salt_pool_rows": int(len(salt_pool)),
        "datasets": {},
    }
    report["datasets"]["class3_proxy"] = evaluate_frozen_proxy(
        evidence,
        proxy,
        salt_pool,
        preserve_top=args.preserve_top,
        max_candidates=args.max_candidates,
        ppm=args.ppm,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    for name, (base_path, expanded_path) in REPORT_PAIRS.items():
        report["datasets"][name] = evaluate_report_pair(
            json.loads(Path(base_path).read_text(encoding="utf-8")),
            json.loads(Path(expanded_path).read_text(encoding="utf-8")),
            salt_pool,
            preserve_top=args.preserve_top,
            max_candidates=args.max_candidates,
            ppm=args.ppm,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    report["decision"] = (
        "Candidate-coverage signal only. Require an end-to-end notebook smoke "
        "and a scored submission before claiming a leaderboard gain."
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                name: {
                    key: value
                    for key, value in result.items()
                    if key != "rows"
                }
                for name, result in report["datasets"].items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
