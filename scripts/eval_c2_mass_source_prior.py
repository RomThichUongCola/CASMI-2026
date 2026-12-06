"""Evaluate the Class-2 source-supported mass prior after the tail-safe union."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c2_candidate_union import (  # noqa: E402
    bootstrap_delta,
    candidate_metadata,
    canonical_sources,
    evaluate,
    load_domain,
    load_sources,
    rank_metrics,
    _metric_input,
)


def _candidate_info(candidate_rows: Path) -> dict[str, dict[str, tuple[float, int]]]:
    frame = pd.read_parquet(candidate_rows)
    output: dict[str, dict[str, tuple[float, int]]] = {}
    for query, group in frame.groupby("query", sort=False):
        values: dict[str, tuple[float, int]] = {}
        for row in group.itertuples(index=False):
            identity = str(getattr(row, "identity", "") or "")
            if not identity:
                continue
            ppm = float(getattr(row, "mass_ppm", math.nan))
            sources = int(getattr(row, "n_sources", 0) or 0)
            previous = values.get(identity)
            if previous is None or (
                math.isfinite(ppm)
                and (
                    not math.isfinite(previous[0])
                    or abs(ppm + 1.5) < abs(previous[0] + 1.5)
                )
            ):
                values[identity] = (ppm, sources)
        output[str(query)] = values
    return output


def _apply_mass_source_prior(
    order: list[str],
    info: dict[str, tuple[float, int]],
    *,
    center_ppm: float,
    free_ppm: float,
    leader_off_ppm: float,
    search_ranks: int,
    min_sources: int,
) -> tuple[list[str], dict]:
    output = list(order)
    if len(output) < 2 or search_ranks < 2:
        return output, {"status": "short"}

    def identity(smiles: str) -> str | None:
        return candidate_metadata(smiles)[0]

    leader = identity(output[0])
    if leader is None or leader not in info:
        return output, {"status": "unknown_leader"}
    leader_ppm = info[leader][0]
    if not math.isfinite(leader_ppm) or abs(
        leader_ppm - center_ppm
    ) <= leader_off_ppm:
        return output, {"status": "leader_close"}

    choices: list[tuple[float, int, str]] = []
    for index in range(1, min(search_ranks, len(output))):
        candidate = identity(output[index])
        if candidate is None or candidate not in info:
            continue
        ppm, sources = info[candidate]
        if (
            sources < min_sources
            or not math.isfinite(ppm)
            or abs(ppm - center_ppm) > free_ppm
        ):
            continue
        choices.append((abs(ppm - center_ppm), index, candidate))
    if not choices:
        return output, {"status": "no_supported_tail_candidate"}

    _error, index, candidate = min(choices)
    output[0], output[index] = output[index], output[0]
    return output, {
        "status": "moved",
        "moved_identity": candidate,
        "swap_index": index,
        "candidate_ppm": float(info[candidate][0]),
        "source_count": int(info[candidate][1]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--candidate-rows",
        type=Path,
        default=Path("artifacts/c2_ltr_ranker/candidate_rows.parquet"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/c2_mass_source_prior"),
    )
    parser.add_argument("--center", type=float, default=-1.5)
    parser.add_argument("--free", type=float, default=3.0)
    parser.add_argument("--leader-off", type=float, default=4.0)
    parser.add_argument("--search-ranks", type=int, default=2)
    parser.add_argument("--min-sources", type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()

    frame, meta, truth = load_domain(root)
    del frame
    sources = canonical_sources(load_sources(root))
    glacier = json.loads(
        (root / "artifacts/glall_out/glall_scores.json").read_text(
            encoding="utf-8"
        )
    )
    baseline_report, ranked, _ = evaluate(sources, meta, truth, glacier)
    baseline = ranked["tail_safe_glacier_w0.5"]
    info = _candidate_info(root / args.candidate_rows)

    variant: dict[str, list[str]] = {}
    rows = []
    for query in truth:
        order, audit = _apply_mass_source_prior(
            baseline[query],
            info.get(query, {}),
            center_ppm=args.center,
            free_ppm=args.free,
            leader_off_ppm=args.leader_off,
            search_ranks=args.search_ranks,
            min_sources=args.min_sources,
        )
        variant[query] = order
        base_rank = next(
            (
                index + 1
                for index, smiles in enumerate(baseline[query])
                if candidate_metadata(smiles)[0] == truth[query]
            ),
            None,
        )
        variant_rank = next(
            (
                index + 1
                for index, smiles in enumerate(order)
                if candidate_metadata(smiles)[0] == truth[query]
            ),
            None,
        )
        rows.append(
            {
                "query": query,
                "truth": truth[query],
                "rank_before": base_rank,
                "rank_after": variant_rank,
                **audit,
            }
        )

    base_metrics = rank_metrics(_metric_input(baseline, truth), truth)
    variant_metrics = rank_metrics(_metric_input(variant, truth), truth)
    report = {
        "baseline": base_metrics,
        "variant": variant_metrics,
        "paired": bootstrap_delta(baseline, variant, truth),
        "config": {
            "center_ppm": args.center,
            "free_ppm": args.free,
            "leader_off_ppm": args.leader_off,
            "search_ranks": args.search_ranks,
            "min_sources": args.min_sources,
            "baseline_order": "tail_safe_glacier_w0.5",
        },
        "leader_moves": int(
            sum(row["status"] == "moved" for row in rows)
        ),
        "selected_candidate_rows": len(pd.read_parquet(root / args.candidate_rows)),
        "baseline_report": baseline_report,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(args.out / "per_query.csv", index=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
