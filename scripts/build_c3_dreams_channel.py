"""Build a deployable Class-3 candidate channel from base and adapted DreaMS reports."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping

import pandas as pd

try:
    from .merge_c3_gallery_channels import _rrf_candidates
except ImportError:
    from merge_c3_gallery_channels import _rrf_candidates


CHANNEL_SOURCE = "dreams_base_adapter_rrf"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _query_id(row: Mapping[str, Any]) -> str:
    value = row.get("molecule_id", row.get("key"))
    if value is None or not str(value):
        raise ValueError("every report row needs molecule_id or key")
    return str(value)


def _ranked_keys(candidates: list[dict]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for rank, candidate in enumerate(candidates, start=1):
        key = str(candidate.get("key", ""))
        if key and key not in ranks:
            ranks[key] = rank
    return ranks


@lru_cache(maxsize=200_000)
def _exact_mass(smiles: str) -> float | None:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        mass = float(rdMolDescriptors.CalcExactMolWt(molecule))
    except Exception:
        return None
    return mass if math.isfinite(mass) and mass > 0 else None


def verify_mass_window(
    frame: pd.DataFrame,
    base: Mapping[str, Any],
    adapted: Mapping[str, Any],
    *,
    ppm: float,
) -> dict[str, Any]:
    """Verify every channel candidate against the query-derived neutral mass."""
    if not math.isfinite(float(ppm)) or ppm < 0:
        raise ValueError("mass ppm must be finite and non-negative")
    rows = {
        _query_id(row): row
        for payload in (base, adapted)
        for row in payload.get("rows", [])
    }
    errors = []
    missing_mass = []
    invalid_candidate = []
    for row in frame.itertuples(index=False):
        query = rows.get(str(row.molecule_id))
        if query is None:
            raise ValueError(f"missing report row for {row.molecule_id}")
        try:
            target = float(query["neutral_mass"])
        except (KeyError, TypeError, ValueError):
            target = float("nan")
        if not math.isfinite(target) or target <= 0:
            missing_mass.append(str(row.molecule_id))
            continue
        candidate_mass = _exact_mass(str(row.smiles))
        if candidate_mass is None:
            invalid_candidate.append(str(row.candidate_key))
            continue
        error = abs(candidate_mass - target) / target * 1e6
        if error > ppm + 1e-9:
            errors.append(
                {
                    "molecule_id": str(row.molecule_id),
                    "candidate_key": str(row.candidate_key),
                    "ppm": float(error),
                }
            )
    return {
        "ppm": float(ppm),
        "candidates": int(len(frame)),
        "missing_query_mass": len(missing_mass),
        "invalid_candidates": len(invalid_candidate),
        "mass_violations": len(errors),
        "max_candidate_ppm": max(
            (item["ppm"] for item in errors),
            default=0.0,
        ),
        "violation_examples": errors[:10],
    }


def build_channel(
    base: Mapping[str, Any],
    adapted: Mapping[str, Any],
    *,
    base_weight: float = 0.5,
    rank_constant: float = 2.0,
    max_candidates: int = 25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a long-form channel table and a compact audit manifest."""
    if max_candidates < 1 or max_candidates > 25:
        raise ValueError("max_candidates must be between 1 and 25")
    base_rows = {_query_id(row): row for row in base.get("rows", [])}
    adapted_rows = {
        _query_id(row): row for row in adapted.get("rows", [])
    }
    if not base_rows or not adapted_rows:
        raise ValueError("both reports need at least one row")
    if set(base_rows) != set(adapted_rows):
        missing_base = sorted(set(adapted_rows) - set(base_rows))[:5]
        missing_adapted = sorted(set(base_rows) - set(adapted_rows))[:5]
        raise ValueError(
            "base/adapted query sets differ "
            f"(missing_base={missing_base}, missing_adapted={missing_adapted})"
        )

    records: list[dict[str, Any]] = []
    candidate_counts: Counter[str] = Counter()
    for query_id in sorted(base_rows):
        base_candidates = list(
            base_rows[query_id].get("generated_top25") or []
        )
        adapted_candidates = list(
            adapted_rows[query_id].get("generated_top25") or []
        )
        merged = _rrf_candidates(
            base_candidates,
            adapted_candidates,
            base_weight=base_weight,
            rank_constant=rank_constant,
        )[:max_candidates]
        base_ranks = _ranked_keys(base_candidates)
        adapted_ranks = _ranked_keys(adapted_candidates)
        seen: set[str] = set()
        for rank, candidate in enumerate(merged, start=1):
            key = str(candidate.get("key", ""))
            smiles = str(candidate.get("smiles", ""))
            if not key or not smiles:
                raise ValueError(f"{query_id} has a candidate without key/smiles")
            if key in seen:
                raise AssertionError(f"{query_id} has duplicate candidate {key}")
            seen.add(key)
            records.append(
                {
                    "molecule_id": query_id,
                    "rank": rank,
                    "candidate_key": key,
                    "smiles": smiles,
                    "source": CHANNEL_SOURCE,
                    "rrf_score": float(
                        base_weight / (rank_constant + base_ranks[key])
                        + (1.0 - base_weight)
                        / (rank_constant + adapted_ranks[key])
                        if key in base_ranks and key in adapted_ranks
                        else candidate.get("rrf_score", 0.0)
                    ),
                    "base_rank": base_ranks.get(key),
                    "adapted_rank": adapted_ranks.get(key),
                }
            )
        candidate_counts[query_id] = len(merged)

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise ValueError("the merged channel is empty")
    if frame.duplicated(["molecule_id", "candidate_key"]).any():
        raise AssertionError("channel contains duplicate candidates")
    if not (frame["rank"] >= 1).all() or not (
        frame["rank"] <= max_candidates
    ).all():
        raise AssertionError("channel ranks exceed the contract")
    if frame.groupby("molecule_id").size().max() > 25:
        raise AssertionError("a molecule exceeds 25 candidates")

    counts = list(candidate_counts.values())
    manifest = {
        "source": CHANNEL_SOURCE,
        "fusion": {
            "kind": "rrf",
            "base_weight": float(base_weight),
            "rank_constant": float(rank_constant),
        },
        "max_candidates": int(max_candidates),
        "molecules": int(len(candidate_counts)),
        "rows": int(len(frame)),
        "candidate_count": {
            "min": int(min(counts)),
            "median": float(statistics.median(counts)),
            "max": int(max(counts)),
            "empty": int(sum(count == 0 for count in counts)),
        },
        "checks": {
            "unique_molecule_candidate": True,
            "ranks_within_contract": True,
            "same_query_keys": True,
            "mixed_union_absent": True,
        },
    }
    return frame, manifest


def merge_channel_candidates(
    base_candidates: list[dict],
    channel_candidates: list[dict],
    *,
    base_weight: float = 0.5,
    rank_constant: float = 2.0,
    preserve_top: int = 1,
    max_candidates: int = 25,
) -> list[dict]:
    """Fuse the deployed base list with the DreaMS channel, protecting a prefix."""
    if preserve_top < 0 or preserve_top > max_candidates:
        raise ValueError("preserve_top must be within the candidate limit")
    merged = _rrf_candidates(
        list(base_candidates),
        list(channel_candidates),
        base_weight=base_weight,
        rank_constant=rank_constant,
    )
    prefix = list(base_candidates[:preserve_top])
    used = {
        str(candidate.get("key", ""))
        for candidate in prefix
        if str(candidate.get("key", ""))
    }
    output = list(prefix)
    for candidate in merged:
        key = str(candidate.get("key", ""))
        if not key or key in used:
            continue
        used.add(key)
        output.append(candidate)
        if len(output) >= max_candidates:
            break
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-weight", type=float, default=0.5)
    parser.add_argument("--rank-constant", type=float, default=2.0)
    parser.add_argument("--max-candidates", type=int, default=25)
    parser.add_argument("--mass-ppm", type=float, default=10.0)
    parser.add_argument("--adapter-checkpoint", type=Path)
    parser.add_argument("--dreaMS-encoder", type=Path, dest="dreams_encoder")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_payload = json.loads(args.base.read_text(encoding="utf-8"))
    adapted_payload = json.loads(args.adapted.read_text(encoding="utf-8"))
    frame, manifest = build_channel(
        base_payload,
        adapted_payload,
        base_weight=args.base_weight,
        rank_constant=args.rank_constant,
        max_candidates=args.max_candidates,
    )
    mass_audit = verify_mass_window(
        frame,
        base_payload,
        adapted_payload,
        ppm=args.mass_ppm,
    )
    manifest["mass_audit"] = mass_audit
    if (
        mass_audit["missing_query_mass"]
        or mass_audit["invalid_candidates"]
        or mass_audit["mass_violations"]
    ):
        raise ValueError(f"channel failed mass contract: {mass_audit}")
    args.out.mkdir(parents=True, exist_ok=True)
    channel_path = args.out / "channel.parquet"
    frame.to_parquet(channel_path, index=False)
    manifest["files"] = {
        "base_report": {
            "path": str(args.base),
            "sha256": _sha256(args.base),
        },
        "adapted_report": {
            "path": str(args.adapted),
            "sha256": _sha256(args.adapted),
        },
        "channel": {
            "path": str(channel_path),
            "sha256": _sha256(channel_path),
        },
    }
    if args.adapter_checkpoint is not None:
        manifest["files"]["adapter_checkpoint"] = {
            "path": str(args.adapter_checkpoint),
            "sha256": _sha256(args.adapter_checkpoint),
        }
    if args.dreams_encoder is not None:
        manifest["files"]["dreams_encoder"] = {
            "path": str(args.dreams_encoder),
            "sha256": _sha256(args.dreams_encoder),
        }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
