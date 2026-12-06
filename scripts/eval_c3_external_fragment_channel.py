"""Measure an external-structure candidate channel for Class 3.

The frozen Class-3 candidate list does not contain most truth identities.  A
small number are present in public structure pools, but a neutral-mass-only
audit misses structures stored as ions (for example ``[M+H]+`` or a salt).
This script measures a conservative channel:

* match a pool structure by neutral mass or precursor ion mass;
* score its fragmentation with the MetFrag-lite scorer;
* never change rank 1;
* insert at most ``k`` external candidates immediately after rank 1, and only
  when the best external score beats the best frozen-list score by a margin.

The proxy truth is used for measurement only.  No candidate or score is
trained on the proxy.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Adapted from the public MetFrag-lite scorer used by the CASMI notebooks.
from src.casmi.frag_rescore import score_molecule  # noqa: E402

RDLogger.DisableLog("rdApp.*")

POOL_SPECS = (
    (
        "coconut",
        "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet",
        "key",
        "exact_mass",
        "formula",
    ),
    (
        "pubchemlite",
        "artifacts/datasets/kaggle/pubchemlite_candidates/pubchemlite_structures.parquet",
        "key",
        "exact_mass",
        "formula",
    ),
    (
        "lotus",
        "artifacts/datasets/kaggle/lotus_candidates/candidates_lotus.parquet",
        "inchikey14",
        "monoisotopic_mass",
        "formula",
    ),
    (
        "chebi_lmsd",
        "artifacts/datasets/kaggle/chebi_lmsd/bio_structures.parquet",
        "inchikey14",
        "monoisotopic_mass",
        None,
    ),
)

MASSBANK_SPEC = (
    "massbank_structures",
    "artifacts/datasets/kaggle/massbank_harmonized/structures_casmi26.parquet",
    "key14",
    "exact_mass",
    "formula",
)


def _hill_formula(counts: Counter[str]) -> str:
    order = [element for element in ("C", "H") if counts.get(element)]
    order.extend(
        sorted(
            element
            for element, count in counts.items()
            if count and element not in {"C", "H"}
        )
    )
    return "".join(
        element + (str(counts[element]) if counts[element] != 1 else "")
        for element in order
    )


def canonical_formula(value: object) -> str:
    """Normalize either a formula string or a SMILES to a neutral formula."""
    text = str(value or "").strip()
    if not text:
        return ""
    match = re.fullmatch(r"([A-Za-z0-9]+)([+-])(\d*)", text)
    if match:
        body, sign, magnitude = match.groups()
        charge = int(magnitude or "1")
        counts: Counter[str] = Counter()
        position = 0
        for token in re.finditer(r"([A-Z][a-z]?)(\d*)", body):
            element, count_text = token.groups()
            counts[element] += int(count_text or "1")
            position = token.end()
        if position != len(body):
            return text
        if sign == "+":
            counts["H"] -= charge
        else:
            counts["H"] += charge
        if counts["H"] < 0:
            return text
        return _hill_formula(counts)
    molecule = Chem.MolFromSmiles(text)
    if molecule is not None:
        try:
            return str(CalcMolFormula(molecule))
        except Exception:
            pass
    return text


def load_external_candidates(
    root: Path,
    *,
    include_massbank: bool = False,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    specs = POOL_SPECS + ((MASSBANK_SPEC,) if include_massbank else ())
    for source, relative, key_column, mass_column, formula_column in specs:
        path = root / relative
        if not path.exists():
            continue
        columns = [key_column, mass_column, "smiles"]
        if formula_column:
            columns.append(formula_column)
        frame = pd.read_parquet(path, columns=columns).rename(
            columns={
                key_column: "candidate_key",
                mass_column: "mass",
                formula_column: "formula",
            }
        )
        frame["candidate_key"] = frame["candidate_key"].astype(str)
        frame["mass"] = pd.to_numeric(frame["mass"], errors="coerce")
        frame["smiles"] = frame["smiles"].astype(str)
        if "formula" not in frame:
            frame["formula"] = frame["smiles"].map(canonical_formula)
        else:
            frame["formula"] = frame["formula"].map(canonical_formula)
        frame["source"] = source
        frame = frame[
            frame["candidate_key"].ne("")
            & frame["smiles"].ne("")
            & frame["mass"].notna()
            & frame["mass"].gt(0)
        ]
        frames.append(
            frame[["candidate_key", "mass", "smiles", "formula", "source"]]
        )
    if not frames:
        raise FileNotFoundError("none of the external structure pools exist")
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("candidate_key", keep="first")
        .reset_index(drop=True)
    )


def load_frozen_candidates(
    evidence_path: Path,
) -> dict[str, dict]:
    frame = pd.read_parquet(evidence_path)
    output: dict[str, dict] = {}
    for molecule_id, group in frame.groupby("molecule_id", sort=False):
        ordered = group.sort_values("final_rank", kind="stable")
        candidates: list[dict] = []
        seen: set[str] = set()
        for row in ordered.itertuples(index=False):
            key = str(row.candidate_key)
            if not key or key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "candidate_key": key,
                    "smiles": str(row.smiles),
                    "formula": str(getattr(row, "formula", "") or ""),
                }
            )
        output[str(molecule_id)] = {
            "candidates": candidates,
            "library_max": float(
                pd.to_numeric(ordered["library_max"], errors="coerce").fillna(0).max()
            ),
        }
    return output


def _spectrum(row: pd.Series) -> dict:
    mz_column = "ms2_mzs" if "ms2_mzs" in row.index else "mz"
    intensity_column = "ms2_it" if "ms2_it" in row.index else "intensity"
    adduct = str(row["adduct"])
    mode = (
        int(row["ion_mode"])
        if "ion_mode" in row.index
        else -1 if adduct.rstrip().endswith("-") else 1
    )
    return {
        "mz": np.asarray(row[mz_column], dtype=float),
        "it": np.asarray(row[intensity_column], dtype=float),
        "prec": float(row["precursor_mz"]),
        "adduct": adduct,
        "mode": 1 if mode > 0 else -1,
    }


def _rank_of(keys: list[str], target: str) -> int | None:
    for index, key in enumerate(keys, start=1):
        if key == target:
            return index
    return None


def _metrics(ranks: list[int | None]) -> dict:
    covered = sum(rank is not None and rank <= 25 for rank in ranks)
    return {
        "queries": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(
            sum(rank == 1 for rank in ranks) / len(ranks)
        )
        if ranks
        else 0.0,
        "mrr@25": float(
            sum(
                1.0 / int(rank)
                for rank in ranks
                if rank is not None and rank <= 25
            )
            / len(ranks)
        )
        if ranks
        else 0.0,
    }


def _mass_match(
    candidate_mass: float,
    neutral_mass: float,
    precursor_mz: float,
    ppm: float,
) -> bool:
    for reference, value in (
        (neutral_mass, neutral_mass),
        (precursor_mz, precursor_mz),
    ):
        if not np.isfinite(reference) or reference <= 0:
            continue
        if abs(float(candidate_mass) - float(value)) / float(reference) * 1e6 <= ppm:
            return True
    return False


def _insert_after_leader(
    baseline: list[dict],
    selected: list[dict],
    limit: int = 25,
) -> list[dict]:
    if not baseline:
        return selected[:limit]
    seen = {baseline[0]["candidate_key"]}
    output = [baseline[0]]
    for candidate in selected:
        key = candidate["candidate_key"]
        if key in seen:
            continue
        seen.add(key)
        output.append(candidate)
        if len(output) >= limit:
            return output
    for candidate in baseline[1:]:
        key = candidate["candidate_key"]
        if key in seen:
            continue
        seen.add(key)
        output.append(candidate)
        if len(output) >= limit:
            break
    return output


def evaluate_policy(
    rows: list[dict],
    *,
    margin: float,
    top_k: int,
    novel_formula_only: bool,
    lib_tau: float,
) -> tuple[dict[str, list[dict]], dict]:
    output: dict[str, list[dict]] = {}
    changes = 0
    inserted = 0
    eligible_queries = 0
    for row in rows:
        baseline = row["baseline"]
        external = row["external"]
        selected: list[dict] = []
        if (
            external
            and row["library_max"] < lib_tau
            and row["top_external_score"]
            >= row["base_max_score"] + margin
        ):
            eligible_queries += 1
            ranked = sorted(
                external,
                key=lambda candidate: (
                    -float(candidate["fragment_score"]),
                    candidate["candidate_key"],
                ),
            )
            base_formulas = {
                canonical_formula(candidate.get("formula", ""))
                for candidate in baseline
            }
            for candidate in ranked:
                if novel_formula_only:
                    formula = canonical_formula(candidate.get("formula", ""))
                    if not formula or formula in base_formulas:
                        continue
                selected.append(candidate)
                if len(selected) >= top_k:
                    break
        if selected:
            output[row["molecule_id"]] = _insert_after_leader(
                baseline,
                selected,
            )
            inserted += len(selected)
            changes += int(
                [candidate["candidate_key"] for candidate in output[row["molecule_id"]]]
                != [candidate["candidate_key"] for candidate in baseline]
            )
        else:
            output[row["molecule_id"]] = baseline
    return output, {
        "margin": float(margin),
        "top_k": int(top_k),
        "novel_formula_only": bool(novel_formula_only),
        "eligible_queries": int(eligible_queries),
        "inserted_candidates": int(inserted),
        "changed_queries": int(changes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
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
        default=Path("artifacts/c3_external_fragment_channel"),
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--lib-tau", type=float, default=0.9)
    parser.add_argument(
        "--include-massbank",
        action="store_true",
        help="add the MassBank structure-only pool to the candidate channel",
    )
    parser.add_argument(
        "--margins",
        default="0.0,0.02,0.05,0.10,0.15,0.20",
    )
    parser.add_argument(
        "--top-k",
        default="1,3,5,9",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    proxy = pd.read_parquet(args.proxy).reset_index(drop=True)
    external = load_external_candidates(
        root,
        include_massbank=args.include_massbank,
    )
    frozen = load_frozen_candidates(args.evidence)
    fragment_cache: dict = {}

    rows: list[dict] = []
    for index, query in proxy.iterrows():
        molecule_id = f"c3p{index:03d}"
        payload = frozen.get(molecule_id)
        if payload is None:
            raise ValueError(f"missing frozen candidates for {molecule_id}")
        baseline = payload["candidates"]
        base_keys = {candidate["candidate_key"] for candidate in baseline}
        neutral_mass = float(query["neutral_mass"])
        precursor_mz = float(query["precursor_mz"])
        tolerance = neutral_mass * args.ppm * 1e-6
        window = external[
            external["mass"].map(
                lambda value: _mass_match(
                    float(value),
                    neutral_mass,
                    precursor_mz,
                    args.ppm,
                )
            )
        ].copy()
        window = window[~window["candidate_key"].isin(base_keys)]
        if window.empty:
            rows.append(
                {
                    "molecule_id": molecule_id,
                    "source_key": str(query["key14"]),
                    "baseline": baseline,
                    "external": [],
                    "library_max": payload["library_max"],
                    "base_max_score": 0.0,
                    "top_external_score": -1.0,
                    "base_rank": _rank_of(
                        [candidate["candidate_key"] for candidate in baseline],
                        str(query["key14"]),
                    ),
                }
            )
            continue
        spectra = [_spectrum(query)]
        baseline_scores = score_molecule(
            spectra,
            [candidate["smiles"] for candidate in baseline],
            cache=fragment_cache,
        )
        external_scores = score_molecule(
            spectra,
            window["smiles"].astype(str).tolist(),
            cache=fragment_cache,
        )
        base_max = max(
            (
                float(value)
                for value in baseline_scores
                if value is not None and np.isfinite(float(value))
            ),
            default=0.0,
        )
        external_rows = []
        for candidate, score in zip(
            window.to_dict("records"),
            external_scores,
            strict=True,
        ):
            if score is None or not np.isfinite(float(score)):
                continue
            external_rows.append(
                {
                    **candidate,
                    "fragment_score": float(score),
                }
            )
        top_external = max(
            (candidate["fragment_score"] for candidate in external_rows),
            default=-1.0,
        )
        rows.append(
            {
                "molecule_id": molecule_id,
                "source_key": str(query["key14"]),
                "baseline": baseline,
                "external": external_rows,
                "library_max": payload["library_max"],
                "base_max_score": float(base_max),
                "top_external_score": float(top_external),
                "base_rank": _rank_of(
                    [candidate["candidate_key"] for candidate in baseline],
                    str(query["key14"]),
                ),
            }
        )

    truth = {row["molecule_id"]: row["source_key"] for row in rows}
    baseline_ranks = [
        row["base_rank"] for row in rows
    ]
    report: dict = {
        "proxy": str(args.proxy),
        "evidence": str(args.evidence),
        "ppm": float(args.ppm),
        "baseline": _metrics(baseline_ranks),
        "policies": {},
        "rows": [],
    }
    margins = [float(value) for value in args.margins.split(",") if value]
    top_values = [int(value) for value in args.top_k.split(",") if value]
    for novel_formula_only in (False, True):
        for margin in margins:
            for top_k in top_values:
                policy, audit = evaluate_policy(
                    rows,
                    margin=margin,
                    top_k=top_k,
                    novel_formula_only=novel_formula_only,
                    lib_tau=args.lib_tau,
                )
                ranks = [
                    _rank_of(
                        [
                            candidate["candidate_key"]
                            for candidate in policy[molecule_id]
                        ],
                        truth[molecule_id],
                    )
                    for molecule_id in truth
                ]
                name = (
                    f"top{top_k}_m{margin:g}_"
                    f"{'novel' if novel_formula_only else 'all'}"
                )
                report["policies"][name] = {
                    **_metrics(ranks),
                    **audit,
                }
                if len(report["rows"]) < 64:
                    report["rows"].append(
                        {
                            "policy": name,
                            "baseline": baseline_ranks,
                            "variant": ranks,
                        }
                    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rows_frame = pd.DataFrame(
        [
            {
                "molecule_id": row["molecule_id"],
                "source_key": row["source_key"],
                "base_rank": row["base_rank"],
                "n_external": len(row["external"]),
                "base_max_score": row["base_max_score"],
                "top_external_score": row["top_external_score"],
                "library_max": row["library_max"],
            }
            for row in rows
        ]
    )
    rows_frame.to_csv(args.out / "per_query_inputs.csv", index=False)
    print(json.dumps(report["baseline"], indent=2))
    best = max(
        report["policies"].items(),
        key=lambda item: (
            item[1]["mrr@25"],
            item[1]["coverage"],
        ),
    )
    print(json.dumps({best[0]: best[1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
