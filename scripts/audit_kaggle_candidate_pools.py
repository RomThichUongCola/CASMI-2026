"""Audit Kaggle structure pools against the evaluation-only Class-3 proxy.

This script never trains a model. It measures whether a public candidate pool
adds exact structures in the proxy's neutral-mass window and how much it
dilutes the candidate list. The proxy keys are used only for audit metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_formula_library_coverage import canonical_formula


POOL_SPECS = {
    "current_pool": {
        "path": "artifacts/poolprobe/pool_meta.parquet",
        "key": "key",
        "mass": "mass",
        "formula": "formula",
        "role": "baseline",
    },
    "coconut": {
        "path": "artifacts/datasets/kaggle/coconut_candidates/coconut_structures.parquet",
        "key": "key",
        "mass": "exact_mass",
        "formula": "formula",
        "role": "external",
    },
    "pubchemlite": {
        "path": "artifacts/datasets/kaggle/pubchemlite_candidates/pubchemlite_structures.parquet",
        "key": "key",
        "mass": "exact_mass",
        "formula": "formula",
        "role": "external",
    },
    "lotus": {
        "path": "artifacts/datasets/kaggle/lotus_candidates/candidates_lotus.parquet",
        "key": "inchikey14",
        "mass": "monoisotopic_mass",
        "formula": "formula",
        "role": "external",
    },
    "chebi_lmsd": {
        "path": "artifacts/datasets/kaggle/chebi_lmsd/bio_structures.parquet",
        "key": "inchikey14",
        "mass": "monoisotopic_mass",
        "formula": None,
        "role": "external",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_pool(spec: dict) -> pd.DataFrame:
    columns = [spec["key"], spec["mass"]]
    if spec["formula"]:
        columns.append(spec["formula"])
    frame = pd.read_parquet(spec["path"], columns=columns)
    rename = {spec["key"]: "key", spec["mass"]: "mass"}
    if spec["formula"]:
        rename[spec["formula"]] = "formula"
    frame = frame.rename(columns=rename)
    frame["key"] = frame["key"].astype(str)
    frame["mass"] = pd.to_numeric(frame["mass"], errors="coerce")
    if "formula" not in frame:
        frame["formula"] = ""
    frame["formula"] = frame["formula"].fillna("").astype(str)
    frame = frame[
        frame["mass"].notna()
        & (frame["mass"] > 0)
        & frame["key"].notna()
        & (frame["key"] != "")
    ]
    return frame.drop_duplicates("key", keep="first").reset_index(drop=True)


def _window_rows(
    frame: pd.DataFrame,
    masses: np.ndarray,
    neutral_mass: float,
    ppm: float,
) -> pd.DataFrame:
    tolerance = float(neutral_mass) * float(ppm) * 1e-6
    low, high = np.searchsorted(
        masses,
        [float(neutral_mass) - tolerance, float(neutral_mass) + tolerance],
    )
    return frame.iloc[int(low) : int(high)]


def audit_pool(
    frame: pd.DataFrame,
    proxy: pd.DataFrame,
    *,
    ppm: float,
) -> dict:
    frame = frame.copy()
    frame["_mass"] = pd.to_numeric(frame["mass"], errors="coerce")
    frame = (
        frame[frame["_mass"].notna()]
        .sort_values("_mass", kind="stable")
        .reset_index(drop=True)
    )
    masses = frame["_mass"].to_numpy(dtype=float)
    keys = frame["key"].astype(str).to_numpy()
    formulas = frame["formula"].map(canonical_formula).to_numpy()

    counts: list[int] = []
    identity_hits = 0
    candidate_hits = 0
    formula_hits = 0
    identity_formula_hits = 0
    for row in proxy.itertuples(index=False):
        window = _window_rows(frame, masses, row.neutral_mass, ppm)
        counts.append(len(window))
        if not len(window):
            continue
        candidate_hits += 1
        positions = window.index.to_numpy(dtype=int)
        local_keys = keys[positions]
        local_formulas = formulas[positions]
        target = str(row.key14)
        truth_formula = canonical_formula(row.formula)
        local_identity = target in set(local_keys)
        identity_hits += int(local_identity)
        formula_hits += int(truth_formula in set(local_formulas))
        identity_formula_hits += int(
            local_identity and truth_formula in set(local_formulas)
        )

    return {
        "rows": int(len(frame)),
        "unique_keys": int(frame["key"].nunique()),
        "proxy_candidate_hits": int(candidate_hits),
        "proxy_formula_hits": int(formula_hits),
        "proxy_identity_hits": int(identity_hits),
        "proxy_identity_formula_hits": int(identity_formula_hits),
        "median_candidates": float(np.median(counts)),
        "p90_candidates": float(np.quantile(counts, 0.9)),
        "max_candidates": int(max(counts)),
    }


def build_union(pools: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for name, frame in pools.items():
        if name == "current_pool":
            continue
        item = frame[["key", "mass", "formula"]].copy()
        item["source"] = name
        frames.append(item)
    if not frames:
        return pd.DataFrame(columns=["key", "mass", "formula"])
    union = pd.concat(frames, ignore_index=True)
    return union.drop_duplicates("key", keep="first").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proxy",
        type=Path,
        default=Path("artifacts/class3_proxy.parquet"),
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/raw/train.parquet"),
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        default=Path("artifacts/external_training_exclude_keys.parquet"),
    )
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/kaggle_research/kaggle_candidate_pool_audit.json"),
    )
    args = parser.parse_args()

    proxy = pd.read_parquet(
        args.proxy,
        columns=["key14", "formula", "neutral_mass"],
    ).reset_index(drop=True)
    proxy = proxy[
        proxy["neutral_mass"].notna()
        & (proxy["neutral_mass"] > 0)
    ].copy()

    train_keys = {
        str(value)[:14]
        for value in pd.read_parquet(
            args.train,
            columns=["inchikey14"],
        )["inchikey14"].tolist()
        if value is not None and str(value).strip().lower() not in {"", "nan", "none"}
    }
    exclude_keys = set(
        pd.read_parquet(args.exclude, columns=["key14"])["key14"].astype(str)
    )

    pools: dict[str, pd.DataFrame] = {}
    report = {
        "ppm": float(args.ppm),
        "proxy_rows": int(len(proxy)),
        "train_keys": int(len(train_keys)),
        "exclude_keys": int(len(exclude_keys)),
        "pools": {},
        "external_union": None,
        "current_plus_external": None,
    }
    for name, spec in POOL_SPECS.items():
        path = Path(spec["path"])
        if not path.exists():
            report["pools"][name] = {
                "status": "missing",
                "path": str(path),
            }
            continue
        frame = _read_pool({**spec, "path": path})
        pools[name] = frame
        pool_report = audit_pool(frame, proxy, ppm=args.ppm)
        pool_report.update(
            {
                "status": "ok",
                "path": str(path),
                "role": spec["role"],
                "sha256": sha256(path),
                "train_overlap": int(len(set(frame["key"].astype(str)) & train_keys)),
                "exclude_overlap": int(len(set(frame["key"].astype(str)) & exclude_keys)),
            }
        )
        report["pools"][name] = pool_report

    if pools:
        union = build_union(pools)
        if len(union):
            report["external_union"] = {
                **audit_pool(union, proxy, ppm=args.ppm),
                "status": "ok",
                "unique_keys": int(union["key"].nunique()),
            }
        else:
            report["external_union"] = {"status": "empty"}
        if "current_pool" in pools and len(union):
            merged = pd.concat(
                [
                    pools["current_pool"][["key", "mass", "formula"]],
                    union[["key", "mass", "formula"]],
                ],
                ignore_index=True,
            ).drop_duplicates("key", keep="first")
            report["current_plus_external"] = {
                **audit_pool(merged, proxy, ppm=args.ppm),
                "status": "ok",
                "unique_keys": int(merged["key"].nunique()),
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
