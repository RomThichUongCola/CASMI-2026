"""Evaluate the clean b160w + b80s Class-2 tail reranker.

The scorer bundle is the public ``harshitkmr/casmi-ours-scorers-b`` asset. It
was trained from the competition train table only. This evaluator keeps the
base rank 1 and the candidate set fixed, scores only ranks 2-25, and averages
the two per-query z-normalized model scores.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c2_candidate_union import load_domain  # noqa: E402


IDENTIFIER_COLUMNS = {"query", "identity", "smiles", "label"}
EXPECTED_CHECKPOINT_SHA256 = {
    "b160w": "724ef22c0844d48d035c71642f1b34a19a4f242f6c4f6d42cd064019f54c3c45",
    "b80s": "9a38c95ae15951a24fdb39dae013e9a3f0bb1f58e5a24f1a75c1e3a8817fad87",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spectrum_record(
    row: Any,
    *,
    mz_column: str = "ms2_mzs",
    intensity_column: str = "ms2_it",
    precursor_column: str = "precursor_mz",
    adduct_column: str = "adduct",
    mode_column: str = "ion_mode",
    energy_column: str | None = None,
) -> dict[str, Any]:
    energy = getattr(row, energy_column, 30.0) if energy_column else 30.0
    return {
        "mzs": getattr(row, mz_column),
        "intensities": getattr(row, intensity_column),
        "precursor_mz": float(getattr(row, precursor_column)),
        "adduct": str(getattr(row, adduct_column)),
        "ionization_mode": getattr(row, mode_column, ""),
        "collision_energy": energy,
    }


class BundleScorer:
    """Score supplied candidates with one unchanged scorer bundle."""

    def __init__(
        self,
        bundle: Path,
        checkpoint: Path,
        *,
        config_path: Path | None = None,
        device: str = "cpu",
        fingerprint_cache: dict[str, np.ndarray | None] | None = None,
    ) -> None:
        self.bundle = Path(bundle)
        self.checkpoint = Path(checkpoint)
        self.config_path = Path(config_path or self.bundle / "config_used.json")
        self.fingerprints = _load_module(
            f"_c2_features_{id(self)}",
            self.bundle / "features.py",
        )
        self.model_module = _load_module(
            f"_c2_model_{id(self)}",
            self.bundle / "model.py",
        )
        self.cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)
        self.model = self.model_module.SpectrumCandidateModel(self.cfg).to(
            self.device
        )
        state = torch.load(
            self.checkpoint,
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(state["state_dict"])
        self.model.eval()
        self.cache = (
            fingerprint_cache if fingerprint_cache is not None else {}
        )

    @torch.inference_mode()
    def score_candidates(
        self,
        spectra: list[dict[str, Any]],
        candidates: list[str],
    ) -> np.ndarray:
        if not spectra:
            raise ValueError("at least one spectrum is required")
        records = []
        for spectrum in spectra:
            peaks, length = self.fingerprints.peaks(
                spectrum["mzs"],
                spectrum["intensities"],
                spectrum["precursor_mz"],
                self.cfg["max_peaks"],
            )
            metadata, adduct = self.fingerprints.metadata(
                spectrum["precursor_mz"],
                spectrum.get("adduct", ""),
                spectrum.get("ionization_mode", ""),
                spectrum.get("collision_energy"),
            )
            records.append((peaks, length, metadata, adduct))
        spectra_z = []
        spectra_p = []
        for start in range(0, len(records), 64):
            batch = records[start : start + 64]
            tensors = [
                torch.as_tensor(
                    np.asarray([record[index] for record in batch]),
                    device=self.device,
                )
                for index in range(4)
            ]
            z, p = self.model.encode_spectra(
                tensors[0].float(),
                tensors[1].long(),
                tensors[2].float(),
                tensors[3].long(),
            )
            spectra_z.append(z)
            spectra_p.append(p)
        z = torch.cat(spectra_z).mean(0)
        p = torch.cat(spectra_p).mean(0)

        output = np.full(len(candidates), -np.inf, dtype=np.float32)
        for start in range(0, len(candidates), 512):
            valid = []
            values = []
            for index, smiles in enumerate(candidates[start : start + 512], start):
                if smiles not in self.cache:
                    try:
                        self.cache[smiles] = self.fingerprints.structure(
                            smiles,
                            self.cfg["fp_bits"],
                        )[-1]
                    except (ValueError, RuntimeError):
                        self.cache[smiles] = None
                fingerprint = self.cache[smiles]
                if fingerprint is not None:
                    valid.append(index)
                    values.append(fingerprint)
            if not valid:
                continue
            fp = torch.as_tensor(
                np.asarray(values),
                device=self.device,
                dtype=torch.float32,
            )
            score = (
                self.model.encode_molecules(fp) @ z
            ) / self.cfg["temperature"] + self.cfg["fp_score_weight"] * (
                fp @ p
            ) / self.cfg["fp_bits"]
            output[valid] = score.cpu().numpy()
        return output


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(len(values), dtype=np.float64)
    center = float(values[finite].mean())
    scale = float(values[finite].std())
    if not math.isfinite(scale) or scale < 1e-8:
        output = np.zeros(len(values), dtype=np.float64)
    else:
        output = (values - center) / scale
    output[~finite] = -8.0
    return output


def _base_order(group: pd.DataFrame) -> list[str]:
    usable = group.copy()
    usable["_rank"] = pd.to_numeric(usable["rank_base"], errors="coerce")
    usable = usable[
        usable["_rank"].notna() & usable["_rank"].gt(0)
    ].sort_values(["_rank", "identity"], kind="stable")
    output: list[str] = []
    seen: set[str] = set()
    for identity in usable["identity"].astype(str):
        if identity and identity not in seen:
            seen.add(identity)
            output.append(identity)
    return output[:25]


def _smiles_by_identity(group: pd.DataFrame) -> dict[str, str]:
    output: dict[str, str] = {}
    for row in group.itertuples(index=False):
        identity = str(row.identity)
        smiles = str(row.smiles)
        if identity and smiles:
            output.setdefault(identity, smiles)
    return output


def _tail_order(
    base: list[str],
    scores: dict[str, float],
) -> list[str]:
    if not base:
        return []
    tail = [
        identity
        for _rank, identity in sorted(
            enumerate(base[1:], start=2),
            key=lambda item: (
                -float(scores.get(item[1], -np.inf)),
                item[0],
            ),
        )
    ]
    return [base[0], *tail]


def _metrics(
    order: dict[str, list[str]],
    truth: dict[str, str],
) -> dict[str, Any]:
    ranks: list[int | None] = []
    for query, target in truth.items():
        rank = None
        seen: set[str] = set()
        for identity in order.get(query, []):
            if identity in seen:
                continue
            seen.add(identity)
            if identity == target:
                rank = len(seen)
                break
        ranks.append(rank)
    covered = sum(rank is not None and rank <= 25 for rank in ranks)
    return {
        "queries": len(ranks),
        "covered": int(covered),
        "coverage": float(covered / len(ranks)) if ranks else 0.0,
        "top1": float(sum(rank == 1 for rank in ranks) / len(ranks))
        if ranks
        else 0.0,
        "mrr": float(
            sum(
                1.0 / rank
                for rank in ranks
                if rank is not None and rank <= 25
            )
            / len(ranks)
        )
        if ranks
        else 0.0,
    }


def _bootstrap(
    before: dict[str, list[str]],
    after: dict[str, list[str]],
    truth: dict[str, str],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    def reciprocal_rank(order: dict[str, list[str]], query: str) -> float:
        target = truth[query]
        for rank, identity in enumerate(order.get(query, []), start=1):
            if identity == target:
                return 1.0 / rank if rank <= 25 else 0.0
        return 0.0

    values = np.asarray(
        [
            reciprocal_rank(after, query) - reciprocal_rank(before, query)
            for query in truth
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    samples = values[
        rng.integers(0, len(values), size=(n_boot, len(values)))
    ].mean(axis=1)
    return {
        "delta": float(values.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "p_better": float((samples > 0).mean()),
        "queries": len(values),
    }


def _load_validation_spectra(
    queries_path: Path,
    candidate_rows: pd.DataFrame,
    *,
    root: Path,
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]]]:
    frame, _meta, truth = load_domain(root)
    spectra = {}
    for query, row in zip(truth, frame.itertuples(index=False), strict=True):
        spectra[query] = [
            _spectrum_record(
                row,
                intensity_column="ms2_it",
                energy_column=None,
            )
        ]
    active = set(candidate_rows["query"].astype(str))
    truth = {query: target for query, target in truth.items() if query in active}
    spectra = {query: spectra[query] for query in truth}
    return truth, spectra


def _load_holdout_spectra(
    query_keys_path: Path,
    truth_path: Path,
    train_path: Path,
) -> tuple[dict[str, str], dict[str, list[dict[str, Any]]]]:
    query_keys = pd.read_csv(query_keys_path, dtype=str)
    full = query_keys[query_keys["group"] == "FULL"].copy()
    truth_frame = pd.read_csv(truth_path, dtype=str)
    truth = {
        str(row.molecule_id): str(row.inchikey14)
        for row in truth_frame.itertuples(index=False)
        if str(row.group) == "FULL"
    }
    keys = set(full["key"].astype(str))
    query_by_key = {
        str(row.key): str(row.molecule_id)
        for row in full.itertuples(index=False)
    }
    inchikeys = {key.split("|", 1)[0] for key in keys}

    import pyarrow.dataset as ds

    columns = [
        "inchikey14",
        "precursor_mz",
        "adduct",
        "base_peak_intensity",
        "num_peaks",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "ionization_mode",
        "instrument_type",
        "collision_energy_ev",
    ]
    scanner = ds.dataset(train_path, format="parquet").scanner(
        columns=columns,
        filter=ds.field("inchikey14").isin(list(inchikeys)),
        batch_size=256,
    )
    spectra: dict[str, list[dict[str, Any]]] = {}
    for batch in scanner.to_batches():
        values = batch.to_pydict()
        for index in range(batch.num_rows):
            key = (
                f"{values['inchikey14'][index]}|"
                f"{values['precursor_mz'][index]!r}|"
                f"{values['adduct'][index]}|"
                f"{values['base_peak_intensity'][index]!r}|"
                f"{int(values['num_peaks'][index])}"
            )
            query = query_by_key.get(key)
            if query is None:
                continue
            spectra.setdefault(query, []).append(
                {
                    "mzs": values["ms2_mzs"][index].to_pylist()
                    if hasattr(values["ms2_mzs"][index], "to_pylist")
                    else values["ms2_mzs"][index],
                    "intensities": values["ms2_normalized_intensities"][
                        index
                    ].to_pylist()
                    if hasattr(
                        values["ms2_normalized_intensities"][index],
                        "to_pylist",
                    )
                    else values["ms2_normalized_intensities"][index],
                    "precursor_mz": float(values["precursor_mz"][index]),
                    "adduct": str(values["adduct"][index]),
                    "ionization_mode": values["ionization_mode"][index],
                    "collision_energy": values["collision_energy_ev"][index],
                }
            )
    missing = sorted(set(truth) - set(spectra))
    if missing:
        raise ValueError(
            f"missing holdout query spectra for {len(missing)} molecules: {missing[:5]}"
        )
    return truth, spectra


def _score_domain(
    candidate_rows: pd.DataFrame,
    truth: dict[str, str],
    spectra: dict[str, list[dict[str, Any]]],
    scorers: dict[str, BundleScorer],
    *,
    max_queries: int = 0,
) -> tuple[dict[str, list[str]], dict[str, list[str]], pd.DataFrame]:
    available = set(candidate_rows["query"].astype(str))
    missing = sorted(set(truth) - available)
    if missing:
        raise ValueError(
            f"candidate table misses {len(missing)} domain queries: {missing[:5]}"
        )
    queries = [query for query in truth if query in available]
    if max_queries:
        queries = queries[:max_queries]
    active_truth = {query: truth[query] for query in queries}
    groups = {
        str(query): group.sort_values("rank_base", kind="stable")
        for query, group in candidate_rows.groupby("query", sort=False)
    }
    base = {
        query: _base_order(groups[query])
        for query in queries
    }
    before = {query: list(base[query]) for query in queries}
    after: dict[str, list[str]] = {}
    per_query = []
    for position, query in enumerate(queries, start=1):
        group = groups[query]
        identities = [identity for identity in base[query] if identity]
        smiles = _smiles_by_identity(group)
        candidates = [smiles[identity] for identity in identities]
        scores_by_model = {}
        for name, scorer in scorers.items():
            raw = scorer.score_candidates(spectra[query], candidates)
            scores_by_model[name] = raw
        combined = np.mean(
            [
                _zscore(scores)
                for scores in scores_by_model.values()
            ],
            axis=0,
        )
        score_map = {
            identity: float(score)
            for identity, score in zip(identities, combined, strict=True)
        }
        revised = _tail_order(base[query], score_map)
        if not revised:
            revised = list(base[query])
        if revised and base[query]:
            revised[0] = base[query][0]
        if len(revised) != len(base[query]) or set(revised) != set(base[query]):
            raise AssertionError(f"candidate set changed for {query}")
        after[query] = revised
        per_query.append(
            {
                "query": query,
                "truth": active_truth[query],
                "rank_before": _rank(before[query], active_truth[query]),
                "rank_after": _rank(revised, active_truth[query]),
                "candidate_count": len(revised),
                "mean_z_b160w": float(
                    scores_by_model["b160w"].mean()
                )
                if "b160w" in scores_by_model
                else None,
                "mean_z_b80s": float(scores_by_model["b80s"].mean())
                if "b80s" in scores_by_model
                else None,
            }
        )
        if position % 25 == 0 or position == len(queries):
            print(
                f"{position}/{len(queries)} queries scored",
                flush=True,
            )
    return before, after, pd.DataFrame(per_query)


def _rank(order: list[str], target: str) -> int | None:
    for rank, identity in enumerate(order, start=1):
        if identity == target:
            return rank
    return None


def _check_scorers(scorers: dict[str, BundleScorer]) -> dict[str, str]:
    hashes = {}
    for name, scorer in scorers.items():
        digest = sha256(scorer.checkpoint)
        expected = EXPECTED_CHECKPOINT_SHA256.get(name)
        if expected is not None and digest != expected:
            raise ValueError(f"{name} checkpoint hash mismatch: {digest}")
        hashes[name] = digest
    return hashes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--candidate-rows", type=Path)
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--holdout-rows", type=Path)
    parser.add_argument("--holdout-queries", type=Path)
    parser.add_argument("--holdout-truth", type=Path)
    parser.add_argument(
        "--holdout-train",
        type=Path,
        default=Path("data/raw/train.parquet"),
    )
    parser.add_argument("--b160w", type=Path, required=True)
    parser.add_argument("--b80s", type=Path, required=True)
    parser.add_argument("--b160w-config", type=Path, required=True)
    parser.add_argument("--b80s-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    torch.set_num_threads(max(1, int(args.threads)))
    shared_fingerprints: dict[str, np.ndarray | None] = {}
    scorers = {
        "b160w": BundleScorer(
            args.b160w.parent,
            args.b160w,
            config_path=args.b160w_config,
            device=args.device,
            fingerprint_cache=shared_fingerprints,
        ),
        "b80s": BundleScorer(
            args.b80s.parent,
            args.b80s,
            config_path=args.b80s_config,
            device=args.device,
            fingerprint_cache=shared_fingerprints,
        ),
    }
    hashes = _check_scorers(scorers)
    report: dict[str, Any] = {
        "method": "b160w_b80s_tail_rerank",
        "candidate_set_preserved": True,
        "rank1_protected": True,
        "checkpoint_sha256": hashes,
        "device": args.device,
        "config": {
            "max_queries": args.max_queries,
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        "domains": {},
    }

    if args.candidate_rows is not None:
        if args.queries is None:
            raise ValueError("--queries is required with --candidate-rows")
        validation_rows = pd.read_parquet(args.candidate_rows)
        truth, spectra = _load_validation_spectra(
            args.queries,
            validation_rows,
            root=root,
        )
        before, after, per_query = _score_domain(
            validation_rows,
            truth,
            spectra,
            scorers,
            max_queries=args.max_queries,
        )
        report["domains"]["validation"] = {
            "queries": len(before),
            "base": _metrics(before, {q: truth[q] for q in before}),
            "treatment": _metrics(after, {q: truth[q] for q in before}),
            "paired": _bootstrap(
                before,
                after,
                {q: truth[q] for q in before},
                n_boot=args.n_boot,
                seed=args.seed,
            ),
        }
        per_query.to_csv(args.out / "validation_per_query.csv", index=False)

    if args.holdout_rows is not None:
        if args.holdout_queries is None or args.holdout_truth is None:
            raise ValueError(
                "--holdout-queries and --holdout-truth are required with "
                "--holdout-rows"
            )
        holdout_rows = pd.read_parquet(args.holdout_rows)
        truth, spectra = _load_holdout_spectra(
            args.holdout_queries,
            args.holdout_truth,
            args.holdout_train,
        )
        before, after, per_query = _score_domain(
            holdout_rows,
            truth,
            spectra,
            scorers,
            max_queries=args.max_queries,
        )
        report["domains"]["holdout_full"] = {
            "queries": len(before),
            "base": _metrics(before, {q: truth[q] for q in before}),
            "treatment": _metrics(after, {q: truth[q] for q in before}),
            "paired": _bootstrap(
                before,
                after,
                {q: truth[q] for q in before},
                n_boot=args.n_boot,
                seed=args.seed,
            ),
        }
        per_query.to_csv(args.out / "holdout_per_query.csv", index=False)

    if not report["domains"]:
        raise ValueError("at least one domain must be requested")
    report["runtime"] = {
        "wall_seconds": round(time.monotonic() - t0, 3),
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * 1024,
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
