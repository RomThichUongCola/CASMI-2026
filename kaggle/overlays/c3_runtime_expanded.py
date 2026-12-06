"""Generate and apply the expanded-vocabulary Class-3 channel at rerun time."""

from __future__ import annotations

import glob
import hashlib
import importlib.util
from io import BytesIO
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tarfile
import traceback

import numpy as np
import pandas as pd


MARKER = "c3_runtime_manifest.json"
MASS_PPM = 10.0
LIBRARY_TAU = 0.9
BASE_WEIGHT = 0.5
RANK_CONSTANT = 2.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_paths(asset_root: Path) -> dict[str, Path]:
    root = Path(asset_root)
    paths = {
        "gallery": root / "assets/gallery.parquet",
        "gallery_embeddings": root / "assets/gallery_adapted.npy",
        "model": root / "assets/DreaMS_embedding_model_torchscript.pt",
        "adapter": root / "assets/dreams_adapter_120k_v1.pt",
        "vocabulary": root / "assets/fragment_vocabulary_top200.json",
        "query_script": (
            root / "package/scripts/build_c3_test_query_table.py"
        ),
        "generate_script": (
            root / "package/scripts/eval_timstof_analog_editing.py"
        ),
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"runtime Class-3 assets missing: {missing}"
        )
    return paths


def build_runtime_commands(
    asset_root: Path,
    *,
    test_path: Path,
    work_dir: Path,
    python: str = sys.executable,
) -> tuple[list[str], list[str], dict[str, Path]]:
    """Return the query-embedding and candidate-generation commands."""
    paths = _asset_paths(asset_root)
    work = Path(work_dir)
    query_dir = work / "query"
    queries = query_dir / "queries.parquet"
    query_embeddings = query_dir / "adapted_embeddings.npy"
    report = work / "runtime_report.json"
    paths.update(
        {
            "work": work,
            "query_dir": query_dir,
            "queries": queries,
            "query_embeddings": query_embeddings,
            "report": report,
        }
    )
    query_command = [
        python,
        str(paths["query_script"]),
        "--test",
        str(test_path),
        "--model",
        str(paths["model"]),
        "--adapter",
        str(paths["adapter"]),
        "--out",
        str(query_dir),
        "--device",
        "cpu",
        "--batch-size",
        "16",
        "--n-peaks",
        "100",
    ]
    generate_command = [
        python,
        str(paths["generate_script"]),
        "--train",
        str(paths["gallery"]),
        "--embeddings",
        str(paths["gallery_embeddings"]),
        "--out",
        str(report),
        "--query",
        str(queries),
        "--query-embeddings",
        str(query_embeddings),
        "--query-key-column",
        "molecule_id",
        "--max-queries",
        "0",
        "--parents",
        "8",
        "--max-steps",
        "2",
        "--max-per-parent",
        "60",
        "--ppm",
        str(MASS_PPM),
        "--chunk-size",
        "8192",
        "--fragment-vocabulary",
        str(paths["vocabulary"]),
        "--fragment-max-per-parent",
        "100",
        "--parent-rerank-spectra",
        "--parent-pool",
        "256",
        "--spectral-weight",
        "0.25",
        "--spectral-max-spectra",
        "8",
        "--gallery-instrument",
        "all",
        "--generated-only",
    ]
    query_dir.mkdir(parents=True, exist_ok=True)
    return query_command, generate_command, paths


def load_runtime_module(asset_root: Path):
    """Load the packaged overlay module without relying on global sys.path."""
    path = Path(asset_root) / "package/src/casmi/c3_runtime_overlay.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(
        "c3_runtime_overlay_attached",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load runtime module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def top1_change_count(before: pd.DataFrame, after: pd.DataFrame) -> int:
    """Count rows whose first semicolon-separated candidate changed."""
    left = before.set_index("molecule_id").reindex(after.molecule_id)
    if len(left) != len(after):
        raise AssertionError("submission molecule IDs changed")
    return int(
        sum(
            str(old).split(";", 1)[0] != str(new).split(";", 1)[0]
            for old, new in zip(left.smiles, after.smiles, strict=True)
        )
    )


def _find_asset_root() -> Path:
    roots = sorted(
        {
            str(Path(path).parent)
            for path in glob.glob(
                f"/kaggle/input/**/{MARKER}",
                recursive=True,
            )
        }
    )
    if not roots:
        raise FileNotFoundError(f"attached dataset marker {MARKER} not found")
    return Path(roots[0])


def materialize_runtime_assets(asset_root: Path, work_dir: Path) -> Path:
    """Extract uploaded directory archives into a writable working root."""
    source = Path(asset_root)
    direct_assets = source / "assets"
    direct_package = source / "package"
    if (
        (direct_assets / "gallery.parquet").is_file()
        and (direct_package / "src/casmi/c3_runtime_overlay.py").is_file()
    ):
        return source
    target = Path(work_dir) / "materialized"
    if (
        (target / "assets/gallery.parquet").is_file()
        and (
            target
            / "package/src/casmi/c3_runtime_overlay.py"
        ).is_file()
    ):
        return target
    nested_assets = source / "assets/assets"
    nested_package = source / "package/package"
    if (
        (nested_assets / "gallery.parquet").is_file()
        and (nested_package / "src/casmi/c3_runtime_overlay.py").is_file()
    ):
        target.mkdir(parents=True, exist_ok=True)
        os.symlink(nested_assets, target / "assets", target_is_directory=True)
        os.symlink(
            nested_package,
            target / "package",
            target_is_directory=True,
        )
        return target
    target.mkdir(parents=True, exist_ok=True)
    base = target.resolve()
    for name in ("assets.tar", "package.tar"):
        archive_path = source / name
        if not archive_path.is_file():
            raise FileNotFoundError(archive_path)
        with tarfile.open(archive_path, "r") as archive:
            members = []
            for member in archive.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(f"unsafe link in {archive_path}")
                destination = (base / member.name).resolve()
                if not destination.is_relative_to(base):
                    raise ValueError(f"unsafe path in {archive_path}")
                members.append(member)
            archive.extractall(base, members=members, filter="data")
    return target


def _competition_test_path() -> Path:
    scope_path = globals().get("COMP")
    if scope_path:
        candidate = Path(str(scope_path)) / "test.parquet"
        if candidate.is_file():
            return candidate
    for candidate in (
        Path(
            "/kaggle/input/competitions/"
            "enveda-CASMI26-molecule-id-mass-spectra/test.parquet"
        ),
        Path(
            "/kaggle/input/"
            "enveda-CASMI26-molecule-id-mass-spectra/test.parquet"
        ),
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("competition test.parquet not found")


def _coerce_library_scores(values) -> dict[str, float]:
    if not isinstance(values, dict):
        return {}
    output = {}
    for molecule_id, value in values.items():
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            output[str(molecule_id)] = score
    return output


def _load_library_scores() -> tuple[dict[str, float], str | None]:
    scores = _coerce_library_scores(globals().get("LIB_MAX"))
    if scores:
        return scores, "LIB_MAX"
    base = globals().get("BASE")
    if isinstance(base, dict):
        values = {}
        for molecule_id, entry in base.items():
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                values[molecule_id] = entry[2]
        scores = _coerce_library_scores(values)
        if scores:
            return scores, "BASE"
    for path in (
        Path("/kaggle/working/neural_candidate_features.parquet"),
        Path("/kaggle/working/frozen_candidate_evidence.parquet"),
    ):
        if not path.is_file():
            continue
        frame = pd.read_parquet(
            path,
            columns=["molecule_id", "library_max"],
        )
        values = pd.to_numeric(frame.library_max, errors="coerce")
        usable = pd.DataFrame(
            {
                "molecule_id": frame.molecule_id.astype(str),
                "library_max": values,
            }
        )
        usable = usable[
            usable.library_max.notna() & np.isfinite(usable.library_max)
        ]
        if len(usable):
            scores = {
                str(molecule_id): float(value)
                for molecule_id, value in usable.groupby(
                    "molecule_id",
                    sort=False,
                ).library_max.max().items()
            }
            return scores, str(path)
    return {}, None


def _run(command: list[str], *, env: dict[str, str]) -> None:
    print("[c3-runtime] running", " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def _validate_submission(frame, expected_ids) -> None:
    if list(frame.columns) != ["molecule_id", "smiles"]:
        raise AssertionError("submission columns changed")
    if frame.molecule_id.astype(str).tolist() != list(expected_ids):
        raise AssertionError("submission molecule order changed")
    if not frame.molecule_id.is_unique:
        raise AssertionError("submission has duplicate molecule IDs")
    if frame.smiles.isna().any():
        raise AssertionError("submission has null SMILES")
    counts = frame.smiles.astype(str).map(
        lambda value: len([item for item in value.split(";") if item])
    )
    if not counts.between(1, 25).all():
        raise AssertionError("submission candidate count is outside 1..25")


def _apply_from_kaggle() -> dict:
    submission_path = Path("/kaggle/working/submission.csv")
    if not submission_path.is_file():
        raise FileNotFoundError(submission_path)
    control = submission_path.read_bytes()
    report = {"status": "started"}
    try:
        work = Path("/kaggle/working/c3_runtime_expanded")
        asset_root = materialize_runtime_assets(_find_asset_root(), work)
        test_path = _competition_test_path()
        query_command, generate_command, paths = build_runtime_commands(
            asset_root,
            test_path=test_path,
            work_dir=work,
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(asset_root / "package"),
                str(asset_root / "package/src"),
                env.get("PYTHONPATH", ""),
            ]
        )
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        if not paths["report"].is_file():
            _run(query_command, env=env)
            _run(generate_command, env=env)
        generated = json.loads(paths["report"].read_text(encoding="utf-8"))

        runtime_module = load_runtime_module(asset_root)
        submission = pd.read_csv(
            BytesIO(control),
            dtype=str,
            keep_default_na=False,
        )
        expected_ids = submission.molecule_id.astype(str).tolist()
        library_scores, library_source = _load_library_scores()
        if not library_scores:
            raise ValueError("library evidence missing")
        revised, audits = runtime_module.apply_report(
            submission,
            generated,
            library_scores=library_scores,
            library_tau=LIBRARY_TAU,
            base_weight=BASE_WEIGHT,
            rank_constant=RANK_CONSTANT,
            preserve_top=1,
            ppm=MASS_PPM,
            limit=25,
        )
        _validate_submission(revised, expected_ids)
        identity_counts = []
        for value in revised.smiles.astype(str):
            keys = [
                runtime_module._metric_key(item)
                for item in value.split(";")
                if item
            ]
            if any(key is None for key in keys):
                raise AssertionError("submission contains an invalid metric key")
            identity_counts.append(len(keys) - len(set(keys)))
        if any(identity_counts):
            raise AssertionError("submission contains duplicate metric identities")

        temporary = submission_path.with_suffix(".csv.tmp")
        revised.to_csv(temporary, index=False)
        os.replace(temporary, submission_path)
        report.update(
            {
                "status": "applied",
                "rows": int(len(revised)),
                "changed": int(
                    sum(
                        a != b
                        for a, b in zip(
                            submission.smiles.astype(str),
                            revised.smiles.astype(str),
                            strict=True,
                        )
                    )
                ),
                "top1_changed": top1_change_count(submission, revised),
                "status_counts": {
                    status: sum(row["status"] == status for row in audits)
                    for status in sorted({row["status"] for row in audits})
                },
                "library_source": library_source,
                "asset_root": str(asset_root),
                "test_path": str(test_path),
                "generated_queries": int(generated.get("n_queries", 0)),
                "candidate_contract": True,
                "child_peak_rss_kib": int(
                    resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                ),
                "report_sha256": _sha256(paths["report"]),
                "submission_sha256": _sha256(submission_path),
            }
        )
    except Exception as exc:
        submission_path.write_bytes(control)
        report.update(
            {
                "status": "fallback",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "control_restored": True,
            }
        )
        traceback.print_exc()
    Path("/kaggle/working/c3_runtime_expanded_audit.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "[c3-runtime]",
        json.dumps({key: value for key, value in report.items() if key != "rows_detail"}),
        flush=True,
    )
    return report


if Path("/kaggle/working").is_dir():
    _apply_from_kaggle()

