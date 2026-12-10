"""Stack the four live tail channels onto the 0.492 base, in a defined order.

Every layer is appended as its own cell, wrapped so an exception in one layer
cannot stop the ones after it (a Kaggle "Run All" aborts the notebook on an
uncaught exception, which would silently drop every later layer).

Order and why:
  1. class2_honest_mass_prior  — the only rank-1 mover; it reads ranks 2-3 of the
     list the pipeline produced, so it must see that list untouched.
  2. class2_union_tail         — rebuilds ranks 2-25 but keeps rank 1, so layer 1
     survives it.
  3. c3_runtime_expanded       — generates candidates from the live test set and
     fuses weak-library tails; runs on a rebuilt list so its gallery hits are not
     discarded by layer 2.
  4. c3_salt_tail              — preserves ranks 1-19, inserts at most two at
     20-25; last so nothing after it can reorder the tail.

The Class-3 formula partition is deliberately NOT included: it reads
`formula_partition.parquet`, a table keyed by visible `molecule_id`, so it
contributes nothing on the hidden set.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kaggle/submit-lam35ctl"
OUTPUT = ROOT / "kaggle/submit-c3stack-492"
KERNEL_ID = "nguynhucng/casmi26-submit-c3stack-492"
EXTRA_DATASETS = (
    "nguynhucng/casmi26-c3-sodium-salts",
    "nguynhucng/casmi26-c3-runtime-expanded-v1",
)
LAYERS = (
    ("class2_honest_mass_prior", ROOT / "kaggle/overlays/class2_honest_mass_prior.py"),
    ("class2_union_tail", ROOT / "kaggle/overlays/class2_union_tail.py"),
    ("c3_runtime_expanded", ROOT / "kaggle/overlays/c3_runtime_expanded.py"),
    ("c3_salt_tail", ROOT / "kaggle/overlays/c3_salt_tail.py"),
)
# a layer that needs a mounted dataset declares it here, so dropping the layer
# also drops the 1.5 GB mount (and its glob surface) from the kernel metadata
DATASET_BY_LAYER = {
    "c3_runtime_expanded": "nguynhucng/casmi26-c3-runtime-expanded-v1",
    "c3_salt_tail": "nguynhucng/casmi26-c3-sodium-salts",
}


def guarded_cell(name: str, source: str) -> list[str]:
    """Wrap one overlay so its failure is reported and the next layer still runs."""
    body = [
        line
        for line in source.splitlines()
        if line.strip() != "from __future__ import annotations"
    ]
    inner = textwrap.indent("\n".join(body), "    ")
    header = f"# ===== stack layer {name} =====\n"
    guard = "try:\n"
    except_block = (
        "except Exception:\n"
        "    import traceback\n"
        "    traceback.print_exc()\n"
        f"    print('[stack] {name} failed; earlier layers preserved')\n"
    )
    return (header + guard + inner + "\n" + except_block).splitlines(keepends=True)


def build_variant(
    source: Path = SOURCE,
    output: Path = OUTPUT,
    *,
    kernel_id: str = KERNEL_ID,
    extra_datasets: tuple[str, ...] | None = None,
    layers: tuple[tuple[str, Path], ...] = LAYERS,
) -> Path:
    source, output = Path(source), Path(output)
    if extra_datasets is None:
        extra_datasets = tuple(
            DATASET_BY_LAYER[name] for name, _ in layers if name in DATASET_BY_LAYER
        )
    notebook_path = source / "notebook.ipynb"
    metadata_path = source / "kernel-metadata.json"
    if not notebook_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"missing source notebook or metadata in {source}")

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    for name, overlay_path in layers:
        overlay = Path(overlay_path).read_text(encoding="utf-8")
        notebook.setdefault("cells", []).append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": guarded_cell(name, overlay),
            }
        )

    metadata["id"] = str(kernel_id)
    metadata.pop("id_no", None)
    metadata["title"] = str(kernel_id).split("/")[-1]
    metadata["code_file"] = "notebook.ipynb"
    metadata["is_private"] = True
    metadata["enable_gpu"] = True
    metadata["enable_internet"] = False
    datasets = list(metadata.get("dataset_sources") or [])
    for dataset in extra_datasets:
        if dataset not in datasets:
            datasets.append(dataset)
    metadata["dataset_sources"] = datasets

    output.mkdir(parents=True, exist_ok=True)
    (output / "notebook.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--kernel-id", default=KERNEL_ID)
    parser.add_argument(
        "--layers",
        default=",".join(name for name, _ in LAYERS),
        help="comma-separated subset, in order, of: " + ", ".join(n for n, _ in LAYERS),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    known = dict(LAYERS)
    names = [name.strip() for name in args.layers.split(",") if name.strip()]
    unknown = [name for name in names if name not in known]
    if unknown or not names:
        raise SystemExit(f"unknown or empty layer selection: {unknown}")
    chosen = tuple((name, known[name]) for name in names)
    destination = build_variant(
        args.source, args.out, kernel_id=args.kernel_id, layers=chosen
    )
    print("wrote", destination)
    print("layers:", [name for name, _ in chosen])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
