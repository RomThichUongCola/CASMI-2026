"""Append the sodium-salt tail overlay and attach its compact dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "kaggle" / "pulled-487"
DEFAULT_DESTINATION = ROOT / "kaggle" / "fork-c3salt-487"
DEFAULT_KERNEL_ID = "cngnguynhuuz/casmi26-fork-c3salt-487"
DEFAULT_DATASET = "cngnguynhuuz/casmi26-c3-sodium-salts"


def build_variant(
    source: Path,
    destination: Path,
    *,
    kernel_id: str,
    dataset_source: str,
    overlay_path: Path | None = None,
) -> Path:
    source = Path(source)
    destination = Path(destination)
    overlay_path = overlay_path or ROOT / "kaggle" / "overlays" / "c3_salt_tail.py"
    notebook_path = next(source.glob("*.ipynb"), None)
    metadata_path = source / "kernel-metadata.json"
    if notebook_path is None or not metadata_path.is_file():
        raise FileNotFoundError("source notebook or kernel metadata is missing")

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    overlay = overlay_path.read_text(encoding="utf-8")
    notebook.setdefault("cells", []).append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": overlay.splitlines(keepends=True),
        }
    )
    metadata["id"] = str(kernel_id)
    metadata.pop("id_no", None)
    metadata["title"] = str(kernel_id).split("/")[-1]
    metadata["code_file"] = "notebook.ipynb"
    dataset_sources = list(metadata.get("dataset_sources") or [])
    if dataset_source not in dataset_sources:
        dataset_sources.append(dataset_source)
    metadata["dataset_sources"] = dataset_sources

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "notebook.ipynb").write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--kernel-id", default=DEFAULT_KERNEL_ID)
    parser.add_argument("--dataset-source", default=DEFAULT_DATASET)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    destination = build_variant(
        args.source,
        args.out,
        kernel_id=args.kernel_id,
        dataset_source=args.dataset_source,
    )
    print("wrote", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
