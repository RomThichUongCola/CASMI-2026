"""Append the msBuddy formula partition overlay to the Class-3 fork."""

from __future__ import annotations

import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kaggle/fork-c3dreams-487"
OUTPUT = ROOT / "kaggle/fork-c3formula-487"
OVERLAY = ROOT / "kaggle/overlays/c3_formula_partition.py"
KERNEL_ID = "nguynhucng/casmi26-fork-c3formula-487"
DATASET = "nguynhucng/casmi26-c3-formula-partition"


def build_variant(
    source: Path = SOURCE,
    output: Path = OUTPUT,
    *,
    overlay: Path = OVERLAY,
    kernel_id: str = KERNEL_ID,
    dataset: str = DATASET,
) -> None:
    source = Path(source)
    output = Path(output)
    overlay = Path(overlay)
    if not (source / "notebook.ipynb").is_file():
        raise FileNotFoundError(source / "notebook.ipynb")
    if not overlay.is_file():
        raise FileNotFoundError(overlay)
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    notebook_path = output / "notebook.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    overlay_source = overlay.read_text(encoding="utf-8")
    compile(overlay_source, str(overlay), "exec")
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": overlay_source.splitlines(keepends=True),
        }
    )
    notebook_path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["id"] = kernel_id
    metadata.pop("id_no", None)
    metadata["title"] = kernel_id.split("/")[-1].replace("-", " ")
    metadata["code_file"] = "notebook.ipynb"
    sources = list(metadata.get("dataset_sources") or [])
    if dataset not in sources:
        sources.append(dataset)
    metadata["dataset_sources"] = sources
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {output} | cells={len(notebook['cells'])} | "
        f"dataset={dataset}"
    )


if __name__ == "__main__":
    build_variant()
