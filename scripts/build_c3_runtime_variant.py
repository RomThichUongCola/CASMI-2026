"""Build the clean 0.487 notebook with a runtime Class-3 expanded overlay."""

from __future__ import annotations

import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kaggle/pulled-487"
OUTPUT = ROOT / "kaggle/fork-c3runtime-487"
OVERLAY = ROOT / "kaggle/overlays/c3_runtime_expanded.py"
KERNEL_ID = "nguynhucng/casmi26-fork-c3runtime-487"
DATASET = "nguynhucng/casmi26-c3-runtime-expanded-v1"


def _find_notebook(root: Path, code_file: str) -> Path:
    candidate = root / code_file
    if candidate.is_file():
        return candidate
    notebooks = sorted(root.glob("*.ipynb"))
    if len(notebooks) != 1:
        raise ValueError(f"cannot identify source notebook in {root}")
    return notebooks[0]


def build_variant(
    source: Path = SOURCE,
    output: Path = OUTPUT,
    *,
    overlay: Path = OVERLAY,
    kernel_id: str = KERNEL_ID,
    dataset: str = DATASET,
) -> None:
    """Copy a clean source, normalize its notebook name, and append the overlay."""
    source = Path(source)
    output = Path(output)
    overlay = Path(overlay)
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_notebook = _find_notebook(
        output,
        str(metadata.get("code_file", "notebook.ipynb")),
    )
    notebook_path = output / "notebook.ipynb"
    if source_notebook != notebook_path:
        source_notebook.replace(notebook_path)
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

