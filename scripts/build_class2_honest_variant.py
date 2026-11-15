"""Build a Class-2 notebook variant for the honest source-count mass prior."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "EXPORTED FROZEN FINAL25"
UNION_APPLY = "_class2_union_apply()"
UNION_DISABLE = "UNION_MASS_MIN_SOURCES = 99\n"


def _cell_text(cell: dict) -> str:
    source = cell.get("source", "")
    return source if isinstance(source, str) else "".join(source)


def _set_cell_text(cell: dict, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def _find_notebook(root: Path, code_file: str) -> Path:
    notebook = root / code_file
    if notebook.is_file():
        return notebook
    candidates = sorted(root.glob("*.ipynb"))
    if len(candidates) != 1:
        raise ValueError(f"cannot identify source notebook in {root}")
    return candidates[0]


def build_variant(
    source: Path,
    output: Path,
    kernel_id: str,
    overlay: Path,
    *,
    disable_union_mass_prior: bool = True,
) -> None:
    """Copy a notebook and append the standalone honest mass-prior cell.

    The source notebook contains the older union overlay. Disabling that
    overlay's mass prior is intentional: the experiment must run one leader
    correction, not two competing corrections.
    """
    source = Path(source).resolve()
    output = Path(output).resolve()
    # Chặn xoá nhầm: không bao giờ dựng vào trong chính notebook nguồn.
    if output == source or source in output.parents:
        raise ValueError("refusing to build inside the source notebook")
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)

    metadata_path = output / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source_code_file = str(metadata.get("code_file", "notebook.ipynb"))
    source_notebook = _find_notebook(output, source_code_file)
    notebook_path = output / "notebook.ipynb"
    if source_notebook != notebook_path:
        source_notebook.replace(notebook_path)

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    joined = "\n".join(_cell_text(cell) for cell in notebook["cells"])
    if joined.count(ANCHOR) != 1:
        raise ValueError(f"expected one {ANCHOR!r} anchor")

    if disable_union_mass_prior:
        union_cells = [
            cell for cell in notebook["cells"] if UNION_APPLY in _cell_text(cell)
        ]
        if len(union_cells) != 1:
            raise ValueError(f"expected one {UNION_APPLY!r} cell")
        text = _cell_text(union_cells[0])
        _set_cell_text(union_cells[0], UNION_DISABLE + text)

    overlay_source = Path(overlay).read_text(encoding="utf-8")
    header = (
        "# The union mass prior is disabled in its cell; run only this honest rule."
        if disable_union_mass_prior
        else "# No union overlay in this source; this cell is the only leader correction."
    )
    cell_source = header + "\n" + overlay_source + "\n"
    compile(cell_source, str(overlay), "exec")
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": cell_source.splitlines(keepends=True),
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
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"wrote {output} | {len(notebook['cells'])} cells | "
        f"{notebook_path.stat().st_size / 1e6:.2f} MB"
    )


def main() -> None:
    import os

    source = Path(
        os.environ.get(
            "C2H_SRC",
            ROOT / "kaggle/fork-c2union-487-massprior-v2",
        )
    )
    output = Path(
        os.environ.get(
            "C2H_OUT",
            ROOT / "kaggle/fork-c2honest-487",
        )
    )
    kernel_id = os.environ.get(
        "C2H_ID",
        "cngnguynhuuz/casmi26-fork-c2honest-487",
    )
    overlay = ROOT / "kaggle/overlays/class2_honest_mass_prior.py"
    build_variant(source, output, kernel_id, overlay)


if __name__ == "__main__":
    main()
