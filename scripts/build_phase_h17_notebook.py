"""Build the Kaggle H17 notebook from the H13 v4 (0.516) source.

The generated notebook appends exactly two cells:
  1. the embedded Phase H17 overlay module (source hash checked), and
  2. the runtime entry point for Stage A ICE+GL fusion and Stage B AN2.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kaggle/phase-h13-0515-poslk3-negglacier4ens"
SOURCE_NB = SOURCE_DIR / "casmi26-h13-0515-poslk3-negglacier4ens.ipynb"
SOURCE_META = SOURCE_DIR / "kernel-metadata.json"
OVERLAY = ROOT / "scripts/phase_h17_overlay.py"

OUT_DIR = ROOT / "kaggle/phase-h17-0516-icegl-an2"
OUT_NB = OUT_DIR / "casmi26-h17-0516-icegl-an2.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
KERNEL_ID = "nguynhucng/casmi26-h17-0516-icegl-an2"
KERNEL_TITLE = "Casmi26 H17 0516 Icegl An2"


def _code_cells(nb: dict) -> list[dict]:
    return [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]


def _code_source(nb: dict) -> str:
    return "\n".join("".join(cell.get("source", [])) for cell in _code_cells(nb))


def _make_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def _module_cell(overlay_source: bytes) -> str:
    encoded = base64.b64encode(zlib.compress(overlay_source, 9)).decode("ascii")
    digest = hashlib.sha256(overlay_source).hexdigest()
    return f'''# ===== PHASE H17 MODULE: embedded overlay source, SHA-256 checked =====
import base64, hashlib, os, traceback, zlib
from pathlib import Path

_h17_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
_H17_SOURCE_B64 = "{encoded}"
_H17_SOURCE_SHA256 = "{digest}"

try:
    _h17_raw = zlib.decompress(base64.b64decode(_H17_SOURCE_B64))
    assert hashlib.sha256(_h17_raw).hexdigest() == _H17_SOURCE_SHA256, "H17 overlay source hash mismatch"
    exec(compile(_h17_raw.decode("utf-8"), "<phase_h17_overlay.py>", "exec"), globals())
    assert callable(globals().get("run_phase_h17_overlay")), "run_phase_h17_overlay missing"
    assert callable(globals().get("run_phase_h17_an2")), "run_phase_h17_an2 missing"
    H17_MODULE_OK = True
    print("[H17-CELL] module loaded", flush=True)
except Exception:
    H17_MODULE_OK = False
    traceback.print_exc()
    if not _h17_rerun:
        raise
    print("[H17-CELL] module load failed in scoring rerun; keeping submission.csv", flush=True)
'''


def _entry_cell() -> str:
    return '''# ===== PHASE H17 ENTRY: Stage A ICE+GL same-formula fusion -> Stage B AN2 =====
import glob, json, os, traceback
from pathlib import Path

_h17_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
sub_csv = Path("/kaggle/working/submission.csv")

try:
    _test_hits = sorted(
        [
            path for path in glob.glob("/kaggle/input/**/test.parquet", recursive=True)
            if "sample_submission" not in path.replace("\\\\", "/").split("/")
        ],
        key=lambda path: (len(path), path),
    )
    _ice_hits = sorted(
        [
            path for path in glob.glob("/kaggle/input/**/fuse.py", recursive=True)
            if "iceberg" in path.lower()
        ],
        key=lambda path: (len(path), path),
    )
    _gl_hits = sorted(
        [
            path for path in glob.glob("/kaggle/input/**/gl_fuse.py", recursive=True)
            if "glacier" in path.lower()
        ],
        key=lambda path: (len(path), path),
    )
    if not (_test_hits and _ice_hits and _gl_hits):
        raise FileNotFoundError("H17 inputs missing: test.parquet / fuse.py / gl_fuse.py")
    test_pq = Path(_test_hits[0])
    ice_pkg = Path(_ice_hits[0]).parent
    gl_pkg = Path(_gl_hits[0]).parent
    print(f"[H17-CELL] inputs test={test_pq} ice_pkg={ice_pkg} gl_pkg={gl_pkg}", flush=True)
except Exception:
    traceback.print_exc()
    if not _h17_rerun:
        raise
    test_pq = ice_pkg = gl_pkg = None
    print("[H17-CELL] input discovery failed in scoring rerun; keeping submission.csv", flush=True)

if globals().get("H17_MODULE_OK") and test_pq is not None:
    try:
        _icegl_audit = run_phase_h17_overlay(
            work_dir=Path("/kaggle/working"),
            test_parquet=test_pq,
            sub_csv=sub_csv,
            ice_pkg=ice_pkg,
            gl_pkg=gl_pkg,
            budget_s=2400,
            grace_s=300,
        )
        print("[H17-CELL] icegl", json.dumps(_icegl_audit, indent=1), flush=True)
    except Exception:
        traceback.print_exc()
        if not _h17_rerun:
            raise
        print("[H17-CELL] Stage A failed in scoring rerun; keeping submission.csv", flush=True)

    try:
        _an2_audit = run_phase_h17_an2(
            work_dir=Path("/kaggle/working"),
            sub_csv=sub_csv,
        )
        print("[H17-CELL] an2", json.dumps(_an2_audit, indent=1), flush=True)
    except Exception:
        traceback.print_exc()
        if not _h17_rerun:
            raise
        print("[H17-CELL] Stage B failed in scoring rerun; keeping submission.csv", flush=True)

print("[H17-CELL] done", flush=True)
'''


def main() -> int:
    if not SOURCE_NB.is_file() or not SOURCE_META.is_file() or not OVERLAY.is_file():
        print(
            f"[build-h17] missing source: nb={SOURCE_NB} meta={SOURCE_META} overlay={OVERLAY}",
            file=sys.stderr,
        )
        return 1

    nb = json.loads(SOURCE_NB.read_text(encoding="utf-8"))
    source_cells = len(nb["cells"])
    source_code = _code_source(nb)
    anchor = "run_phase_h13_overlay("
    anchor_count = source_code.count(anchor)
    if anchor_count != 1:
        print(
            f"[build-h17] expected exactly one {anchor!r} in source code cells; "
            f"found {anchor_count}",
            file=sys.stderr,
        )
        return 1

    overlay_source = OVERLAY.read_bytes()
    overlay_text = overlay_source.decode("utf-8")
    nb["cells"].append(_make_cell(_module_cell(overlay_source)))
    nb["cells"].append(_make_cell(_entry_cell()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = json.loads(SOURCE_META.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = OUT_NB.name
    meta["is_private"] = True
    datasets = list(meta.get("dataset_sources", []))
    for required in (
        "ahmedberatozer/casmi26-glacier",
        "ahmedberatozer/casmi26-iceberg",
    ):
        if required not in datasets:
            raise AssertionError(f"source metadata missing dataset: {required}")
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Re-read both artifacts and validate the builder contract.
    built_nb = json.loads(OUT_NB.read_text(encoding="utf-8"))
    built_meta = json.loads(OUT_META.read_text(encoding="utf-8"))
    built_code = _code_source(built_nb)
    assert len(built_nb["cells"]) == source_cells + 2
    assert built_code.count(anchor) == 1
    assert built_code.count("phase_h17") >= 2
    assert "run_phase_h17_overlay(" in built_code
    assert "run_phase_h17_an2(" in built_code
    assert built_meta["id"] == KERNEL_ID
    assert built_meta["title"] == KERNEL_TITLE
    assert built_meta["code_file"] == OUT_NB.name
    assert built_meta["docker_image"] == json.loads(
        SOURCE_META.read_text(encoding="utf-8")
    )["docker_image"]
    assert built_meta["competition_sources"] == json.loads(
        SOURCE_META.read_text(encoding="utf-8")
    )["competition_sources"]

    print(
        f"BUILDER_OK cells={len(built_nb['cells'])} "
        f"added=2 kernel={KERNEL_ID} overlay_sha256={hashlib.sha256(overlay_source).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
