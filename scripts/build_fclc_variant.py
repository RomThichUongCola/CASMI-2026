"""Build the FCLC notebook variant from the H17 ICE+GL notebook."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kaggle/phase-h17-0516-icegl-an2"
SOURCE_NB = SOURCE_DIR / "casmi26-h17-0516-icegl-an2.ipynb"
SOURCE_META = SOURCE_DIR / "kernel-metadata.json"
OVERLAY = ROOT / "scripts/phase_fclc_overlay.py"

OUT_DIR = ROOT / "kaggle/phase-h17b-fclc"
OUT_NB = OUT_DIR / "casmi26-h17b-fclc.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"
KERNEL_ID = "nguynhucng/casmi26-h17b-fclc"
KERNEL_TITLE = "casmi26-h17b-fclc"

try:
    from build_phase_h17_notebook import _code_source, _make_cell
except ImportError:
    from scripts.build_phase_h17_notebook import _code_source, _make_cell


def _module_cell(overlay_source: bytes) -> str:
    encoded = base64.b64encode(zlib.compress(overlay_source, 9)).decode("ascii")
    digest = hashlib.sha256(overlay_source).hexdigest()
    return f'''# ===== PHASE FCLC MODULE: embedded overlay source, SHA-256 checked =====
import base64, hashlib, os, traceback, zlib
from pathlib import Path

_fclc_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
_FCLC_SOURCE_B64 = "{encoded}"
_FCLC_SOURCE_SHA256 = "{digest}"

try:
    _fclc_raw = zlib.decompress(base64.b64decode(_FCLC_SOURCE_B64))
    assert hashlib.sha256(_fclc_raw).hexdigest() == _FCLC_SOURCE_SHA256, "FCLC overlay source hash mismatch"
    exec(compile(_fclc_raw.decode("utf-8"), "<phase_fclc_overlay.py>", "exec"), globals())
    assert callable(globals().get("run_phase_fclc")), "run_phase_fclc missing"
    FCLC_MODULE_OK = True
    print("[FCLC-CELL] module loaded", flush=True)
except Exception:
    FCLC_MODULE_OK = False
    traceback.print_exc()
    if not _fclc_rerun:
        raise
    print("[FCLC-CELL] module load failed in scoring rerun; keeping submission.csv", flush=True)
'''


def _entry_cell() -> str:
    return '''# ===== PHASE FCLC ENTRY: double-consensus rank-1 swap =====
import glob, json, os, traceback
from pathlib import Path

_fclc_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
sub_csv = Path("/kaggle/working/submission.csv")

try:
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
    if not (_ice_hits and _gl_hits):
        raise FileNotFoundError("FCLC inputs missing: fuse.py / gl_fuse.py")
    ice_pkg = Path(_ice_hits[0]).parent
    gl_pkg = Path(_gl_hits[0]).parent
    print(f"[FCLC-CELL] inputs ice_pkg={ice_pkg} gl_pkg={gl_pkg}", flush=True)
except Exception:
    traceback.print_exc()
    if not _fclc_rerun:
        raise
    ice_pkg = gl_pkg = None
    print("[FCLC-CELL] input discovery failed in scoring rerun; keeping submission.csv", flush=True)

if globals().get("FCLC_MODULE_OK") and ice_pkg is not None:
    try:
        _fclc_audit = run_phase_fclc(
            work_dir=Path("/kaggle/working"),
            sub_csv=sub_csv,
            ice_pkg=ice_pkg,
            gl_pkg=gl_pkg,
            budget_s=2400,
            grace_s=300,
        )
        print("[FCLC-CELL] audit", json.dumps(_fclc_audit, indent=1), flush=True)
    except Exception:
        traceback.print_exc()
        if not _fclc_rerun:
            raise
        print("[FCLC-CELL] FCLC failed in scoring rerun; keeping submission.csv", flush=True)

print("[FCLC-CELL] done", flush=True)
'''


def main() -> int:
    if not SOURCE_NB.is_file() or not SOURCE_META.is_file() or not OVERLAY.is_file():
        print(
            f"[build-fclc] missing source: nb={SOURCE_NB} meta={SOURCE_META} overlay={OVERLAY}",
            file=sys.stderr,
        )
        return 1

    nb = json.loads(SOURCE_NB.read_text(encoding="utf-8"))
    source_cells = len(nb["cells"])
    anchor = "run_phase_h17_an2("
    anchor_cells = [
        cell
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        and anchor in "".join(cell.get("source", []))
    ]
    if len(anchor_cells) != 1:
        print(
            f"[build-fclc] expected exactly one code cell containing {anchor!r}; "
            f"found {len(anchor_cells)}",
            file=sys.stderr,
        )
        return 1

    overlay_source = OVERLAY.read_bytes()
    overlay_digest = hashlib.sha256(overlay_source).hexdigest()
    nb["cells"].append(_make_cell(_module_cell(overlay_source)))
    nb["cells"].append(_make_cell(_entry_cell()))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    meta = json.loads(SOURCE_META.read_text(encoding="utf-8"))
    source_meta = json.loads(SOURCE_META.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = KERNEL_ID
    meta["title"] = KERNEL_TITLE
    meta["code_file"] = OUT_NB.name
    meta["is_private"] = True
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Validate the generated artifacts.
    built_nb = json.loads(OUT_NB.read_text(encoding="utf-8"))
    built_meta = json.loads(OUT_META.read_text(encoding="utf-8"))
    built_code = _code_source(built_nb)
    assert len(built_nb["cells"]) == source_cells + 2
    assert built_code.count(anchor) == 1
    assert "run_phase_fclc" in built_code
    assert overlay_digest in built_code
    assert built_meta["id"] == KERNEL_ID
    assert built_meta["title"] == KERNEL_TITLE
    assert built_meta["code_file"] == OUT_NB.name
    assert built_meta["docker_image"] == source_meta["docker_image"]
    assert built_meta["dataset_sources"] == source_meta["dataset_sources"]
    assert built_meta["competition_sources"] == source_meta["competition_sources"]

    print(
        f"BUILDER_OK cells={len(built_nb['cells'])} added=2 "
        f"kernel={KERNEL_ID} overlay_sha256={overlay_digest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
