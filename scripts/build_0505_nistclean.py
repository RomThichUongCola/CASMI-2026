"""Build kaggle/submit-0505-nistclean from goodpjw2008's 0.505 public notebook.

Applies a single surgical, index-preserving NIST provenance filter in Cell 26
(_apex_extlib_overlay) to drop the 117 GNPS-NIST14-MATCHES rows from
taeyangg4/casmi26-extlib-gnps-full without resetting meta_df.index (which
indexes into memory-mapped mz_all / in_all arrays).

Usage:
    .venv/bin/python scripts/build_0505_nistclean.py [--skip-pull] [--push]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_REF = "goodpjw2008/enveda-casmi-stack-npx-e180x-1-1-lb-0-505"
SRC_NB = "enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"
PULL_DIR = ROOT / "artifacts/goodpjw_0505_public"
OUT_DIR = ROOT / "kaggle/submit-0505-nistclean"
NEW_ID = "nguynhucng/casmi26-0505-nistclean-v1"
NEW_TITLE = "CASMI26 0505 nistclean v1"
FORBIDDEN_DATASET = "alexchilton/rdkit-2025-3-6-cp313"

ANCHOR = (
    "            # Filter non-empty masses if available\n"
    "            if mass_df is not None and 'exact_mass' in mass_df.columns:\n"
    "                meta_df['exact_mass'] = mass_df['exact_mass'].values\n"
    "                meta_df = meta_df[meta_df['exact_mass'].notna() & (meta_df['exact_mass'] > 0)].copy()\n"
    "\n"
    "            for idx, row in meta_df.iterrows():"
)

REPLACEMENT = (
    "            # Filter non-empty masses if available\n"
    "            if mass_df is not None and 'exact_mass' in mass_df.columns:\n"
    "                meta_df['exact_mass'] = mass_df['exact_mass'].values\n"
    "                meta_df = meta_df[meta_df['exact_mass'].notna() & (meta_df['exact_mass'] > 0)].copy()\n"
    "\n"
    "            # NIST provenance exclusion (host discussion 750330): preserve original index for mz_all/in_all alignment\n"
    "            _nist_mask = pd.Series(False, index=meta_df.index)\n"
    "            for _col in meta_df.columns:\n"
    "                if meta_df[_col].dtype == object or pd.api.types.is_string_dtype(meta_df[_col]):\n"
    "                    if _col not in ('normalized_smiles', 'smiles', 'inchikey', 'inchikey14'):\n"
    "                        _nist_mask |= meta_df[_col].astype(str).str.contains('nist', case=False, na=False)\n"
    "            _n_nist = int(_nist_mask.sum())\n"
    "            if _n_nist:\n"
    "                meta_df = meta_df.loc[~_nist_mask].copy()\n"
    "            print(f'[apex-extlib] NIST provenance filter: dropped {_n_nist} rows, kept {len(meta_df)} (index aligned).')\n"
    "\n"
    "            for idx, row in meta_df.iterrows():"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    return sha256_bytes(path.read_bytes())


def patch_notebook(nb: dict) -> tuple[dict, int]:
    """Return (patched_nb, patched_cell_idx), asserting single-match anchor and syntax validity."""
    cells = nb["cells"]
    total_matches = sum("".join(c.get("source", [])).count(ANCHOR) for c in cells)
    assert total_matches == 1, f"Expected anchor to match exactly once across notebook, got {total_matches}"

    patched_idx = -1
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        if ANCHOR in src:
            assert "def _apex_extlib_overlay" in src, f"Anchor found in unexpected cell {i}"
            new_src = src.replace(ANCHOR, REPLACEMENT, 1)
            ast.parse(new_src)
            c["source"] = new_src.splitlines(keepends=True)
            patched_idx = i
            break
    assert patched_idx >= 0
    return nb, patched_idx


def build(skip_pull: bool = False) -> pathlib.Path:
    PULL_DIR.mkdir(parents=True, exist_ok=True)
    if not skip_pull:
        subprocess.run(
            ["kaggle", "kernels", "pull", SRC_REF, "-p", str(PULL_DIR), "-m"],
            check=True,
            capture_output=True,
        )

    src_nb_path = PULL_DIR / SRC_NB
    src_md_path = PULL_DIR / "kernel-metadata.json"
    assert src_nb_path.is_file(), f"Missing {src_nb_path}"
    assert src_md_path.is_file(), f"Missing {src_md_path}"

    src_sha = sha256_file(src_nb_path)
    nb_orig = json.loads(src_nb_path.read_text())
    nb_patched, patched_idx = patch_notebook(json.loads(src_nb_path.read_text()))

    # Verify every other cell is byte-for-byte identical
    assert len(nb_orig["cells"]) == len(nb_patched["cells"])
    for i, (c0, c1) in enumerate(zip(nb_orig["cells"], nb_patched["cells"])):
        if i != patched_idx:
            assert c0 == c1, f"Cell {i} changed unexpectedly"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_nb_path = OUT_DIR / SRC_NB
    out_nb_path.write_text(json.dumps(nb_patched, indent=1, ensure_ascii=False) + "\n")
    out_sha = sha256_file(out_nb_path)

    md = json.loads(src_md_path.read_text())
    assert md["code_file"] == SRC_NB, md["code_file"]
    md.pop("id_no", None)
    md["id"] = NEW_ID
    md["title"] = NEW_TITLE
    md["is_private"] = True
    assert md["title"].lower().replace(" ", "-") == NEW_ID.split("/")[1], md["title"]
    assert md.get("enable_gpu") is True, md.get("enable_gpu")
    assert md.get("enable_internet") is False, md.get("enable_internet")
    ds_list = md.get("dataset_sources", [])
    assert FORBIDDEN_DATASET not in ds_list, f"Forbidden dataset {FORBIDDEN_DATASET} attached"
    assert len(ds_list) == 11, f"Expected 11 dataset_sources, got {len(ds_list)}"
    assert md.get("kernel_sources") == ["popwenman/casmi26-scorer-train-v80"], md.get("kernel_sources")

    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(md, indent=1) + "\n")
    (OUT_DIR / "PROVENANCE.md").write_text(
        f"# Provenance\n\n"
        f"NIST-clean copy of `{SRC_REF}` (public LB 0.505).\n\n"
        f"- source notebook sha256: `{src_sha}`\n"
        f"- patched notebook sha256: `{out_sha}`\n"
        f"- patched cell index: `{patched_idx}` (`_apex_extlib_overlay`)\n"
        f"- change: index-preserving NIST provenance exclusion on `meta_df` before `mz_all[idx]`/`in_all[idx]` lookup\n"
        f"- id: `{NEW_ID}`, title: `{NEW_TITLE}`, is_private: `True`\n"
        f"- datasets ({len(ds_list)}): {', '.join(ds_list)}\n"
        f"- kernel_sources: {', '.join(md['kernel_sources'])}\n"
    )
    print(f"[0505-nistclean] built {OUT_DIR}")
    print(f"[0505-nistclean] source sha256={src_sha[:16]}... patched sha256={out_sha[:16]}... (cell {patched_idx})")
    return OUT_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pull", action="store_true")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    build(skip_pull=args.skip_pull)
    if args.push:
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(OUT_DIR)], capture_output=True, text=True)
        sys.stdout.write(r.stdout[-2000:])
        sys.stderr.write(r.stderr[-2000:])
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
