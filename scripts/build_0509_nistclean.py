"""Patch goodpjw2008's 0.509 Virtual NP + E180X 1.1 notebook with our verified 117-row NIST provenance filter in APEX."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    out_dir = Path("kaggle/submit-0509-nistclean")
    nb_path = out_dir / "enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb"
    meta_path = out_dir / "kernel-metadata.json"
    ref_nb_path = Path("kaggle/submit-0505-nistclean/enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ref_nb = json.loads(ref_nb_path.read_text(encoding="utf-8"))
    ref_apex_src = ref_nb["cells"][26]["source"]
    assert "NIST provenance exclusion" in "".join(ref_apex_src)

    # Replace APEX cell (Cell 17) with our verified NIST-clean APEX cell
    apex_idx = next(
        i for i, c in enumerate(nb["cells"])
        if "0.500 APEX OVERLAY" in "".join(c.get("source", []))
    )
    nb["cells"][apex_idx]["source"] = list(ref_apex_src)

    # Strip outputs & execution counts to keep well under 1 MiB
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None

    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook too large: {len(nb_bytes)} bytes"
    nb_path.write_bytes(nb_bytes)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("id_no", None)
    meta["id"] = "nguynhucng/casmi26-0509-nistclean"
    meta["title"] = "CASMI26 0509 NISTclean"
    meta["code_file"] = nb_path.name
    meta["is_private"] = True
    meta["enable_gpu"] = True
    meta["enable_internet"] = False
    meta["machine_shape"] = "NvidiaTeslaT4"
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    print(f"[build_0509_nistclean] {nb_path} ({len(nb_bytes):,} bytes < 1 MiB) | patched APEX cell {apex_idx}")


if __name__ == "__main__":
    main()
