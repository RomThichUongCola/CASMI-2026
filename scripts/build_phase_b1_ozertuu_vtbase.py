"""Build Phase B Arm 1: Ozertuu (0.506 NIST-clean + E180X 1.1) + Exact 0.509 Original VT (NO NPF, NO SGN-v2)."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    oz_nb = json.loads(Path("kaggle/submit-t2-ozertuu-sgnv2/0-509-casmi26-dual-neural-physical-isomer.ipynb").read_text(encoding="utf-8"))
    oz_meta = json.loads(Path("kaggle/submit-t2-ozertuu-sgnv2/kernel-metadata.json").read_text(encoding="utf-8"))
    orig_nb = json.loads(Path("kaggle/submit-0509-nistclean/enveda-casmi-virtual-np-e180x-1-1-lb-0-509.ipynb").read_text(encoding="utf-8"))

    # 1. Remove NPF cell
    cells = [c for c in oz_nb["cells"] if not ("np_pathway" in "".join(c.get("source", [])) and "npf_run(" in "".join(c.get("source", [])))]
    assert not any("np_pathway" in "".join(c.get("source", [])) for c in cells), "NPF not removed"

    # 2. Restore exact 0.509 original VT cell
    orig_vt_src = "".join(next(c for c in orig_nb["cells"] if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))["source"])
    assert "'c1': 1.5" in orig_vt_src and "vt_sgn_v2" not in orig_vt_src
    vt_idx = next(i for i, c in enumerate(cells) if "VIRTUAL NATURAL-PRODUCT TIER" in "".join(c.get("source", [])))
    cells[vt_idx]["source"] = [line + "\n" for line in orig_vt_src.splitlines()]
    cells[vt_idx]["source"][-1] = cells[vt_idx]["source"][-1].rstrip("\n")

    for i, c in enumerate(cells):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            compile("".join(c["source"]), f"b1_cell_{i}", "exec")

    oz_nb["cells"] = cells
    out_dir = Path("kaggle/submit-b1-ozertuu-vtbase")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / "casmi26-b1-ozertuu-vtbase.ipynb"
    nb_bytes = json.dumps(oz_nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook too large: {len(nb_bytes):,} bytes"
    out_nb.write_bytes(nb_bytes)

    oz_meta.pop("id_no", None)
    oz_meta["id"] = "nguynhucng/casmi26-b1-ozertuu-vtbase"
    oz_meta["title"] = "CASMI26 B1 Ozertuu VTBase"
    oz_meta["code_file"] = out_nb.name
    oz_meta["is_private"] = True
    oz_meta["enable_gpu"] = True
    oz_meta["enable_internet"] = False
    oz_meta["machine_shape"] = "NvidiaTeslaT4"
    oz_meta["dataset_sources"] = [d for d in oz_meta["dataset_sources"] if d != "nguynhucng/casmi26-specgraphnet-v2"]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(oz_meta, indent=1) + "\n", encoding="utf-8")
    print(f"[b1] {out_nb} ({len(nb_bytes):,} B < 1 MiB) | cells={len(cells)} | NO NPF | NO SGN-v2")


if __name__ == "__main__":
    main()
