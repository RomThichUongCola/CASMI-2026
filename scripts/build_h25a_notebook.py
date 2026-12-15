"""Build H25a: Verified 0.535 (cosmorin UNLOCK W=3.0) + neon17_12arch_fdb (+0.001 R2-25 KEEP1)
+ 5-Family Physics-Heavy (w=0.35, proven by H23f=0.533) R2-25 KEEP1
  (GLACIER-ft + ICEBERG-ft + FIORA-5f + Pos-GLACIER timsTOF-native + Neg-GLACIER)
+ All-10-Adduct H21b FPNet@100 Rank-2 Rescue (STRICT r1_moved == 0 on top of 0.535!).
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import lzma
from pathlib import Path

BASE_535_NB = Path(
    "/home/nguyenhuucong/.gemini/antigravity-cli/brain/"
    "2479bb06-4bd3-4bf8-9cd6-30189077951b/scratch/public_nbs/"
    "cosmorin535/how-to-reach-0-535-in-casmi26-w3-rule-full-code.ipynb"
)
BASE_535_META = BASE_535_NB.parent / "kernel-metadata.json"

BASE_532_NB = Path(
    "/home/nguyenhuucong/.gemini/antigravity-cli/brain/"
    "2479bb06-4bd3-4bf8-9cd6-30189077951b/scratch/public_nbs/"
    "cosmorin532/how-to-reach-silver-casmi26-0-532-reproduction.ipynb"
)

EXTRA_DATASETS_H25A = [
    "cosmorin/casmi26-neon-3neural-scorers",
    "ahmedberatozer/casmi26-fiora-os-v1",
    "nguynhucng/casmi26-fiora-h20-5fold",
    "nguynhucng/casmi26-h2-posiso-runtime",
    "nguynhucng/casmi26-neg-glacier-v1-ckpt",
    "nguynhucng/casmi26-neg-glacier-v2-ext-ckpt",
    "nguynhucng/casmi26-neg-glacier-v3-entropy-ckpt",
    "nguynhucng/casmi26-neg-glacier-v4-physfix-ckpt",
    "nguynhucng/casmi26-pos-glacier-v2-contrastive-ckpt",
    "nguynhucng/casmi26-pos-glacier-v3-ext-ckpt",
    "ahmedberatozer/casmi26-pubchem-tier",
]

# Reuse H24a's proven 5-family scorer & All-10-Adduct FPNet@100 rescue,
# locked strictly to r1_moved == 0 on top of 0.535 W3 + neon17, with w_r2 = 0.35 (proven by H23f=0.533!).
from build_h24a_notebook import H24A_CELL  # noqa: E402

H25A_CELL = (
    H24A_CELL.replace(
        "# ===== PHASE H24a (on 0.532): 7-Model Cross-Paradigm Consensus + Pos-GLACIER (timsTOF-native) + All-10-Adduct Rescue =====",
        "# ===== PHASE H25a (on 0.535 W3 + neon17): 5-Family Physics-Heavy (w=0.35) R2-25 KEEP1 + All-10-Adduct H21b Rank-2 Rescue (r1_moved==0) =====",
    )
    .replace("H24A_CAP_POS_SWAP = 18", "H24A_CAP_POS_SWAP = 0")
    .replace("H24A_CAP_R1_RESCUE = 3", "H24A_CAP_R1_RESCUE = 0")
    .replace("H24A_R2_W = 0.25", "H24A_R2_W = 0.35")
    .replace(
        "            assert len(res) <= 25",
        "            assert res[0] == top[0] and len(res) <= 25, f'KEEP1 violated on {mid}'",
    )
    .replace("[H24a", "[H25a")
    .replace("h24a_", "h25a_")
    .replace("submission_h24a.tmp.csv", "submission_h25a.tmp.csv")
)


H25B_CELL = (
    H24A_CELL.replace(
        "# ===== PHASE H24a (on 0.532): 7-Model Cross-Paradigm Consensus + Pos-GLACIER (timsTOF-native) + All-10-Adduct Rescue =====",
        "# ===== PHASE H25b (on 0.535 W3 + neon17): 5-Family Physics-Heavy (w=0.35) + H23f Proven Strict Pos Swap (d=0.12/0.08/0.08, cap=20) + H21b Rank-2 Rescue =====",
    )
    .replace("H24A_CAP_POS_SWAP = 18", "H24A_CAP_POS_SWAP = 20")
    .replace("H24A_CAP_R1_RESCUE = 3", "H24A_CAP_R1_RESCUE = 0")
    .replace("H24A_R2_W = 0.25", "H24A_R2_W = 0.35")
    .replace(
        "t1 = (f0 < 0.30 and g0 < 0.55 and dfi >= 0.10 and dgl >= 0.05 and dic >= 0.05)",
        "t1 = (f0 < 0.35 and g0 < 0.60 and dfi >= 0.12 and dgl >= 0.08 and dic >= 0.08)",
    )
    .replace(
        "t2 = (f0 < 0.45 and g0 < 0.70 and dfi >= 0.08 and dgl >= 0.04 and dic >= 0.04 and pg_ok and jn_votes >= 3)",
        "t2 = False",
    )
    .replace("[H24a", "[H25b")
    .replace("h24a_", "h25b_")
    .replace("submission_h24a.tmp.csv", "submission_h25b.tmp.csv")
)


def make_compressed_cell(src: str, tag: str) -> dict:
    raw = src.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    blob = base64.b85encode(lzma.compress(raw, preset=9)).decode("ascii")
    wrapper = (
        f"# Losslessly compressed {tag} cell (lzma+b85+sha256) to fit Kaggle's 1 MB notebook limit.\n"
        f"import base64 as _{tag}_b64, hashlib as _{tag}_hl, lzma as _{tag}_lz\n"
        f"_{tag}_src = _{tag}_lz.decompress(_{tag}_b64.b85decode({blob!r}))\n"
        f"assert _{tag}_hl.sha256(_{tag}_src).hexdigest() == {digest!r}\n"
        f"exec(compile(_{tag}_src.decode('utf-8'), '<{tag}_cell>', 'exec'), globals())\n"
    )
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": wrapper.splitlines(keepends=True),
    }


def build_h25(out_dir: Path, slug: str, title: str, cell_src: str, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb535 = json.loads(BASE_535_NB.read_text())
    assert len(nb535["cells"]) == 44, f"Expected 44 cells in 0.535 base, got {len(nb535['cells'])}"

    nb532 = json.loads(BASE_532_NB.read_text())
    neon17_src = "".join(nb532["cells"][41]["source"])
    assert "NEON17_ON = True" in neon17_src, "neon17 cell mismatch!"

    nb535["cells"].insert(43, make_compressed_cell(neon17_src, "n17"))
    nb535["cells"].insert(44, make_compressed_cell(cell_src, tag))
    for c in nb535["cells"]:
        if "outputs" in c:
            c["outputs"] = []
        if "execution_count" in c:
            c["execution_count"] = None

    nb_p = out_dir / "notebook.ipynb"
    nb_p.write_text(json.dumps(nb535, separators=(",", ":")))

    meta = copy.deepcopy(json.loads(BASE_535_META.read_text()))
    meta.pop("id_no", None)
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = "notebook.ipynb"
    meta["is_private"] = True
    ds = list(meta["dataset_sources"])
    for d in EXTRA_DATASETS_H25A:
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    meta["competition_sources"] = ["enveda-CASMI26-molecule-id-mass-spectra"]
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built {out_dir}: {len(nb535['cells'])} cells, {len(ds)} datasets, {nb_p.stat().st_size:,} bytes")


def main() -> None:
    build_h25(
        Path("kaggle/phase-h25a-0535-w3-neon17-p2"),
        "nguynhucng/casmi26-h25a-0535-w3-neon17-p2",
        "Casmi26 H25a 0535 W3 Neon17 P2",
        H25A_CELL,
        "h25a",
    )
    build_h25(
        Path("kaggle/phase-h25b-0535-w3-neon17-h23f"),
        "nguynhucng/casmi26-h25b-0535-w3-neon17-h23f",
        "Casmi26 H25b 0535 W3 Neon17 H23f",
        H25B_CELL,
        "h25b",
    )


if __name__ == "__main__":
    main()
