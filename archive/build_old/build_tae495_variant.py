"""Dung kaggle/submit-tae495: BAN SAO NGUYEN VAN notebook 0.495 cua taeyangg4.

Vi sao ban sao nguyen van thay vi mot bien the:
  - Nen cua ta 0.492; day la dinh cong khai 0.495 va alexchilton da tai lap 0.495
    tren TAI KHOAN KHAC (ref 58517542) => khong phu thuoc tai khoan.
  - Ca 11 dataset cua notebook deu la dataset cong khai MOT phien ban, nen khong
    vuong luat "non-versioned datasets" da chan 58518967. Khong can mirror.
  - Chen them bat ky lop nao cua ta vao mot notebook nguoi khac la dung lai dung
    sai lam cua submit-hel494-n1c-mirror (0.408).

Chi doi DUY NHAT truong `id` (chu so huu) — moi thu khac giu nguyen byte.

Chay: .venv/bin/python scripts/build_tae495_variant.py [--push]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_REF = "taeyangg4/casmi26-lb-0-495-network-fr-p5-tail"
SRC_NB = "casmi26-lb-0-495-network-fr-p5-tail.ipynb"
OUT = ROOT / "kaggle/submit-tae495"
NEW_ID = "nguynhucng/casmi26-tae495-v1"


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    pull = ROOT / "artifacts/tae495_public"
    pull.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "pull", SRC_REF, "-p", str(pull), "-m"],
                   check=True, capture_output=True)

    src_nb = pull / SRC_NB
    src_md = pull / "kernel-metadata.json"
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_nb, OUT / SRC_NB)

    md = json.loads(src_md.read_text())
    assert md["code_file"] == SRC_NB, md["code_file"]
    assert md["id"] == SRC_REF, md["id"]
    src_sha = sha(src_nb)
    md.pop("id_no", None)   # id_no la cua TAC GIA GOC; giu lai => 403 SaveKernel
    md["id"] = NEW_ID
    # Kaggle doi slug(title) == phan sau dau "/" cua id; tieu de goc chua "0.495"
    # nen slug se thanh casmi26-lb-0-495-... => 403 "title does not resolve to the specified id".
    md["title"] = "CASMI26 tae495 v1"
    assert md["title"].lower().replace(" ", "-") == NEW_ID.split("/")[1], md["title"]
    (OUT / "kernel-metadata.json").write_text(json.dumps(md, indent=1) + "\n")

    # ghi nguon goc de tai lap
    (OUT / "PROVENANCE.md").write_text(
        f"# Provenance\n\n"
        f"Verbatim copy of `{SRC_REF}` (LB 0.495).\n\n"
        f"- source notebook sha256: `{src_sha}`\n"
        f"- local notebook sha256:  `{sha(OUT / SRC_NB)}`\n"
        f"- only `id` and `title` changed, to `{NEW_ID}` (Kaggle needs slug(title) == id suffix)\n"
        f"- datasets (unchanged): {', '.join(md['dataset_sources'])}\n"
        f"- kernel_sources (unchanged): {', '.join(md['kernel_sources'])}\n"
    )
    assert sha(OUT / SRC_NB) == src_sha, "notebook bytes changed - must be verbatim"
    print(f"[tae495] built {OUT}")
    print(f"[tae495] notebook sha256 {src_sha}")
    print(f"[tae495] datasets {len(md['dataset_sources'])}  kernel_sources {len(md['kernel_sources'])}")

    if a.push:
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(OUT)],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout[-2000:])
        sys.stderr.write(r.stderr[-2000:])
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
