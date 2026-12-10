#!/usr/bin/env python3
"""Build a 2-minute Kaggle Interactive GPU smoke notebook for H21b, collecting all logs into the last cell."""
import ast
import json
from pathlib import Path

CELL0_WRAPPER = r'''# ===== 2-MIN H21b STANDALONE SMOKE TEST (runs Pre-Flight + H21b on 6 Pos/Neg mols, captures ALL logs) =====
import contextlib, io, json, os, sys, time, traceback
from pathlib import Path

_LOG_BUF = io.StringIO()
class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)
    def flush(self):
        for st in self.streams:
            st.flush()

_tee_out = _Tee(sys.stdout, _LOG_BUF)
_tee_err = _Tee(sys.stderr, _LOG_BUF)
_t_all = time.time()

with contextlib.redirect_stdout(_tee_out), contextlib.redirect_stderr(_tee_err):
    try:
        print("=== [1/3] PRE-FLIGHT ===", flush=True)
        exec(compile(PREFLIGHT_SRC, "preflight", "exec"), globals())

        print("\n=== [2/3] MOCK INPUTS (6 Pos/Neg mols from test.parquet) ===", flush=True)
        import glob, pandas as pd
        test_hits = sorted(glob.glob("/kaggle/input/**/test.parquet", recursive=True), key=lambda p: (len(p), p))
        _t = pd.read_parquet(test_hits[0])
        _pos_mids, _neg_mids = [], []
        for mid, g in _t.groupby("molecule_id", sort=False):
            ads = [str(a) for a in g["adduct"]]
            if any(a.endswith("-") for a in ads) and len(_neg_mids) < 3:
                _neg_mids.append(str(mid))
            elif any(a.endswith("+") for a in ads) and len(_pos_mids) < 3:
                _pos_mids.append(str(mid))
            if len(_pos_mids) >= 3 and len(_neg_mids) >= 3:
                break
        _mids = _pos_mids + _neg_mids
        _dummy = "O=C(O)c1ccccc1;CC(=O)Oc1ccccc1C(=O)O;c1ccc(cc1)C(=O)O;COc1ccccc1C(=O)O;Oc1ccccc1C(=O)O"
        pd.DataFrame([{"molecule_id": m, "smiles": _dummy} for m in _mids]).to_csv("/kaggle/working/submission.csv", index=False)
        pd.DataFrame([{"molecule_id": m, "library_max": 0.0} for m in _mids]).to_parquet("/kaggle/working/frozen_candidate_evidence.parquet", index=False)
        IS_RERUN = True  # force real execution path (not dryrun) on our 6 mock mols!
        print(f"[MOCK] pos={_pos_mids} neg={_neg_mids}", flush=True)

        print("\n=== [3/3] H21b EXECUTION ===", flush=True)
        import subprocess as _subp_mod
        _orig_sp_run = _subp_mod.run
        def _cap_run(*a, **k):
            if "capture_output" not in k and "stdout" not in k:
                r = _orig_sp_run(*a, capture_output=True, text=True, **k)
                if r.stdout: print(r.stdout, end="", flush=True)
                if r.stderr: print(r.stderr, end="", flush=True)
                return r
            return _orig_sp_run(*a, **k)
        _subp_mod.run = _cap_run
        try:
            exec(compile(H21B_SRC, "h21b", "exec"), globals())
        finally:
            _subp_mod.run = _orig_sp_run
        print(f"\n=== ALL PASSED IN {time.time()-_t_all:.1f}s ===", flush=True)
    except Exception as _e:
        print(f"\n=== FAILED: {_e} ===", flush=True)
        traceback.print_exc()

Path("/kaggle/working/smoke_full.log").write_text(_LOG_BUF.getvalue())
'''

CELL1_SUMMARY = r'''# ===== LAST CELL: Copy everything printed below in ONE click =====
from pathlib import Path
print("==================== COPY ALL LOGS BELOW ====================")
print(Path("/kaggle/working/smoke_full.log").read_text())
print("==================== END OF LOGS ====================")
'''


def main():
    out_dir = Path("kaggle/smoke-h21b-2min")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_h21b = json.load(open("kaggle/phase-h21b-0531-clean/notebook.ipynb"))
    pf_src = "".join(nb_h21b["cells"][4]["source"])
    h21b_src = "".join(nb_h21b["cells"][-2]["source"])

    c0_src = f"PREFLIGHT_SRC = {pf_src!r}\nH21B_SRC = {h21b_src!r}\n\n" + CELL0_WRAPPER
    ast.parse(c0_src)
    ast.parse(CELL1_SUMMARY)

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c0_src.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL1_SUMMARY.splitlines(keepends=True)},
        ],
        "metadata": nb_h21b.get("metadata", {}),
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    json.dump(nb, open(out_dir / "notebook.ipynb", "w"), indent=1)

    meta = json.load(open("kaggle/phase-h21b-0531-clean/kernel-metadata.json"))
    meta["id"] = "nguynhucng/casmi26-smoke-h21b-2min"
    meta["title"] = "Casmi26 Smoke H21b 2min"
    meta["kernel_sources"] = []
    json.dump(meta, open(out_dir / "kernel-metadata.json", "w"), indent=1)
    print("Built kaggle/smoke-h21b-2min cleanly!")


if __name__ == "__main__":
    main()
