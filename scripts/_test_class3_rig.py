"""Test khói của rig Class-3 trên fixture tổng hợp (không cần dữ liệu cuộc thi)."""
import os
import sys
import shutil
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("CASMI_CODE", "/tmp/v4code_test"))          # casmi package v4b
sys.path.insert(0, HERE)

from casmi import chem  # noqa: E402


def build_fixture(root):
    os.makedirs(root, exist_ok=True)
    smis = ["OCc1ccccc1", "Cc1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "C1CCCCC1"]
    recs = []
    for s in smis:
        p = chem.mol_props(s)
        assert p is not None, s
        recs.append(dict(smiles=s, formula=p[0], mass=p[1], n_heavy=p[2],
                         key=chem.score_key(s), raw_fp=chem.raw_fingerprint(s)))
    df = pd.DataFrame([{k: r[k] for k in ("smiles", "formula", "mass", "n_heavy", "key")} for r in recs])
    df["sid"] = np.arange(len(df))
    df["inchikey14"] = df.key
    df.to_parquet(os.path.join(root, "train_structs.parquet"), index=False)

    bits = np.arange(chem.FP_RAW_BITS)
    raw = np.stack([r["raw_fp"] for r in recs]).astype(np.uint8)
    np.save(os.path.join(root, "fp_bits.npy"), bits)
    np.save(os.path.join(root, "pool_fp.npy"), np.packbits(raw, axis=1))

    order = np.argsort(df.mass.values)
    pm = df.iloc[order].reset_index(drop=True)
    pool_meta = pd.DataFrame(dict(mass=pm.mass.values, key=pm.key.values, smiles=pm.smiles.values,
                                  formula=pm.formula.values, n_heavy=pm.n_heavy.values,
                                  src=np.zeros(len(pm), np.int8), train_sid=pm.sid.values))
    pool_meta.to_parquet(os.path.join(root, "pool_meta.parquet"), index=False)
    np.save(os.path.join(root, "train_fp_sel.npy"), np.packbits(raw, axis=1))

    # phổ tổng hợp: truth và parent có đỉnh giống nhau
    mz0 = np.array([50.0, 77.0, 91.0, 105.0, 120.0], np.float32)
    its = np.array([0.2, 0.5, 1.0, 0.3, 0.1], np.float32)
    meta, offs, mzs, its_all = [], [0], [], []
    for i, r in df.iterrows():
        for _ in range(3):
            meta.append(dict(sid=i, lib=0, mode=1, instr=0, adduct_ix=chem.adduct_index("[M+H]+"),
                             precursor_mz=float(r.mass) + 1.00728, n_clean=len(mz0),
                             nm=float(r.mass), ce_mean=25.0, ce_min=25.0, ce_max=25.0, ce_n=1,
                             base_peak_intensity=1.0, num_peaks=len(mz0), precursor_error_ppm=1.0))
            mzs.append(mz0.copy()); its_all.append(its)
            offs.append(offs[-1] + len(mz0))
    pd.DataFrame(meta).to_parquet(os.path.join(root, "spec_meta.parquet"), index=False)
    np.save(os.path.join(root, "spec_off.npy"), np.asarray(offs, np.int64))
    np.save(os.path.join(root, "spec_mz.npy"), np.concatenate(mzs).astype(np.float32))
    np.save(os.path.join(root, "spec_it.npy"), np.concatenate(its_all).astype(np.float32))
    print("fixture tai", root)


if __name__ == "__main__":
    root = os.path.join(tempfile.gettempdir(), "rig_fixture")
    shutil.rmtree(root, ignore_errors=True)
    build_fixture(root)
    import importlib
    rig = importlib.import_module("class3_rig")
    df = rig.run(None, root, os.path.join(root, "out"), n_mol=1, m_list=[0, 1],
                 k_list=[6, 6], cap_list=[150, 150], ppm_win=10.0,
                 mass_lo=107.9, mass_hi=108.2)
    print(df.to_string(index=False))
    assert df.hit.any(), "fixture phai sinh lai duoc dap an"
    print("SMOKE OK")
