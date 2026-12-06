"""Funnel audit trên 42 ca C2 miss: PubChem tier 105.9M mass-window recall.

Bước A của kế hoạch brain-c2. Trả lời 3 câu:
  (i)  Formula top-3 giữ bao nhiêu /42 (đã chấm riêng: 42/42)
  (ii) Phân vị documentation prior (pc_lsid + pc_lpmid) của đáp án trong window
  (iii) Recall@16 / @50 của 3 phương án sàng: doc-only, FP-tanimoto (sau), hybrid

Chưa có fingerprint ở bước này: doc-only dùng pc_lsid+pc_lpmid; spectral sàng
bằng Morgan FP tính tại chỗ cho cả truth và top-N window (RDKit, chậm nhưng
chỉ 42 queries × vài nghìn cands).

Inputs:
  /tmp/k522/ppr/casmi26-pubchem-tier/pc_mass.npy   (105,875,489, sorted)
  /tmp/k522/ppr/pc_ik14.npy                        (align row-by-row)
  pc_lsid/pc_lpmid nếu có (mmap float16)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/var/home/nguyenhuucong/ExtendStorage/PycharmProjects/CASMI-2026")
sys.path.insert(0, str(ROOT / "src"))

PPR = Path("/tmp/k522/ppr")
VAL = ROOT / "artifacts/offline_pipeline_val_50_25_25_clean"


def load_truth_and_misses():
    from rdkit import Chem
    from rdkit.Chem import inchi

    gt = pd.read_parquet(VAL / "ground_truth.parquet")
    c2 = gt[gt.class_label == "C2"].set_index("molecule_id")
    sub = pd.read_csv(
        VAL / "stage_cache_0512/submission.csv", dtype=str, keep_default_na=False
    ).set_index("molecule_id")

    def ik14(smi):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        k = inchi.MolToInchiKey(m)
        return k[:14] if k else None

    rows = []
    for mid in c2.index:
        keys = [ik14(s) for s in sub.loc[mid, "smiles"].split(";")]
        truth_key = str(c2.loc[mid, "inchikey14"])[:14]
        rows.append(
            {
                "molecule_id": mid,
                "hit": truth_key in keys,
                "truth_rank": (keys.index(truth_key) + 1)
                if truth_key in keys
                else None,
                "truth_key": truth_key,
                "truth_formula": str(c2.loc[mid, "formula"]).strip(),
                "truth_smiles": str(c2.loc[mid, "smiles"]),
                "truth_mass": float(c2.loc[mid, "exact_mass"]),
            }
        )
    return pd.DataFrame(rows)


def neutral_mass_of(mid, test):
    from casmi.chem import neutral_mass

    rows = test[test.molecule_id == mid]
    nms = []
    for r in rows.itertuples():
        try:
            nms.append(neutral_mass(float(r.precursor_mz), str(r.adduct)))
        except Exception:
            pass
    if not nms:
        return None
    # median adduct-corrected neutral mass (cùng chuẩn của VISIBLE_WINDOW_COVERAGE)
    return float(np.median(nms))


def main():
    out = {}
    truth = load_truth_and_misses()
    miss = truth[~truth.hit]
    print(f"misses: {len(miss)}", flush=True)

    mass = np.load(PPR / "casmi26-pubchem-tier/pc_mass.npy", mmap_mode="r")
    ik14 = np.load(PPR / "pc_ik14.npy", mmap_mode="r")
    print(f"tier rows: {len(mass):,}  ik14: {len(ik14):,}", flush=True)

    # documentation prior (float16 logs); optional
    lsid = lpmid = None
    try:
        lsid = np.load(PPR / "pc_lsid.npy", mmap_mode="r")
        lpmid = np.load(PPR / "pc_lpmid.npy", mmap_mode="r")
        print("doc prior loaded", flush=True)
    except FileNotFoundError:
        print("doc prior not present — skipping (ii)", flush=True)

    test = pd.read_parquet(VAL / "test.parquet")
    mols = test.drop_duplicates("molecule_id", keep="first")

    recs = []
    for r in miss.itertuples():
        nm = neutral_mass_of(r.molecule_id, test)
        if nm is None:
            recs.append({"molecule_id": r.molecule_id, "nm": None})
            continue
        lo = np.searchsorted(mass, nm * (1 - 10e-6), side="left")
        hi = np.searchsorted(mass, nm * (1 + 10e-6), side="right")
        win = int(hi - lo)
        # truth key có trong window không?
        wkeys = np.asarray(ik14[lo:hi])
        truth_in_window = bool((wkeys == r.truth_key).any())
        truth_pos = (
            int(np.where(wkeys == r.truth_key)[0][0]) if truth_in_window else None
        )
        # formula-gate trên window: exact formula cần khớp — dùng truth formula (oracle cho bước A)
        rec = {
            "molecule_id": r.molecule_id,
            "nm": nm,
            "window_rows": win,
            "truth_in_window_10ppm": truth_in_window,
            "truth_row": truth_pos,
        }
        if truth_pos is not None and lsid is not None:
            # percentile của doc prior của truth trong window
            w_doc = np.asarray(lsid[lo:hi], dtype=np.float32) + np.asarray(
                lpmid[lo:hi], dtype=np.float32
            )
            t_doc = float(w_doc[truth_pos])
            rec["truth_doc"] = t_doc
            rec["truth_doc_pct"] = float((w_doc < t_doc).mean() * 100)
        recs.append(rec)
        print(
            f"{r.molecule_id}: nm={nm:.4f} win={win} in_win={truth_in_window}",
            flush=True,
        )

    df = pd.DataFrame(recs)
    out["n_miss"] = len(df)
    out["truth_in_window"] = int(df.truth_in_window_10ppm.sum())
    out["median_window_rows"] = float(df.window_rows.median())
    if "truth_doc_pct" in df.columns:
        d = df[df.truth_doc_pct.notna()]
        out["doc_pct_median"] = float(d.truth_doc_pct.median())
        out["doc_pct_best_documented_66"] = float(
            (d.truth_doc_pct >= 99.9).mean() * 100
        )
    print(json.dumps(out, indent=1))
    (PPR / "funnel_audit.json").write_text(json.dumps(out, indent=1))
    df.to_csv(PPR / "funnel_audit_rows.csv", index=False)


if __name__ == "__main__":
    main()
