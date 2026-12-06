"""Phoi hop 'truot' cua luat trainret theo dung dinh nghia danh tinh cua cuoc thi.

Khoa trong train.parquet la InChIKey14 tho. Metric cua cuoc thi chuan hoa
TAUTOMER roi moi cat 14 ky tu, nen hai dong cung chat co the mang hai khoa14
khac nhau.  Neu chi so chuoi tho thi luat bi cham diem thap hon thuc te.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=200_000)
def metric_key(smiles: str) -> str | None:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = rdMolStandardize.TautomerEnumerator().Canonicalize(molecule)
        except Exception:
            pass
        key = Chem.MolToInchiKey(molecule)
        return key[:14] if key else None
    except Exception:
        return None


def main() -> None:
    sim = pd.read_csv(ROOT / "artifacts/c3_trainret_sim.csv")
    truth = pd.read_csv(ROOT / "holdout/truth.csv")
    key_smiles = json.loads((ROOT / "artifacts/c3_trainret_store/key_smiles.json").read_text())
    frame = sim.merge(truth[["molecule_id", "group", "smiles"]], on=["molecule_id", "group"])
    frame = frame[frame.cos > 0]
    frame["truth_metric"] = [metric_key(s) for s in frame.smiles]
    frame["hit_smiles"] = [key_smiles.get(k, "") for k in frame.hit_key14]
    frame["hit_metric"] = [metric_key(s) if s else None for s in frame.hit_smiles]
    frame["hit_truth_metric"] = frame.truth_metric == frame.hit_metric
    frame.to_csv(ROOT / "artifacts/c3_trainret_sim_identity.csv", index=False)

    print(f"rows {len(frame)}  truth metric key missing {int(frame.truth_metric.isna().sum())}"
          f"  hit smiles missing {int((frame.hit_smiles == '').sum())}")
    for group in ("FULL", "PART", "ALL"):
        part = frame if group == "ALL" else frame[frame.group == group]
        for lo, hi in ((0.80, 0.90), (0.90, 0.97), (0.97, 1.01)):
            band = part[(part.cos >= lo) & (part.cos < hi)]
            if not len(band):
                continue
            raw = band.hit_is_truth.mean()
            met = band.hit_truth_metric.mean()
            print(f"  {group:4s} [{lo:.2f},{hi:.2f}) n={len(band):3d} "
                  f"precision rawKey={raw:.3f} metricKey={met:.3f}")
    flips = frame[(~frame.hit_is_truth) & frame.hit_truth_metric]
    print(f"\npheps lat nhan (truot theo khoa tho, dung theo metric): {len(flips)}")
    if len(flips):
        print(flips[["molecule_id", "group", "cos", "hit_key14", "truth_metric"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
