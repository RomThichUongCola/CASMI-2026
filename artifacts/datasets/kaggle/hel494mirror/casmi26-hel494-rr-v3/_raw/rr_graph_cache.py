"""Molecular-graph cache of the candidate pool for the same-formula reranker (built once, in the RDKit venv).

For every pool structure (work/pool_meta.parquet, pid order) the largest connected component as arrays:
  atoms  (uint8, 7 codes): element class, heavy degree, total H, formal charge + 1, aromatic, in ring, hybridisation
  amass  (float64): atom mass incl. attached hydrogens (most common isotopes) -> fragment masses
  edges  (int32, 2) and bond codes (uint8, 3): bond type (single/double/triple/aromatic), in ring, conjugated
stored CSR-style: atom_off (n_struct + 1), bond_off (n_struct + 1). Structures RDKit cannot parse get zero atoms.
The training process (Python312 + torch, no RDKit) reads only these arrays.
usage: python rr_graph_cache.py <pool_meta.parquet> <out dir> [--procs 24]"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ELEM = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4, 9: 5, 17: 6, 35: 7, 53: 8, 5: 9, 14: 10, 34: 11}   # other -> 12
H_MASS = 1.00782503207


def featurize(smiles):
    from rdkit import Chem
    from rdkit.Chem.rdchem import BondType, HybridizationType
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        m = max(frags, key=lambda x: x.GetNumAtoms())
    pt = Chem.GetPeriodicTable()
    hyb = {HybridizationType.SP: 0, HybridizationType.SP2: 1, HybridizationType.SP3: 2}
    bt = {BondType.SINGLE: 0, BondType.DOUBLE: 1, BondType.TRIPLE: 2, BondType.AROMATIC: 3}
    n = m.GetNumAtoms()
    at = np.zeros((n, 7), np.uint8); am = np.zeros(n, np.float64)
    for a in m.GetAtoms():
        i = a.GetIdx(); z = a.GetAtomicNum(); h = a.GetTotalNumHs()
        iso = a.GetIsotope()
        base = pt.GetMassForIsotope(z, iso) if iso else pt.GetMostCommonIsotopeMass(z)
        am[i] = base + h * H_MASS
        at[i] = (ELEM.get(z, 12), min(a.GetDegree(), 6), min(h, 4), min(max(a.GetFormalCharge() + 1, 0), 2),
                 int(a.GetIsAromatic()), int(a.IsInRing()), hyb.get(a.GetHybridization(), 3))
    nb = m.GetNumBonds()
    ed = np.zeros((nb, 2), np.int32); bc = np.zeros((nb, 3), np.uint8)
    for b in m.GetBonds():
        j = b.GetIdx()
        ed[j] = (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        bc[j] = (bt.get(b.GetBondType(), 0), int(b.IsInRing()), int(b.GetIsConjugated()))
    return at, am, ed, bc


def work(chunk):
    out = []
    for s in chunk:
        try:
            out.append(featurize(s))
        except Exception:
            out.append(None)
    return out


def main():
    src, out = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 24
    os.makedirs(out, exist_ok=True)
    pool = pd.read_parquet(src, columns=["pid", "smiles"])
    assert (pool.pid.to_numpy() == np.arange(len(pool))).all(), "pool_meta must be in pid order"
    smi = pool.smiles.tolist()
    chunks = [smi[i:i + 5000] for i in range(0, len(smi), 5000)]
    t0 = time.time()
    res = []
    with Pool(procs) as p:
        for k, r in enumerate(p.imap(work, chunks)):
            res.extend(r)
            if k % 20 == 0:
                print(f"{len(res):,} / {len(smi):,} ({time.time() - t0:.0f}s)", flush=True)
    na = np.array([0 if r is None else len(r[1]) for r in res], np.int64)
    nb = np.array([0 if r is None else len(r[2]) for r in res], np.int64)
    atom_off = np.concatenate([[0], np.cumsum(na)]); bond_off = np.concatenate([[0], np.cumsum(nb)])
    empty7, emptyf, empty2, empty3 = np.zeros((0, 7), np.uint8), np.zeros(0), np.zeros((0, 2), np.int32), np.zeros((0, 3), np.uint8)
    atoms = np.concatenate([empty7] + [r[0] for r in res if r is not None])
    amass = np.concatenate([emptyf] + [r[1] for r in res if r is not None])
    edges = np.concatenate([empty2] + [r[2] for r in res if r is not None])
    bcode = np.concatenate([empty3] + [r[3] for r in res if r is not None])
    for name, arr in (("atom_off", atom_off), ("bond_off", bond_off), ("atoms", atoms), ("amass", amass),
                      ("edges", edges), ("bcode", bcode)):
        np.save(os.path.join(out, name + ".npy"), arr)
    bad = int((na == 0).sum())
    print(f"GRAPH CACHE DONE structures {len(res):,}, atoms {len(atoms):,}, bonds {len(edges):,}, unparsed {bad}, "
          f"max atoms {na.max()}, median {int(np.median(na))} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
