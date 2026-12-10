"""Fast Bond-Breaking Subgraph Fragmenter + Exact-Mass 0.01 Da Coverage Audit
on 2,000 real Negative Mode spectra from CASMI-2026 train.parquet!
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

H_MASS = 1.00782503223
E_MASS = 0.000548579909
PTABLE = Chem.GetPeriodicTable()

# Common exact-mass Negative-Mode neutral losses from [M-H]- (Da)
NEG_COMMON_NLS = np.array([
    18.010565,   # H2O
    43.989829,   # CO2
    27.994915,   # CO
    46.005479,   # CH2O2 (formic acid)
    17.026549,   # NH3
    35.976678,   # HCl
    79.956815,   # SO3
    97.976895,   # H3PO4
    162.052823,  # C6H10O5 (hexose)
    176.032088,  # C6H8O6 (glucuronide)
    15.023475,   # CH3 radical
    30.010565,   # CH2O
    32.026215,   # CH3OH
    42.010565,   # C2H2O (ketene / acetyl)
    60.021129,   # C2H4O2 (acetic acid)
    63.961900,   # SO2
], dtype=np.float64)

DH_SHIFTS = np.array([-3.0, -2.0, -1.0, 0.0, 1.0], dtype=np.float64)


def fragment_molecule_subgraphs(smi: str, max_frags: int = 80):
    """Fast 1-bond + 2-bond connected subgraph generator (pure RDKit + bitmask).
    Returns:
      prec_neutral_mass: float
      subgraphs: list of (atom_mask_int, exact_neutral_mass, cut_depth, n_atoms)
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mol = Chem.RemoveHs(mol)
    n_at = mol.GetNumAtoms()
    if n_at < 2 or n_at > 80:
        return None

    # Exact mass of each heavy atom + its attached implicit Hs
    at_mass = np.zeros(n_at, dtype=np.float64)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        m0 = PTABLE.GetMostCommonIsotopeMass(z)
        nh = a.GetTotalNumHs()
        at_mass[i] = m0 + nh * H_MASS
    prec_mass = float(at_mass.sum())

    # Adjacency list & bond list
    adj = [[] for _ in range(n_at)]
    bonds = []
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    bond_rings = ring_info.BondRings()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bi = b.GetIdx()
        adj[u].append((v, bi))
        adj[v].append((u, bi))
        bonds.append((u, v, bi, b.IsInRing()))

    full_mask = (1 << n_at) - 1
    seen: dict[int, tuple[float, int, int]] = {full_mask: (prec_mass, 0, n_at)}

    def _components_without(ban1: int, ban2: int = -1, depth: int = 1):
        vis = 0
        for start in range(n_at):
            if vis & (1 << start):
                continue
            q = [start]
            vis |= (1 << start)
            mask = 0
            mass = 0.0
            cnt = 0
            while q:
                u = q.pop()
                mask |= (1 << u)
                mass += at_mass[u]
                cnt += 1
                for v, bi in adj[u]:
                    if bi == ban1 or bi == ban2:
                        continue
                    if not (vis & (1 << v)):
                        vis |= (1 << v)
                        q.append(v)
            if cnt >= 2 and mask != full_mask and mask not in seen:
                seen[mask] = (mass, depth, cnt)

    # 1. All 1-bond cuts (acyclic bonds)
    acyclic_bis = [bi for _, _, bi, in_ring in bonds if not in_ring]
    for bi in acyclic_bis:
        _components_without(bi, -1, 1)

    # 2. All same-ring 2-bond cuts (retro-Diels-Alder & ring cleavages!)
    for br in bond_rings:
        if len(br) <= 8:
            for i in range(len(br)):
                for j in range(i + 1, len(br)):
                    _components_without(br[i], br[j], 2)

    # 3. Top acyclic 2-bond cuts (pairs of acyclic bonds) up to budget
    if len(seen) < max_frags and len(acyclic_bis) >= 2:
        n_ac = min(len(acyclic_bis), 18)
        for i in range(n_ac):
            for j in range(i + 1, n_ac):
                _components_without(acyclic_bis[i], acyclic_bis[j], 2)
                if len(seen) >= max_frags * 2:
                    break
            if len(seen) >= max_frags * 2:
                break

    # Prioritize smaller cut_depth, then larger subgraphs (diagnostic core fragments!)
    items = [(m, v[0], v[1], v[2]) for m, v in seen.items()]
    items.sort(key=lambda x: (x[2], -x[3]))
    return prec_mass, items[:max_frags]


def main():
    t0 = time.time()
    pf = pq.ParquetFile("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    df = pf.read_row_group(0, columns=["normalized_smiles", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    neg = df[df["ionization_mode"].astype(str).str.lower().str.contains("neg")].head(2000)

    cov_int_all, cov_top10_all = [], []
    n_frags_l = []
    n_ok = 0
    for r in neg.itertuples(index=False):
        out = fragment_molecule_subgraphs(str(r.normalized_smiles), max_frags=80)
        if out is None:
            continue
        prec_m, frags = out
        mzs = np.asarray(r.ms2_mzs, dtype=np.float64)
        its = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        pmz = float(r.precursor_mz)
        ok = np.isfinite(mzs) & np.isfinite(its) & (its > 0) & (mzs >= 40.0) & (mzs <= pmz + 1.5)
        mzs, its = mzs[ok], its[ok]
        if len(mzs) < 2:
            continue
        # Candidate exact m/z array: (F * 5) + 16 common NLs from [M-H]-
        f_masses = np.array([x[1] for x in frags], dtype=np.float64)
        cand_mzs = np.concatenate([
            (f_masses[:, None] + DH_SHIFTS[None, :] - E_MASS).ravel(),
            (prec_m - H_MASS - E_MASS) - NEG_COMMON_NLS,
            np.array([pmz]),  # precursor ion itself ([M+CH2O2-H]-, [M+Cl]-, etc.)
        ])
        cand_mzs.sort()
        # Match every peak within max(0.015 Da, 20 ppm)
        idx = np.searchsorted(cand_mzs, mzs)
        d_r = np.where(idx < len(cand_mzs), np.abs(cand_mzs[np.minimum(idx, len(cand_mzs) - 1)] - mzs), 1e9)
        d_l = np.where(idx > 0, np.abs(cand_mzs[np.maximum(idx - 1, 0)] - mzs), 1e9)
        d = np.minimum(d_l, d_r)
        tol = np.maximum(0.015, mzs * 20e-6)
        matched = d <= tol

        cov_int_all.append(float(its[matched].sum() / its.sum()))
        top_i = np.argsort(-its)[:10]
        cov_top10_all.append(float(its[top_i][matched[top_i]].sum() / its[top_i].sum()))
        n_frags_l.append(len(frags))
        n_ok += 1

    print(
        f"[Neg-GLACIER Audit] {n_ok} real Negative spectra in {time.time()-t0:.2f}s "
        f"({n_ok/(time.time()-t0):.0f} spec/s) | avg_frags={np.mean(n_frags_l):.1f} | "
        f"Total Intensity Explained @ 0.015Da/20ppm: {np.mean(cov_int_all)*100:.2f}% | "
        f"Top-10 Peaks Intensity Explained: {np.mean(cov_top10_all)*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
