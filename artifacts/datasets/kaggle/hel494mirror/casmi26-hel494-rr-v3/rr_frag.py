"""Fragments with atom sets, and peak-to-fragment matching, for the same-formula reranker (numpy + numba only).

A fragment is a connected component left after removing 1 or 2 bonds of the heavy-atom graph (hydrogens ride with
their atom, as in fragscore.py). Unlike fragscore.py, every fragment keeps its atom set and the bonds that were cut,
so the reranker can pool the candidate's atom embeddings over the fragment and see the cleavage site. Identical atom
sets reached by different cuts are kept once, with the fewest cuts (1-cut sets are enumerated first).

A peak at m/z p is matched to fragment f when |p - (mass_f + base + d*H)| <= max(tol_abs, tol_ppm * p) for a charge
carrier `base` of the precursor adduct and a hydrogen shift d in -2..+2; per peak the best `max_per_peak` matches are
kept, ordered by (cuts, |d|, |error|). Peaks at or above precursor - 1.5 Da are not matched (precursor region)."""
import numba
import numpy as np
from numba import types
from numba.typed import Dict

H_MASS = 1.00782503207
PROTON = 1.007276466812
ELECTRON = 0.000548579909
NA = 22.98976928
K = 38.96370649
_ZOB = np.random.default_rng(20261022).integers(1, 2 ** 63 - 1, size=4096, dtype=np.int64).astype(np.uint64)


@numba.njit(cache=True)
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@numba.njit(cache=True)
def _components(n, edges, s1, s2, parent):
    for i in range(n):
        parent[i] = i
    for e in range(edges.shape[0]):
        if e == s1 or e == s2:
            continue
        a = _find(parent, edges[e, 0]); b = _find(parent, edges[e, 1])
        if a != b:
            parent[a] = b
    nc = 0
    for i in range(n):
        if _find(parent, i) == i:
            nc += 1
    return nc


@numba.njit(cache=True)
def _emit(n, am, parent, label, zob, seen, ncut, c1, c2, f_mass, f_ncut, f_cut, f_off, f_atoms, nf, na_tot):
    """Append the new (unseen atom set) components of the current cut to the output arrays."""
    for a in range(n):
        label[a] = _find(parent, a)
    for r in range(n):
        if label[r] != r:
            continue
        h = np.uint64(0); mass = 0.0
        for a in range(n):
            if label[a] == r:
                h ^= zob[a]; mass += am[a]
        if h in seen:
            continue
        seen[h] = nf
        for a in range(n):
            if label[a] == r:
                f_atoms[na_tot] = a; na_tot += 1
        f_mass[nf] = mass; f_ncut[nf] = ncut; f_cut[nf, 0] = c1; f_cut[nf, 1] = c2
        nf += 1
        f_off[nf] = na_tot
    return nf, na_tot


@numba.njit(cache=True)
def enumerate_fragments(am, edges, max_cuts, zob):
    """am (n,) atom masses incl. H; edges (m, 2). Returns mass (F,), ncut (F,), cut (F, 2), atom offsets (F+1,), atoms.
    Output arrays are sized by the worst case (every cut set yields new components) and trimmed at the end."""
    n = am.shape[0]; m = edges.shape[0]
    parent = np.empty(n, np.int64); label = np.empty(n, np.int64)
    seen = Dict.empty(key_type=types.uint64, value_type=types.int64)
    cap_f = 2 * m + 2
    if max_cuts >= 2:
        cap_f += 3 * (m * (m - 1) // 2)
    cap_a = cap_f * n
    f_mass = np.empty(cap_f, np.float64); f_ncut = np.empty(cap_f, np.int8); f_cut = np.empty((cap_f, 2), np.int32)
    f_off = np.zeros(cap_f + 1, np.int64); f_atoms = np.empty(cap_a, np.int32)
    nf = 0; na_tot = 0
    for i in range(m):                                   # one cut: only bonds whose removal disconnects the graph
        if _components(n, edges, i, -1, parent) >= 2:
            nf, na_tot = _emit(n, am, parent, label, zob, seen, 1, i, -1, f_mass, f_ncut, f_cut, f_off, f_atoms, nf, na_tot)
    if max_cuts >= 2:                                    # two cuts: ring-bond pairs and chains of two acyclic bonds
        for i in range(m):
            for j in range(i + 1, m):
                if _components(n, edges, i, j, parent) >= 2:
                    nf, na_tot = _emit(n, am, parent, label, zob, seen, 2, i, j, f_mass, f_ncut, f_cut, f_off, f_atoms,
                                       nf, na_tot)
    return f_mass[:nf].copy(), f_ncut[:nf].copy(), f_cut[:nf].copy(), f_off[:nf + 1].copy(), f_atoms[:na_tot].copy()


@numba.njit(cache=True)
def match_peaks(pmz, prec, f_mass, f_ncut, order, bases, tol_abs, tol_ppm, max_per_peak):
    """For each peak, up to max_per_peak (fragment, d, err/tol) matches. order = argsort(f_mass).
    Returns peak index (P,), fragment index (P,), hydrogen shift (P,), normalised error (P,)."""
    sm = f_mass[order]
    nf = sm.shape[0]
    cap = pmz.shape[0] * max_per_peak + 1
    o_p = np.empty(cap, np.int32); o_f = np.empty(cap, np.int32); o_d = np.empty(cap, np.int8); o_e = np.empty(cap, np.float32)
    k = 0
    cand_f = np.empty(256, np.int32); cand_d = np.empty(256, np.int8); cand_e = np.empty(256, np.float32)
    cand_key = np.empty(256, np.float64)
    for p in range(pmz.shape[0]):
        mz = pmz[p]
        if mz >= prec - 1.5 or nf == 0:
            continue
        tol = max(tol_abs, tol_ppm * mz * 1e-6)
        nc = 0
        for bi in range(bases.shape[0]):
            for d in range(-2, 3):
                t = mz - bases[bi] - d * H_MASS
                j = np.searchsorted(sm, t - tol)
                while j < nf and sm[j] <= t + tol:
                    if nc < 256:
                        f = order[j]
                        e = (mz - (f_mass[f] + bases[bi] + d * H_MASS)) / tol
                        cand_f[nc] = f; cand_d[nc] = d; cand_e[nc] = e
                        cand_key[nc] = f_ncut[f] * 100.0 + abs(d) * 10.0 + abs(e)
                        nc += 1
                    j += 1
        if nc == 0:
            continue
        idx = np.argsort(cand_key[:nc])
        for q in range(min(nc, max_per_peak)):
            r = idx[q]
            o_p[k] = p; o_f[k] = cand_f[r]; o_d[k] = cand_d[r]; o_e[k] = cand_e[r]
            k += 1
    return o_p[:k].copy(), o_f[:k].copy(), o_d[:k].copy(), o_e[:k].copy()


def charge_bases(adduct_name, mode):
    """Charge carriers of fragment ions for a precursor adduct (as in fragscore.charge_bases)."""
    if mode < 0 or (isinstance(adduct_name, str) and adduct_name.endswith("-")):
        return np.array([-PROTON])
    if adduct_name == "[M+Na]+":
        return np.array([PROTON, NA - ELECTRON])
    if adduct_name == "[M+K]+":
        return np.array([PROTON, K - ELECTRON])
    return np.array([PROTON])


class GraphCache:
    """Read-only view of rr_graph_cache.py output (memory-mapped) with per-structure fragments cached in memory."""

    def __init__(self, path, max_bonds_two_cuts=90, lru=20000):
        import os
        L = lambda n: np.load(os.path.join(path, n + ".npy"), mmap_mode="r")  # noqa: E731
        self.atom_off = np.load(os.path.join(path, "atom_off.npy")); self.bond_off = np.load(os.path.join(path, "bond_off.npy"))
        self.atoms = L("atoms"); self.amass = L("amass"); self.edges = L("edges"); self.bcode = L("bcode")
        self.mb2 = max_bonds_two_cuts; self.lru = lru; self.cache = {}

    def graph(self, pid):
        a0, a1 = self.atom_off[pid], self.atom_off[pid + 1]; b0, b1 = self.bond_off[pid], self.bond_off[pid + 1]
        return (np.asarray(self.atoms[a0:a1]), np.asarray(self.amass[a0:a1]), np.asarray(self.edges[b0:b1]),
                np.asarray(self.bcode[b0:b1]))

    def fragments(self, pid):
        hit = self.cache.get(pid)
        if hit is not None:
            return hit
        at, am, ed, bc = self.graph(pid)
        if len(am) == 0 or len(am) > 4000:
            fr = (np.zeros(0), np.zeros(0, np.int8), np.zeros((0, 2), np.int32), np.zeros(1, np.int64), np.zeros(0, np.int32))
        else:
            mc = 2 if len(ed) <= self.mb2 else 1
            fr = enumerate_fragments(am.astype(np.float64), ed.astype(np.int64), mc, _ZOB)
        out = (at, am, ed, bc, fr, np.argsort(fr[0], kind="stable"))
        if len(self.cache) >= self.lru:
            self.cache.clear()
        self.cache[pid] = out
        return out
