"""PX v2 (P arm, step 30,000) for the notebook (reports/c3_design_v0.md 17.9): z(challenger, rank 1) for every
same-formula challenger in an answer list's top 10, from the molecule's own test spectra.
Same inputs as the bench scorer px_bench.py:
- query spectra as c3ff_score.query_specs (ld_prep conventions): peaks <= precursor + 1.0 with intensity > 0, top 32
  by intensity (kept in that order), sqrt(intensity / max) stored as float16; mode +1 / -1; adduct index from
  casmi.chem.adduct_index; CE = mean of collision_energy_ev; instrument code (timsTOF 1);
- up to 4 spectra, distinct CE bins first; views from px_data.build_view with rng seeds crc32(molecule) + 2 s (+1);
- graph entries as c3ff_lib.graph_entry (rr_graph_cache.featurize + rr_frag.enumerate_fragments, 2 cuts when <= 90
  bonds else 1, none when 0 or > 4000 atoms)."""
import math
import zlib

import numpy as np
import torch

from px_data import build_view, collate_queries
from px_model import PX
from rr_frag import _ZOB, charge_bases, enumerate_fragments

MB2 = 90
EMPTY_FR = (np.zeros(0), np.zeros(0, np.int8), np.zeros((0, 2), np.int32), np.zeros(1, np.int64), np.zeros(0, np.int32))


def graph_entry(smiles):
    """(at, am, ed, bc, fr, order) as c3ff_lib.graph_entry, or None when RDKit cannot parse the SMILES."""
    from rr_graph_cache import featurize
    try:
        g = featurize(smiles)
    except Exception:  # noqa: BLE001
        g = None
    if g is None:
        return None
    at, am, ed, bc = g
    if len(am) == 0 or len(am) > 4000:
        fr = EMPTY_FR
    else:
        mc = 2 if len(ed) <= MB2 else 1
        fr = enumerate_fragments(am.astype(np.float64), ed.astype(np.int64), mc, _ZOB)
    return at, am, ed, bc, fr, np.argsort(fr[0], kind='stable')


def peaks32(mz, it, prec, k=32):
    """ld_deploy.peaks32 in numpy: peaks <= prec + 1.0 with intensity > 0, the k strongest, sqrt(intensity / max)."""
    mz = np.asarray(mz, np.float32)
    it = np.asarray(it, np.float32)
    idx = np.flatnonzero((mz <= prec + 1.0) & (it > 0))
    out_mz, out_it = np.zeros(k, np.float32), np.zeros(k, np.float32)
    if not len(idx):
        return out_mz, out_it, 0
    vals = it[idx].astype(np.float64)
    o = np.argsort(-vals)
    m = min(len(idx), k)
    out_mz[:m] = mz[idx[o[:m]]]
    out_it[:m] = np.sqrt(vals[o[:m]] / vals[o[0]])
    return out_mz, out_it, m


def ce_mean(v):
    try:
        if v is None:
            return math.nan
        a = np.atleast_1d(np.asarray(v, dtype=float))
        a = a[~np.isnan(a)]
        return float(a.mean()) if len(a) else math.nan
    except Exception:  # noqa: BLE001
        return math.nan


def inst_code(s):
    """ld_deploy.inst_code: 0 unknown, 1 timsTOF, 2 Orbitrap / FT, 3 TOF, 4 ion trap, 5 quadrupole, 6 other."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 0
    s = str(s).lower()
    if s in ('', 'nan', 'none', 'unknown'):
        return 0
    if 'tims' in s:
        return 1
    if any(t in s for t in ('orbitrap', 'qft', 'itft', 'hybrid ft', 'fticr', 'ft-icr', 'exactive', 'qehf', 'lumos', 'fusion')):
        return 2
    if 'tof' in s or 'impact' in s or 'synapt' in s:
        return 3
    if s.endswith('ft') or '-ft' in s or 'hrms' in s:
        return 2
    if 'trap' in s or 'ltq' in s or s in ('it', 'lit', 'qit', 'lc-esi-it', 'esi-it', 'lc-esi-qit'):
        return 4
    if 'qq' in s or 'triple' in s or 'quadrupole' in s:
        return 5
    return 6


def query_specs(rows):
    """Per spectrum of a molecule: the fields c3ff_lib.spectrum builds (pmz, it, is_prec, cond, prec, bases)."""
    from casmi import chem
    out = []
    for r in rows:
        prec = float(r['precursor_mz'])
        pk_mz, pk_it, n = peaks32(r['ms2_mzs'], r['ms2_normalized_intensities'], prec)
        if n < 1:
            continue
        mode = 1 if str(r['ionization_mode']).lower().startswith('pos') else -1
        try:
            add = int(chem.adduct_index(str(r['adduct'])))
        except Exception:  # noqa: BLE001
            add = -1
        ce = float(np.float32(ce_mean(r.get('collision_energy_ev'))))
        pmz = np.asarray(pk_mz[:n], np.float64)
        it = np.asarray(pk_it[:n].astype(np.float16), np.float32) ** 2
        bases = charge_bases(chem.ADDUCT_LIST[add] if add < len(chem.ADDUCT_LIST) else None, mode)     # as c3ff_lib.spectrum
        cond = np.array([mode > 0, add, 0 if np.isnan(ce) else min(ce, 120) / 50.0, np.isnan(ce), inst_code(r.get('instrument_type'))],
                        np.float32)
        out.append(dict(pmz=pmz, it=it / max(it.sum(), 1e-9), is_prec=pmz >= prec - 1.5, cond=cond, prec=prec, bases=bases))
    return out


def pick(specs, k=4):
    """Indices of up to k spectra, distinct CE bins first (px_bench.pick)."""
    bins = [int(round(float(s['cond'][2]) * 5)) if not s['cond'][3] else -1 for s in specs]
    first, seen = [], set()
    for i, c in enumerate(bins):
        if c not in seen:
            seen.add(c)
            first.append(i)
    rest = [i for i in range(len(specs)) if i not in first]
    return (first + rest)[:k]


def pair_query(mid, specs, ent_a, ent_b):
    """The query for (A = challenger, B = rank 1) on the molecule's picked spectra, seeded as px_bench.build."""
    if ent_a is None or ent_b is None:
        return None
    mh = zlib.crc32(str(mid).encode()) % (1 << 30)
    q = []
    for si in pick(specs):
        sp = specs[si]
        va = build_view(ent_a, sp['pmz'], sp['it'], sp['prec'], sp['bases'], sp['cond'], np.random.default_rng(mh + 2 * si))
        vb = build_view(ent_b, sp['pmz'], sp['it'], sp['prec'], sp['bases'], sp['cond'], np.random.default_rng(mh + 2 * si + 1))
        if va is None or vb is None:
            return None
        q.append((va, vb))
    return q or None


class Scorer:
    def __init__(self, ckpt, device='cuda'):
        self.dev = device if (device != 'cuda' or torch.cuda.is_available()) else 'cpu'
        self.model = PX()
        self.model.load_state_dict(torch.load(ckpt, map_location='cpu')['model'], strict=True)
        self.model = self.model.to(self.dev).eval()

    @torch.no_grad()
    def z(self, queries, batch=32):
        out = []
        for i in range(0, len(queries), batch):
            b = collate_queries(queries[i:i + batch])
            b = {k: (torch.from_numpy(v).to(self.dev) if isinstance(v, np.ndarray) else v) for k, v in b.items()}
            if self.dev == 'cuda':
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    x, lp, cu = self.model.views(b)
                    z, _ = self.model.pair_logit(b, x, lp, cu)
            else:
                x, lp, cu = self.model.views(b)
                z, _ = self.model.pair_logit(b, x, lp, cu)
            out += z.float().cpu().tolist()
        return np.asarray(out, np.float64)
