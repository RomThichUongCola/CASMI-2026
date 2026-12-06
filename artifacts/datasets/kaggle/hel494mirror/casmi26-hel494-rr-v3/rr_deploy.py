"""Deployment of the same-formula reranker (Kaggle notebook final stage, and the clean-panel gate).

Candidates are SMILES (graphs built with RDKit on the fly, then the same rr_frag fragments and rr_data.build_batch as in
training); a molecule's query spectra are raw peak lists. Spectra of one polarity are merged into one query exactly as
the evaluation groups were (casmi.spectra.merge_spectra, at most 8 spectra, precursor / adduct of the first spectrum,
mean known CE); with both polarities present the two queries' scores are averaged.
rerank() reorders a ranked list: z(-log rank) + alpha * z(reranker score), stable; lists of molecules in `skip`
(class-1 library matches) are returned unchanged."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import rr_data as RD  # noqa: E402
import rr_frag as R  # noqa: E402
import rr_model as RM  # noqa: E402


class SmilesGraphs:
    """rr_frag.GraphCache.fragments, keyed by SMILES instead of pool id."""

    def __init__(self, max_bonds_two_cuts=90):
        from rr_graph_cache import featurize
        self.featurize = featurize; self.mb2 = max_bonds_two_cuts; self.cache = {}

    def fragments(self, smi):
        hit = self.cache.get(smi)
        if hit is not None:
            return hit
        g = None
        try:
            g = self.featurize(smi)
        except Exception:
            g = None
        if g is None:
            at, am = np.zeros((0, 7), np.uint8), np.zeros(0)
            ed, bc = np.zeros((0, 2), np.int32), np.zeros((0, 3), np.uint8)
        else:
            at, am, ed, bc = g
        if len(am) == 0 or len(am) > 4000:
            fr = (np.zeros(0), np.zeros(0, np.int8), np.zeros((0, 2), np.int32), np.zeros(1, np.int64), np.zeros(0, np.int32))
        else:
            fr = R.enumerate_fragments(am.astype(np.float64), ed.astype(np.int64), 2 if len(ed) <= self.mb2 else 1, R._ZOB)
        out = (at, am, ed, bc, fr, np.argsort(fr[0], kind="stable"))
        if len(self.cache) > 50000:
            self.cache.clear()
        self.cache[smi] = out
        return out


def make_items(spectra, fpnet, merge_spectra, chem):
    """spectra: dicts with mz, it, prec, adduct (str), mode (+1/-1), ce (float or None). One FPNet item per polarity."""
    def pol(v):
        if isinstance(v, str):
            return 1 if v.strip().lower().startswith(("pos", "+")) else -1
        return 1 if float(v) > 0 else -1

    items = []
    for mode in (1, -1):
        sp = [s for s in spectra if pol(s["mode"]) == mode and len(s["mz"]) > 0]
        if not sp:
            continue
        sp = sorted(sp, key=lambda s: s["adduct"] not in ("[M+H]+", "[M-H]-"))[:8]
        first = sp[0]
        if len(sp) == 1:
            mz, it = np.asarray(first["mz"], np.float64), np.asarray(first["it"], np.float64)
        else:
            mz, it = merge_spectra([(np.asarray(s["mz"], np.float64), np.asarray(s["it"], np.float64)) for s in sp])
        ces = [float(s["ce"]) for s in sp if s.get("ce") is not None and not (isinstance(s["ce"], float) and math.isnan(s["ce"]))]
        pm, pi = fpnet.prep_peaks(mz, it, float(first["prec"]))
        if len(pm) == 0:
            continue
        items.append(dict(mz=pm, it=pi, prec=float(first["prec"]), adduct_ix=chem.adduct_index(first["adduct"]),
                          ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(sp), 8),
                          mode=float(mode)))
    return items


class Deploy:
    def __init__(self, enc_path, rr_path, device="cuda"):
        import torch
        from casmi import chem, fpnet
        from casmi.spectra import merge_spectra
        self.torch, self.fpnet, self.chem, self.merge = torch, fpnet, chem, merge_spectra
        self.dev = device
        self.enc = fpnet.load_model(enc_path, device).eval()
        ck = torch.load(rr_path, map_location="cpu", weights_only=False)
        a = ck["args"]
        self.m = RM.Reranker(d=a["d"], layers_g=a["layers_g"], layers_t=a["layers_t"]).to(device)
        self.m.load_state_dict(ck["model"]); self.m.eval()
        self.bases = [R.charge_bases(x, 1) for x in chem.ADDUCT_LIST]
        self.G = SmilesGraphs()
        self.dtype = torch.float16  # Demo: consistent precision across T4 and newer GPUs.

    def score(self, spectra, smiles):
        """Reranker score per candidate SMILES (mean over the molecule's polarity queries); None without a query."""
        items = make_items(spectra, self.fpnet, self.merge, self.chem)
        if not items or not smiles:
            return None
        torch = self.torch
        b = RD.build_batch(items, [list(smiles)] * len(items), [None] * len(items), self.G.fragments, self.bases, 3)
        inp = self.fpnet.collate(items, self.dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, enabled=self.dev == "cuda"):
            Xq, qpad = self.enc.encode(*inp)
            s = self.m(Xq, qpad, RM.to_device(b, self.dev)).float().cpu().numpy()
        return s.reshape(len(items), len(smiles)).mean(0)


def zs(x):
    x = np.asarray(x, np.float64)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)


def rerank(smiles, scores, alpha):
    """Stable reorder of a ranked SMILES list by z(-log rank) + alpha * z(score)."""
    if scores is None or len(smiles) < 2:
        return list(smiles)
    base = -np.log(np.arange(1, len(smiles) + 1, dtype=np.float64))
    f = zs(base) + alpha * zs(scores)
    order = np.argsort(-f, kind="stable")
    return [smiles[i] for i in order]
