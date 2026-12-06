"""Batches for the same-formula reranker (worker side: numpy + numba, no RDKit, no torch).

A batch is a list of queries, each with candidate structures (training: the truth + n_hard pool-window candidates with
the highest fingerprint Tanimoto to the truth + n_rand random window candidates; evaluation: the fixed B0 top-50 from
rr_cands.py). For every (query, candidate) the query's prepped peaks (same order as the FPNet tokens) are matched to the
candidate's fragments (rr_frag), and the batch carries:
  queries   items (FPNet input dicts)                          cand_q, cand_truth, cand_pid   per candidate
  graphs    a_code (A, 7) + a_cand, e_idx (E, 2) global atom ids + e_code (E, 3)
  matches   pr_cand, pr_peak, pr_ncut, pr_d, pr_err, pr_ffrac, pr_mfrac; cut bonds as global bond ids pr_cut (P, 2)
            with their inside / outside endpoints pr_cin / pr_cout (P, 2) (-1 when there is no second cut)
            and fragment atoms as (pa_atom global atom id, pa_pair pair id)."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CODE = r"D:\casmi26\external\dmitri\v4g\casmi26-v3-models\code"
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import rr_frag as R  # noqa: E402

POP8 = np.array([bin(i).count("1") for i in range(256)], np.int32)
W = {}


class RRData:
    def __init__(self, run, data_npz, graph_dir, seed, n_hard=10, n_rand=5, max_per_peak=3, merge_p=0.3, decoy_pop="all",
                 synth="", synth_q=0.0):
        import pandas as pd
        from casmi import chem

        import fpf_worker as FW   # training / evaluation only; deployment uses build_batch without it
        self.D = FW.WorkerData(run, data_npz, seed)
        self.G = R.GraphCache(graph_dir)
        self.pfp = np.load(os.path.join(run, "work", "pool_fp.npy"), mmap_mode="r")
        self.bases = [R.charge_bases(a, 1) for a in chem.ADDUCT_LIST]
        self.n_hard, self.n_rand, self.mpp, self.merge_p = n_hard, n_rand, max_per_peak, merge_p
        self.rng = np.random.default_rng(seed)
        # decoy population: 'all' pool structures, or 'spectra' = only structures with training spectra (pool src 1/3),
        # the same population as the truths, so the model cannot learn a has-spectra / library-likeness prior
        self.has_spec = pd.read_parquet(os.path.join(run, "work", "pool_meta.parquet"), columns=["train_sid"]).train_sid.to_numpy() >= 0
        self.decoy_pop = decoy_pop
        # synthetic queries (ICEBERG spectra of COCONUT-only pool structures): COCONUT-only structures become truths too,
        # so 'COCONUT-only => decoy' cannot be learned from the truth population alone
        self.synth_q = float(synth_q) if synth else 0.0
        if synth:
            self.D.load_synth(synth)
        # training queries: only adducts that occur in the test set (no dimers / multimers, no exotic adducts);
        # 13% of training spectra are dimers and the test set has none
        n_test = len(chem.TEST_ADDUCTS)
        self.tr_ok = self.D.tr[(self.D.adduct[self.D.tr] < n_test) & (self.D.sid2pid[self.D.sid[self.D.tr]] >= 0)]

    # ------------------------------------------------------------------------------------------- candidates
    def tanimoto(self, pid, others):
        a = np.asarray(self.pfp[pid]); B = np.asarray(self.pfp[others])
        inter = POP8[B & a].sum(1); union = POP8[B | a].sum(1)
        return inter / np.maximum(union, 1)

    def train_candidates(self, pid):
        D = self.D
        m = D.pmass[pid]
        for ppm in (10.0, 50.0):
            tol = m * ppm * 1e-6
            lo = int(np.searchsorted(D.pmass, m - tol, "left")); hi = int(np.searchsorted(D.pmass, m + tol, "right"))
            others = np.concatenate([np.arange(lo, pid), np.arange(pid + 1, hi)])
            if self.decoy_pop == "spectra":
                others = others[self.has_spec[others]]
            if len(others) >= self.n_hard + self.n_rand:
                break
        if len(others) == 0:
            return np.array([pid])
        t = self.tanimoto(pid, others)
        order = np.argsort(-t, kind="stable")
        hard = others[order[:self.n_hard]]
        rest = others[order[self.n_hard:]]
        rand = self.rng.choice(rest, size=min(self.n_rand, len(rest)), replace=False) if len(rest) else rest[:0]
        return np.concatenate([[pid], hard, rand])

    # ------------------------------------------------------------------------------------------- batch build
    def build(self, items, cand_lists, truths):
        return build_batch(items, cand_lists, truths, self.G.fragments, self.bases, self.mpp)

    def train_batch(self, bq):
        D = self.D
        n_syn = int(self.rng.binomial(bq, self.synth_q)) if self.synth_q > 0 else 0
        ids = self.rng.choice(self.tr_ok, size=bq - n_syn, replace=False)
        items, cands, truths = [], [], []
        for i in ids:
            pid = int(D.sid2pid[D.sid[i]])
            items.append(D.item(int(i), self.merge_p, True, False)); cands.append(self.train_candidates(pid)); truths.append(pid)
        for j in self.rng.integers(0, len(D.S["pid"]), n_syn):
            pid = int(D.S["pid"][j])
            items.append(D.synth_item(int(j), True, False)); cands.append(self.train_candidates(pid)); truths.append(pid)
        return self.build(items, cands, truths)


def build_batch(items, cand_lists, truths, frag_fn, bases_by_adduct, mpp):
    """items: FPNet input dicts (prepped peaks); cand_lists: candidate keys per query (pool pids in training, SMILES
    in deployment); truths: the true key per query (or None); frag_fn(key) -> (atoms, amass, edges, bcodes, fragments,
    order) as rr_frag.GraphCache.fragments."""
    cand_q, cand_truth, cand_pid = [], [], []
    a_code, a_cand, e_idx, e_code = [], [], [], []
    pr = {k: [] for k in ("cand", "peak", "ncut", "d", "err", "ffrac", "mfrac", "cut", "cin", "cout")}
    pa_atom, pa_pair = [], []
    a_base = 0; e_base = 0; p_base = 0; c = 0
    for q, (it, cands) in enumerate(zip(items, cand_lists)):
        pmz = it["mz"].astype(np.float64)
        bases = bases_by_adduct[it["adduct_ix"]] if it["mode"] > 0 else np.array([-R.PROTON])
        for pid in cands:
            pid = int(pid) if isinstance(pid, (int, np.integer)) else pid
            at, am, ed, bc, fr, order = frag_fn(pid)
            n = len(am)
            cand_q.append(q); cand_truth.append(pid == truths[q]); cand_pid.append(pid if isinstance(pid, (int, np.integer)) else -1)
            a_code.append(at); a_cand.append(np.full(n, c, np.int32))
            e_idx.append(ed.astype(np.int32) + a_base); e_code.append(bc)
            fm, nc, cut, off, atoms = fr
            if n and len(fm):
                mp, mf, md, me = R.match_peaks(pmz, float(it["prec"]), fm, nc, order, bases, 0.005, 10.0, mpp)
                if len(mp):
                    k = len(mp)
                    pr["cand"].append(np.full(k, c, np.int32)); pr["peak"].append(mp.astype(np.int16))
                    pr["ncut"].append(nc[mf]); pr["d"].append(md); pr["err"].append(me.astype(np.float16))
                    sizes = (off[mf + 1] - off[mf]).astype(np.int64)
                    pr["ffrac"].append((sizes / n).astype(np.float16))
                    pr["mfrac"].append((fm[mf] / am.sum()).astype(np.float16))
                    cuts = cut[mf].astype(np.int64)                  # (k, 2) local bond ids, -1 = none
                    cin = np.full((k, 2), -1, np.int64); cout = np.full((k, 2), -1, np.int64)
                    for r in range(k):
                        fa = atoms[off[mf[r]]:off[mf[r] + 1]]
                        for s in range(2):
                            b = cuts[r, s]
                            if b < 0:
                                continue
                            u, v = int(ed[b, 0]), int(ed[b, 1])
                            inside_u = np.any(fa == u)
                            cin[r, s], cout[r, s] = (u, v) if inside_u else (v, u)
                        pa_atom.append(fa.astype(np.int64) + a_base); pa_pair.append(np.full(len(fa), p_base + r, np.int64))
                    pr["cut"].append(np.where(cuts >= 0, cuts + e_base, -1).astype(np.int32))
                    pr["cin"].append(np.where(cin >= 0, cin + a_base, -1).astype(np.int32))
                    pr["cout"].append(np.where(cout >= 0, cout + a_base, -1).astype(np.int32))
                    p_base += k
            a_base += n; e_base += len(ed); c += 1
    cat = lambda L, dt, shape=(0,): np.concatenate(L).astype(dt) if L else np.zeros(shape, dt)  # noqa: E731
    return dict(items=items, cand_q=np.array(cand_q, np.int32), cand_truth=np.array(cand_truth, bool),
                cand_pid=np.array(cand_pid, np.int64),
                a_code=cat(a_code, np.uint8, (0, 7)), a_cand=cat(a_cand, np.int32),
                e_idx=cat(e_idx, np.int32, (0, 2)), e_code=cat(e_code, np.uint8, (0, 3)),
                pr_cand=cat(pr["cand"], np.int32), pr_peak=cat(pr["peak"], np.int16), pr_ncut=cat(pr["ncut"], np.int8),
                pr_d=cat(pr["d"], np.int8), pr_err=cat(pr["err"], np.float16), pr_ffrac=cat(pr["ffrac"], np.float16),
                pr_mfrac=cat(pr["mfrac"], np.float16), pr_cut=cat(pr["cut"], np.int32, (0, 2)),
                pr_cin=cat(pr["cin"], np.int32, (0, 2)), pr_cout=cat(pr["cout"], np.int32, (0, 2)),
                pa_atom=cat(pa_atom, np.int32), pa_pair=cat(pa_pair, np.int32))


def init(run, data_npz, graph_dir, seed, cfg):
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[v] = "1"
    W["R"] = RRData(run, data_npz, graph_dir, seed, cfg.get("n_hard", 10), cfg.get("n_rand", 5), cfg.get("mpp", 3),
                    cfg.get("merge_p", 0.3), cfg.get("decoy_pop", "all"), cfg.get("synth", ""), cfg.get("synth_q", 0.0))
    W["cfg"] = cfg


def make_batch(wid):
    Rd = W["R"]
    Rd.rng = np.random.default_rng(W["cfg"]["seed"] * 1000 + wid + int(time.time() * 1000) % 100000)
    Rd.D.rng = Rd.rng
    try:
        return Rd.train_batch(W["cfg"]["bq"])
    except MemoryError:
        return None
