"""PX views for deployment (reports/c3_design_v0.md 17.9): build_view, collate_views and collate_queries copied verbatim
from /data/c3ff/code/px_data.py (ast-extracted), without the training-data loader, so px_model.py's 'from px_data
import F_TOK' and the deployed scorer use exactly the training-time view code."""
import numpy as np

from rr_frag import match_peaks  # noqa: E402

TOL_ABS, TOL_PPM, MAXPP = 0.01, 10.0, 8

N_ABS = 16

F_TOK = 17          # token feature width (see tok_feats)

def build_view(entry, pmz, it, prec, bases, cond, rng, row=-1, pid=-1):
    """A view from a graph entry (GraphCache.fragments / c3ff_lib.graph_entry format), the spectrum's peaks (m/z,
    linear intensities), precursor m/z, charge bases and condition vector."""
    at, am, ed, bc, fr, order = entry
    if len(am) == 0:
        return None
    f_mass, f_ncut, f_cut, f_off, f_atoms = fr
    n = len(pmz)
    w = it / max(it.sum(), 1e-12)
    mol_mass = float(am.sum())
    n_at = len(am)
    if len(f_mass):
        mp, mf, md, _ = match_peaks(pmz, prec, f_mass, f_ncut, order, bases, TOL_ABS, TOL_PPM, MAXPP)
    else:
        mp = mf = md = np.zeros(0, np.int64)
    is_prec = pmz >= prec - 1.5
    # absent fragments: match no peak, inside the scan range, fewest cuts first
    matched = np.zeros(len(f_mass), bool)
    matched[mf] = True
    lo = max(50.0, float(pmz.min()) - 5.0) if n else 50.0
    amz = f_mass + bases[0]
    cand = np.flatnonzero(~matched & (amz >= lo) & (amz < prec - 1.5))
    if len(cand) > N_ABS:
        pr = np.where(f_ncut[cand] == 1, 4.0, 1.0)
        cand = rng.choice(cand, N_ABS, replace=False, p=pr / pr.sum())
    n_abs = len(cand)
    T_ = n + n_abs
    mz = np.concatenate([pmz, amz[cand]]).astype(np.float32)
    typ = np.concatenate([np.where(is_prec, 1, 0), np.full(n_abs, 2)]).astype(np.int64)
    lab = np.concatenate([w, np.zeros(n_abs)]).astype(np.float32)
    feats = np.zeros((T_, F_TOK), np.float32)
    feats[:, 0] = mz / prec
    feats[:, 1] = (prec - mz) / 100.0
    feats[:, 2] = mz - np.round(mz)
    expl = np.zeros(T_, np.float32)
    # sparse cross-attention bias entries: (token, atom, share, inside, outside)
    bt, ba, bm, bi, bo = [], [], [], [], []
    def frag_atoms(f):
        return f_atoms[f_off[f]:f_off[f + 1]]
    for p in range(n):
        if is_prec[p]:
            bt.append(np.full(n_at, p)); ba.append(np.arange(n_at)); bm.append(np.ones(n_at, np.float32))
            bi.append(np.zeros(n_at, np.float32)); bo.append(np.zeros(n_at, np.float32))
            continue
        sel = np.flatnonzero(mp == p)
        if not len(sel):
            continue
        fs, ds = mf[sel], md[sel]
        uf = np.unique(fs)
        nc = f_ncut[fs]
        best = sel[np.lexsort((np.abs(ds), nc))[0]]
        fb, db = int(mf[best]), int(md[best])
        expl[p] = 1.0
        feats[p, 3] = 1.0
        feats[p, 4] = np.log1p(len(sel))
        feats[p, 5 + min(int(nc.min()), 2) - 1] = 1.0                       # 5, 6: min cuts 1 / 2
        feats[p, 7 + db + 2] = 1.0                                          # 7..11: H shift of the best match
        feats[p, 12] = float((ds == 0).mean())
        feats[p, 13] = f_mass[fb] / max(mol_mass, 1.0)
        feats[p, 14] = len(frag_atoms(fb)) / max(n_at, 1)
        share = np.zeros(n_at, np.float32)
        cin = np.zeros(n_at, np.float32)
        cout = np.zeros(n_at, np.float32)
        for f in uf:
            fa = frag_atoms(f)
            share[fa] += 1.0 / len(uf)
            inside = np.zeros(n_at, bool)
            inside[fa] = True
            for j in f_cut[f]:
                if j < 0:
                    continue
                a, b = int(ed[j, 0]), int(ed[j, 1])
                i_in, i_out = (a, b) if inside[a] else (b, a)
                cin[i_in] = 1.0
                cout[i_out] = 1.0
        nz = np.flatnonzero((share > 0) | (cin > 0) | (cout > 0))
        bt.append(np.full(len(nz), p)); ba.append(nz); bm.append(share[nz]); bi.append(cin[nz]); bo.append(cout[nz])
    for k, f in enumerate(cand):
        t = n + k
        fa = frag_atoms(f)
        expl[t] = 1.0
        feats[t, 3] = 1.0
        feats[t, 5 + min(int(f_ncut[f]), 2) - 1] = 1.0
        feats[t, 9] = 1.0                                                   # H shift 0
        feats[t, 12] = 1.0
        feats[t, 13] = f_mass[f] / max(mol_mass, 1.0)
        feats[t, 14] = len(fa) / max(n_at, 1)
        inside = np.zeros(n_at, bool)
        inside[fa] = True
        cin = np.zeros(n_at, np.float32)
        cout = np.zeros(n_at, np.float32)
        for j in f_cut[f]:
            if j < 0:
                continue
            a, b = int(ed[j, 0]), int(ed[j, 1])
            i_in, i_out = (a, b) if inside[a] else (b, a)
            cin[i_in] = 1.0
            cout[i_out] = 1.0
        nz = np.flatnonzero(inside | (cin > 0) | (cout > 0))
        bt.append(np.full(len(nz), t)); ba.append(nz); bm.append(inside[nz].astype(np.float32)); bi.append(cin[nz]); bo.append(cout[nz])
    feats[:, 15] = is_prec.tolist() + [0] * n_abs
    feats[:, 16] = np.log1p(n_at) / 5.0
    cat = lambda x, dt: np.concatenate(x).astype(dt) if x else np.zeros(0, dt)   # noqa: E731
    return dict(at=at, ed=ed, bc=bc, n_at=n_at, cond=cond, n_obs=n, feats=feats, typ=typ, mz=mz, lab=lab,
                expl=expl, b_tok=cat(bt, np.int64), b_atom=cat(ba, np.int64), b_m=cat(bm, np.float32),
                b_in=cat(bi, np.float32), b_out=cat(bo, np.float32), row=int(row), pid=int(pid))

def collate_views(views):
    """Pad views into one batch. Graphs are concatenated for the message passing; tokens and atoms are padded."""
    U = len(views)
    Tm = max(len(v['typ']) for v in views)
    Am = max(v['n_at'] for v in views)
    feats = np.zeros((U, Tm, F_TOK), np.float32)
    typ = np.zeros((U, Tm), np.int64)
    mz = np.zeros((U, Tm), np.float32)
    lab = np.zeros((U, Tm), np.float32)
    expl = np.zeros((U, Tm), np.float32)
    tmask = np.zeros((U, Tm), bool)
    omask = np.zeros((U, Tm), bool)
    amask = np.zeros((U, Am), bool)
    mb = np.zeros((U, Tm, Am, 3), np.float32)
    cond = np.stack([v['cond'] for v in views])
    at, ed, bc, a_view, a_pos = [], [], [], [], []
    ao = 0
    for u, v in enumerate(views):
        t = len(v['typ'])
        feats[u, :t] = v['feats']
        typ[u, :t] = v['typ']
        mz[u, :t] = v['mz']
        lab[u, :t] = v['lab']
        expl[u, :t] = v['expl']
        tmask[u, :t] = True
        omask[u, :v['n_obs']] = True
        amask[u, :v['n_at']] = True
        mb[u, v['b_tok'], v['b_atom'], 0] = v['b_m']
        mb[u, v['b_tok'], v['b_atom'], 1] = v['b_in']
        mb[u, v['b_tok'], v['b_atom'], 2] = v['b_out']
        at.append(v['at'])
        ed.append(np.asarray(v['ed'], np.int64) + ao)
        bc.append(v['bc'])
        a_view.append(np.full(v['n_at'], u))
        a_pos.append(np.arange(v['n_at']))
        ao += v['n_at']
    cat = np.concatenate
    return dict(feats=feats, typ=typ, mz=mz, lab=lab, expl=expl, tmask=tmask, omask=omask, amask=amask, mb=mb, cond=cond,
                at=cat(at).astype(np.int64), ed=cat(ed).astype(np.int64), bc=cat(bc).astype(np.int64),
                a_view=cat(a_view).astype(np.int64), a_pos=cat(a_pos).astype(np.int64))

def collate_queries(queries):
    """queries: list of [(view_A, view_B), ...] per spectrum, truth = A. Returns the view batch plus the index maps."""
    views, ia, ib, sq, sp = [], [], [], [], []
    for q, specs in enumerate(queries):
        for j, (va, vb) in enumerate(specs):
            ia.append(len(views)); views.append(va)
            ib.append(len(views)); views.append(vb)
            sq.append(q); sp.append(j)
    b = collate_views(views)
    b.update(iA=np.array(ia, np.int64), iB=np.array(ib, np.int64), s_query=np.array(sq, np.int64),
             s_pos=np.array(sp, np.int64), n_query=len(queries))
    return b
