"""P5 tail runner (H-A-130 s5), version 1.0.0 - the Engine 1 rerun behind the p5tail cell (scripts/build_p5tail_v1.py embeds
this file byte for byte; the cell writes it next to the notebook and runs it in its own process).
It executes the pinned frozen 0.465 pipeline (the parent's p2s_code/frozen_0465.ipynb, sha256 checked) code cells 2..38 in one
scope from a fresh working directory - skipping cell 28 (read-only observer), 32 (Engine 2 subprocess) and 34 (PubChem
subprocess), whose outputs Engine 1 does not read (the H-A-130 s3/s4 replays) - and then the unchanged Engine 1 cell 39 once,
with ONE change: the analog list handed to Engine.generate is reordered 'transformable first' (H-A-130 s4 arm P5 =
scripts/h130_s4_e1_container_v1.py 1.1.0 reorder): analogs with sim >= gen_min_sim whose mass gap to the query has a
casmi.derive.matching_transforms combination (<= 2 steps, tol = max(gen_tol_da, target * ppm_win * 1e-6)) first, then the other
eligible analogs, then the rest, original order kept inside each group. gen_n_analog 6 and gen_max_total 150 are unchanged
(asserted, config compared before/after) and the analog list used for features is not reordered (the engine keeps its own list).
Output (JSON, temp file + replace): per molecule the P5 Engine 1 BASE list (top 60 after the pool-popularity re-rank) as rows
[smiles, engine key, generated flag (form '|gen'), new flag], the P6 parent set (first 6 eligible analogs in the original order),
the P5 parents, and the generated products [key, smiles, parent sid]. 'new' = a BASE row whose key was generated from a parent
outside the P6 parent set; the P6 generated list is the prefix of the P5 one (H-A-130 s4 verify: 173/173, 400/400), so these
are exactly the candidates the parent never generated.
Usage: python -B p5tail_runner.py <frozen.ipynb> <frozen sha256> <fresh work dir> <out.json>
Env (local replays only): P5TAIL_THREADS=n sets os.cpu_count and torch threads like the s3/s4 containers.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

VERSION = '1.0.0'
SKIP = (28, 32, 34)
LAST = 39


def p5_order(analogs, min_sim, n_parent, transformable):
    """'Transformable first' order of the analog list (P5). Returns (new list, P6 parents, P5 parents, n transformable)."""
    el = [a for a in analogs if a[1] >= min_sim]
    rest = [a for a in analogs if a[1] < min_sim]
    tr = [bool(transformable(a)) for a in el]
    new = [a for a, t in zip(el, tr) if t] + [a for a, t in zip(el, tr) if not t] + rest
    p6 = [int(a[0]) for a in el][:n_parent]
    p5 = [int(a[0]) for a in new if a[1] >= min_sim][:n_parent]
    return new, p6, p5, int(sum(tr))


def new_keys(gen, p6):
    """Keys generated from a parent outside the P6 parent set."""
    s = set(int(x) for x in p6)
    return {str(k) for k, _, p in gen if int(p) not in s}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main(argv):
    t_start = time.time()
    src, expected, wd, out = Path(argv[1]), argv[2], Path(argv[3]), Path(argv[4])
    assert sha(src) == expected, 'P5TAIL: frozen pipeline source differs'
    assert not wd.exists() and not out.exists(), 'P5TAIL: fresh work dir and output required'
    threads = os.environ.get('P5TAIL_THREADS')
    if threads:
        n_t = int(threads)
        os.cpu_count = lambda: n_t
    wd.mkdir(parents=True)
    os.chdir(wd)
    import torch
    if threads:
        torch.set_num_threads(int(threads))
    from IPython.display import display
    scope = {'__name__': '__main__', 'display': display}
    cells = json.loads(src.read_text(encoding='utf-8'))['cells']
    code39, timings = None, {}
    for i, c in enumerate(cells):
        if c['cell_type'] != 'code' or i > LAST or i in SKIP:
            continue
        code = ''.join(c['source'])
        if i == LAST:
            code39 = code
            break
        t = time.time()
        print(f'P5TAIL CELL {i} START', flush=True)
        exec(compile(code, f'pipeline_cell_{i}', 'exec'), scope)
        timings[str(i)] = round(time.time() - t, 1)
        print(f'P5TAIL CELL {i} DONE {timings[str(i)]}', flush=True)
    assert code39 is not None and 'BASE[mid] = (smis, keys, lib_max, scs, forms)' in code39, 'P5TAIL: Engine 1 cell differs'
    import dataclasses
    E, L, V0 = scope['E'], scope['L'], scope['V']
    ecfg = E.cfg
    cfg0 = dataclasses.asdict(ecfg)
    assert ecfg.generate and (ecfg.gen_n_analog, ecfg.gen_max_total) == (6, 150), ('P5TAIL: generator setting', cfg0)
    from casmi import derive as dmod
    orig_generate = E.generate
    G = {}

    def p5_generate(analogs, target, exclude_keys):
        tol = max(ecfg.gen_tol_da, target * ecfg.ppm_win * 1e-6)

        def transformable(a):
            return dmod.matching_transforms(target - float(L.struct_mass[a[0]]), tol, 2)
        new, p6, p5, n_tr = p5_order(analogs, ecfg.gen_min_sim, ecfg.gen_n_analog, transformable)
        res = orig_generate(new, target, exclude_keys)
        G.update(called=True, p6=p6, p5=p5, n_tr=n_tr, gen=[[str(g['key']), str(g['smiles']), int(g['parent'])] for g in res])
        return res
    E.generate = p5_generate
    REC = {}

    class _V:
        """Pass-through around the engine wrapper: same return value, records the generate step of each molecule."""
        def __init__(self, v):
            object.__setattr__(self, '_v', v)

        def __getattr__(self, n):
            return getattr(object.__getattribute__(self, '_v'), n)

        def run(self, *a, **k):
            G.clear()
            try:
                return object.__getattribute__(self, '_v').run(*a, **k)
            finally:
                REC[str(scope.get('mid'))] = dict(G)
    scope['V'] = _V(V0)
    t = time.time()
    print('P5TAIL CELL 39 START (P5 order)', flush=True)
    exec(compile(code39, 'pipeline_cell_39_p5', 'exec'), scope)
    timings['39'] = round(time.time() - t, 1)
    print(f'P5TAIL CELL 39 DONE {timings["39"]}', flush=True)
    assert dataclasses.asdict(ecfg) == cfg0, 'P5TAIL: engine config changed'
    BASE = scope['BASE']
    mols, n_new_rows, n_changed = {}, 0, 0
    for mid, v in BASE.items():
        smis, keys, _, _, forms = v
        r = REC.get(str(mid), {})
        nk = new_keys(r.get('gen', []), r.get('p6', []))
        rows = []
        for s, k, f in zip(smis, keys, forms):
            isg = str(f).endswith('|gen')
            rows.append([str(s), str(k), int(isg), int(str(k) in nk)])
        n_new_rows += sum(x[3] for x in rows)
        n_changed += int(r.get('p6', [])[:6] != r.get('p5', [])[:6])
        mols[str(mid)] = dict(base=rows, p6=r.get('p6', []), p5=r.get('p5', []), n_tr=r.get('n_tr'), gen=r.get('gen', []),
                              called=bool(r.get('called')))
    res = dict(version=VERSION, runner_sha256=sha(__file__), frozen_sha256=expected, is_rerun=bool(scope.get('IS_RERUN')),
               dev=str(scope.get('dev')), n_err=int(scope.get('n_err', -1)), molecules=len(mols), new_rows=n_new_rows,
               parents_changed=n_changed, timings=timings, wall_s=round(time.time() - t_start, 1),
               cfg={k: cfg0[k] for k in ('generate', 'gen_n_analog', 'gen_max_total', 'gen_min_sim', 'gen_tol_da', 'ppm_win')},
               molecules_data=mols)
    tmp = Path(str(out) + '.tmp')
    tmp.write_text(json.dumps(res), encoding='utf-8')
    os.replace(tmp, out)
    print('P5TAIL RUNNER DONE', json.dumps({k: res[k] for k in ('molecules', 'new_rows', 'parents_changed', 'n_err', 'is_rerun',
                                                                'dev', 'wall_s')}), flush=True)


if __name__ == '__main__':
    main(sys.argv)
