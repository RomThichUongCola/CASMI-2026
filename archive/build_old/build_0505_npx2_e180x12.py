"""Build kaggle/submit-0505-npx2-e180x12 (Hướng B: NPX 2.0 + E180X 1.2 on 0.505 NIST-clean)."""

from __future__ import annotations

import ast
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "kaggle/submit-0505-nistclean"
SRC_NB = "enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb"
OUT_DIR = ROOT / "kaggle/submit-0505-npx2-e180x12"
OUT_NB = "casmi26-0505-npx2-e180x12.ipynb"

NEW_ID = "nguynhucng/casmi26-0505-npx2-e180x12"
NEW_TITLE = "CASMI26 0505 NPX2 E180X12"
ADD_DATASETS = ["nguynhucng/casmi26-np-superpool-v1"]

NPX2_CELL = r'''# ===== ours: NPX 2.0 - learned natural-product likeness (50k/class, 2048+MACCS, 2-seed, +np_superpool_v1 NP-Core table) =====
_NPX_ON = True
_NPX_RANK1 = True
_NPX_LAM, _NPX_GAMMA, _NPX_CLIP = 0.35, 1.5, 4.0
_NPX_LEAD_MAX, _NPX_ALT_MIN, _NPX_ALT_DEPTH = 0.02, 0.6, 5
_NPX_N = 50000
_NPX_CAP_S = 1200.0
_NPX_VERSION = "2.0.0"


def npx_featurizer():
    import numpy as np
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, Descriptors, MACCSkeys, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    HAL = {"F", "Cl", "Br", "I"}

    def feats(smi):
        try:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                return None
            Chem.RemoveStereochemistry(m)
            atoms = [a.GetSymbol() for a in m.GetAtoms()]
            heavy = max(1, m.GetNumHeavyAtoms())
            nC = atoms.count("C")
            d = [Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m), rdMolDescriptors.CalcFractionCSP3(m),
                 rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m),
                 rdMolDescriptors.CalcNumAliphaticRings(m), rdMolDescriptors.CalcNumHBD(m), rdMolDescriptors.CalcNumHBA(m),
                 rdMolDescriptors.CalcNumAmideBonds(m), rdMolDescriptors.CalcNumRotatableBonds(m), heavy,
                 atoms.count("N") / heavy, atoms.count("O") / heavy, atoms.count("S"), sum(a in HAL for a in atoms),
                 atoms.count("O") / max(1, nC), atoms.count("N") / max(1, nC),
                 len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False))]
            fp = np.asarray(gen.GetCountFingerprintAsNumPy(m), dtype=np.float32)
            mc = np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.float32)[:167]
            return np.concatenate([fp, mc, np.asarray(d, np.float32)])
        except Exception:
            return None
    return feats


def _npx_to_sparse(smis, feats, deadline=None):
    import time
    import numpy as np
    from scipy import sparse
    blocks, buf, ok = [], [], []
    for idx, s in enumerate(smis):
        f = feats(s)
        if f is not None:
            buf.append(f)
            ok.append(idx)
            if len(buf) >= 2000:
                blocks.append(sparse.csr_matrix(np.stack(buf)))
                buf.clear()
        if deadline is not None and idx % 2000 == 0 and time.monotonic() > deadline:
            raise TimeoutError("NPX featurisation over budget")
    if buf:
        blocks.append(sparse.csr_matrix(np.stack(buf)))
    X = sparse.vstack(blocks, format="csr") if blocks else sparse.csr_matrix((0, 2234), dtype=np.float32)
    return X, ok


def _npx_auc(y_true, y_score):
    import numpy as np
    yt, ys = np.asarray(y_true, dtype=np.int64), np.asarray(y_score, dtype=np.float64)
    pos = yt == 1
    np_, nn_ = int(pos.sum()), int((yt == 0).sum())
    if np_ == 0 or nn_ == 0:
        return 0.5
    ord_i = np.argsort(ys, kind="mergesort")
    rk = np.empty_like(ys)
    rk[ord_i] = np.arange(1, len(ys) + 1, dtype=np.float64)
    return float((rk[pos].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


def npx_train(train_path, inp, n=_NPX_N, trees=400, seeds=(0, 1), deadline=None, seed=0):
    import gc
    import time
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import lightgbm as lgb
    from scipy import sparse
    from pathlib import Path
    t0 = time.monotonic()
    npt = sorted(Path(inp).rglob("natural_products.parquet"), key=lambda p: len(str(p)))
    if not npt:
        raise FileNotFoundError("natural_products.parquet not found")
    nat = pd.read_parquet(npt[0], columns=["ik14", "smiles"]).dropna().drop_duplicates("ik14")
    tr = pq.read_table(train_path, columns=["ingest_lib", "inchikey14", "normalized_smiles"]).to_pandas()
    ex = tr[tr["ingest_lib"] == "enveda-np-examples"].drop_duplicates(["inchikey14"])
    ex_keys = set(ex["inchikey14"])

    table = set(nat["ik14"]) | ex_keys
    pool = sorted(Path(inp).rglob("pool_meta.parquet"), key=lambda p: len(str(p)))
    if pool:
        pm = pq.read_table(pool[0], columns=["key", "src"]).to_pandas()
        table |= set(pm.loc[pm["src"] >= 2, "key"])
    sp_hits = sorted(Path(inp).rglob("np_superpool_v1.parquet"), key=lambda p: len(str(p)))
    sp_np = None
    if sp_hits:
        sp = pd.read_parquet(sp_hits[0], columns=["scorer_key", "smiles", "is_np_core", "is_multicomponent"])
        sp_np = sp.loc[(sp["is_np_core"] == 1) & (~sp["is_multicomponent"].astype(bool)), ["scorer_key", "smiles"]].drop_duplicates("scorer_key")
        table |= set(sp_np["scorer_key"])

    lib_sets = tr.groupby("inchikey14")["ingest_lib"].agg(set)
    solo_syn = {k for k, ls in lib_sets.items() if (ls <= {"pluskal_ms2"} or ls <= {"drug_plus"}) and k not in table}
    syn = tr[((tr["ingest_lib"] == "enveda-180") | tr["inchikey14"].isin(solo_syn)) & ~tr["inchikey14"].isin(table)].drop_duplicates("inchikey14")

    nat_frames = [nat.loc[~nat["ik14"].isin(ex_keys), ["ik14", "smiles"]].rename(columns={"ik14": "k"})]
    if sp_np is not None:
        nat_frames.append(sp_np.loc[~sp_np["scorer_key"].isin(ex_keys), ["scorer_key", "smiles"]].rename(columns={"scorer_key": "k"}))
    nat_union = pd.concat(nat_frames).drop_duplicates("k")

    rng = np.random.default_rng(seed)
    pos = nat_union.sample(min(n + 2000, len(nat_union)), random_state=seed)["smiles"].tolist()
    neg = syn.sample(min(n + 2000, len(syn)), random_state=seed)["normalized_smiles"].tolist()
    ex_smis = ex["normalized_smiles"].tolist()
    del tr, nat, ex, sp_np, nat_union, syn, lib_sets
    gc.collect()
    feats = npx_featurizer()
    Xp, _ = _npx_to_sparse(pos, feats, deadline=deadline)
    Xn, _ = _npx_to_sparse(neg, feats, deadline=deadline)
    X = sparse.vstack([Xp, Xn], format="csr")
    y = np.concatenate([np.ones(Xp.shape[0]), np.zeros(Xn.shape[0])])
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    hold = min(4000, len(y) // 5)
    dtrain = lgb.Dataset(X[hold:], label=y[hold:])
    models = [
        lgb.train(
            {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 40,
             "feature_fraction": 0.4, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": sd, "n_jobs": 4, "verbose": -1},
            dtrain, num_boost_round=trees,
        )
        for sd in seeds
    ]
    p_hold = np.mean([m.predict(X[:hold]) for m in models], axis=0)
    auc = _npx_auc(y[:hold], p_hold)
    X_ex, _ = _npx_to_sparse(ex_smis, feats)
    ex_p = np.mean([m.predict(X_ex) for m in models], axis=0) if X_ex.shape[0] > 0 else np.array([])
    info = dict(
        train=int(len(y) - hold), auc_holdout=round(auc, 4), np_examples=int(len(ex_p)),
        np_examples_median_p=round(float(np.median(ex_p)), 3) if len(ex_p) else None,
        np_examples_share_p_gt_0_5=round(float((ex_p > 0.5).mean()), 3) if len(ex_p) else None,
        train_s=round(time.monotonic() - t0, 1), table_keys=len(table),
    )
    info["gate_ok"] = bool(auc >= 0.9 and len(ex_p) >= 50 and float(np.median(ex_p)) >= 0.6)
    return models, feats, table, info


def npx_reorder(cands, p, in_table, lam=_NPX_LAM, gamma=_NPX_GAMMA, rank1=_NPX_RANK1):
    import math
    n = len(cands)
    if n < 2:
        return list(cands)

    def logit(x):
        if x is None:
            return 0.0
        x = min(max(x, 1e-6), 1 - 1e-6)
        return max(-_NPX_CLIP, min(_NPX_CLIP, math.log(x / (1 - x))))
    order = list(range(n))
    if rank1 and p[0] is not None and p[0] < _NPX_LEAD_MAX and not in_table[0]:
        alt = [i for i in range(1, min(_NPX_ALT_DEPTH, n)) if in_table[i] and p[i] is not None and p[i] > _NPX_ALT_MIN]
        if alt:
            j = alt[0]
            order = [j, 0] + [i for i in range(1, n) if i != j]
    head, rest = order[0], order[1:]
    rest = sorted(rest, key=lambda i: (-(-gamma * math.log(i + 1) + lam * logit(p[i])), i))
    return [cands[head]] + [cands[i] for i in rest]


def npx_run(work, inp, pipeline_done, enabled=True, cap_s=_NPX_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_NPX_VERSION, status="started", lam=_NPX_LAM, rank1=_NPX_RANK1)
    target = Path(work) / "submission.csv"
    try:
        if not enabled:
            audit["status"] = "disabled"
        elif not pipeline_done:
            audit["status"] = "fast commit: original bytes kept"
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode("utf-8"), newline="")))
            if not rows or rows[0] != ["molecule_id", "smiles"]:
                raise ValueError("invalid submission header")
            lists = {r[0]: r[1].split(";") for r in rows[1:]}
            train = sorted(Path(inp).rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            models, feats, table, info = npx_train(train, inp, deadline=started + 0.7 * float(cap_s))
            audit.update(info)
            if not info["gate_ok"]:
                audit["status"] = "gate failed: original bytes kept"
            else:
                import numpy as np
                key = ex_keyer() if "ex_keyer" in globals() else None
                uniq = sorted({s for c in lists.values() for s in c})
                X_u, ok_i = _npx_to_sparse(uniq, feats, deadline=deadline)
                probs = np.mean([m.predict(X_u) for m in models], axis=0) if X_u.shape[0] > 0 else np.array([])
                P = {uniq[i]: float(pr) for i, pr in zip(ok_i, probs)}
                if key is None:
                    from rdkit import Chem
                    def key(s):
                        try:
                            m = Chem.MolFromSmiles(s); return Chem.MolToInchiKey(m)[:14] if m else None
                        except Exception:
                            return None
                output = {}
                for mid, cands in lists.items():
                    p = [None if s not in P else float(P[s]) for s in cands]
                    tab = [key(s) in table for s in cands]
                    output[mid] = npx_reorder(cands, p, tab)
                changed = sum(output[m] != lists[m] for m in lists)
                top1 = sum(output[m][0] != lists[m][0] for m in lists)
                audit.update(molecules=len(lists), changed_lists=changed, top1_changed=top1, scored=len(P), unscored=len(uniq) - len(P))
                if changed:
                    stream = io.StringIO(newline="")
                    w = csv.writer(stream, lineterminator="\n")
                    w.writerow(["molecule_id", "smiles"])
                    w.writerows((m, ";".join(output[m])) for m in lists)
                    after = stream.getvalue().encode("utf-8")
                    check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                    if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                        raise ValueError("candidate permutation check failed")
                    if target.read_bytes() != before:
                        raise RuntimeError("submission changed concurrently")
                    (Path(work) / "submission_pre_npx.csv").write_bytes(before)
                    tmp = target.with_name("submission.csv.npx_" + uuid.uuid4().hex)
                    with tmp.open("xb") as h:
                        h.write(after); h.flush(); os.fsync(h.fileno())
                    os.replace(tmp, target)
                audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "npx_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import time as _np_t, json as _np_json
    _np_left = 8.7 * 3600 - (_np_t.time() - float(globals().get("NB_T0", _np_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _np_left < 600:
            print("[npx] skipped: session time guard, %.0f s left" % _np_left, flush=True)
        else:
            _np_audit = npx_run(str(ROOT), str(INPUT), True, enabled=_NPX_ON, cap_s=min(_NPX_CAP_S, _np_left - 300))
            print("[npx]", _np_json.dumps(_np_audit), flush=True)
    else:
        try:
            _np_t0 = _np_t.monotonic()
            assert npx_reorder(list("abc"), [0.9, 0.9, 0.9], [False]*3) == list("abc")
            assert npx_reorder(list("abc"), [0.005, 0.8, 0.9], [False, True, True]) == ["b", "c", "a"]
            assert npx_reorder(list("abc"), [0.005, 0.8, 0.9], [False, False, True]) == ["c", "b", "a"]
            assert npx_reorder(list("abc"), [0.05, 0.9, 0.1], [False, True, True])[0] == "a"
            _np_train = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _, _, _np_tab, _np_info = npx_train(_np_train, INPUT, n=4000, trees=60, seeds=(0,))
            assert _np_info["gate_ok"] and _np_info["table_keys"] > 600000, _np_info
            print("[npx] commit dry run ok:", _np_json.dumps(_np_info), "| %.1f s" % (_np_t.monotonic() - _np_t0), flush=True)
        except Exception as _np_exc:
            print("[npx] commit dry run FAILED:", repr(_np_exc)[:400], flush=True)
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads((SRC_DIR / SRC_NB).read_text(encoding="utf-8"))
    meta = json.loads((SRC_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    # 1. Patch Cell 42 (NPX -> NPX 2.0)
    npx_idx = next(i for i, c in enumerate(nb["cells"]) if "npx_audit.json" in "".join(c.get("source", [])))
    ast.parse(NPX2_CELL)
    nb["cells"][npx_idx]["source"] = [line + "\n" for line in NPX2_CELL.splitlines()]

    # 2. Patch Cell 44 (E180X 1.1 -> E180X 1.2: expand `natural` set with np_superpool_v1 is_np_core)
    ex_idx = next(i for i, c in enumerate(nb["cells"]) if "e180x_audit.json" in "".join(c.get("source", [])))
    ex_src = "".join(nb["cells"][ex_idx]["source"])
    anchor = '        found.append("natural_products")'
    assert anchor in ex_src, "Could not locate E180X natural set anchor"
    patch_ex = (
        anchor
        + '\n    sp = find("np_superpool_v1.parquet")'
        + '\n    if sp is not None:'
        + '\n        sp_df = pq.read_table(sp, columns=["scorer_key", "is_np_core", "is_multicomponent"]).to_pandas()'
        + '\n        nat |= set(sp_df.loc[(sp_df["is_np_core"] == 1) & (~sp_df["is_multicomponent"].astype(bool)), "scorer_key"])'
        + '\n        found.append("np_superpool_v1")'
    )
    ex_src = ex_src.replace(anchor, patch_ex, 1)
    ast.parse(ex_src)
    nb["cells"][ex_idx]["source"] = [line + "\n" for line in ex_src.splitlines()]

    for c in nb["cells"]:
        if c.get("cell_type") == "markdown":
            first_line = next((l for l in c.get("source", []) if l.strip()), "# Section\n")
            c["source"] = [first_line if first_line.endswith("\n") else first_line + "\n"]
        elif c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
            src = "".join(c.get("source", []))
            if src.strip():
                ast.parse(src)

    out_nb_p = OUT_DIR / OUT_NB
    out_nb_p.write_text(json.dumps(nb, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    meta["id"] = NEW_ID
    meta["title"] = NEW_TITLE
    meta["code_file"] = OUT_NB
    ds = list(meta.get("dataset_sources", []))
    for d in ADD_DATASETS:
        if d not in ds:
            ds.append(d)
    meta["dataset_sources"] = ds
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    sz = out_nb_p.stat().st_size
    assert sz < 1_048_576, f"Notebook too large: {sz} bytes"
    print(f"[build] Built {out_nb_p} ({sz} bytes, npx_idx={npx_idx}, ex_idx={ex_idx})")


if __name__ == "__main__":
    main()
