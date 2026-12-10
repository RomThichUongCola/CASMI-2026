"""Build CASMI-2026 submission notebook with APRIOR 2.0 (6-adduct NP-calibrated) + post-E180X UNIQ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

APRIOR2_CELL = r'''# ===== Ours: APRIOR 2.0 - 6-adduct NP-calibrated adduct-pattern prior =====
# Upgrades APRIOR 1.0 (4 adducts on enveda-180 only) by:
# 1. Adding [M+NH4]+ (14.4% on enveda-np-examples vs 0.86% on enveda-180) and [M-H2O+H]+ (8.8% vs 0.0%)
#    trained on mode-conditioned (has_pos) non-enveda-180 NP libraries.
# 2. Mixing enveda-180 + dual-mode NP libraries for [M+H]+ and [M+CH2O2-H]- (+0.168 / +0.033 held-out AUC).
# 3. Using sparse float32 feat_v2 (2048 Morgan count + 167 MACCS + 22 SMARTS + 19 descriptors) & native lgb.train.
# 4. Holding out all 250 enveda-np-examples as a strict fail-closed validation gate.
_AP_ON = True
_AP_LAM = 0.5            # weight of the pattern log-likelihood
_AP_GAMMA = 1.5          # position prior of the incoming list: -GAMMA * ln(rank)
_AP_KEEP1 = True         # True: rank 1 never changes (ranks 2-25 re-ordered only)
_AP_PROTECT = True       # with KEEP1 False: leaders backed by library evidence keep rank 1
_AP_PROTECT_LIB = 0.90   # pipeline library match (frozen_candidate_evidence.library_max) that protects a leader
_AP_N_TRAIN = 60000      # enveda-180 molecules used for training (seeded sample)
_AP_TREES = 300
_AP_CAP_S = 1500.0
_AP_CLIP = 1e-3
_AP_VERSION = "2.0.0"
_AP_TA = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+", "[M+Cl]-")
_AP_OBS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+")
_AP_POS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+"}
_AP_NEG = {"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
_AP_BOTH_LIBS = {"pluskal_ms2", "mona", "riken", "massbank", "msdial", "gnps"}
_AP_NH4_LIBS = {"mona", "riken", "msdial", "gnps", "spectraverse"}
_AP_H2O_LIBS = {"msdial", "riken", "gnps", "mona", "pluskal_ms2"}
_AP_SMARTS = {
    "cooh": "[CX3](=O)[OX2H1]", "phenol": "c[OX2H1]", "sulfo": "S(=O)(=O)[OH]", "phos": "P(=O)[OH]",
    "amine_basic": "[NX3;H2,H1,H0;!$(NC=O);!$(N-a);!$(N-S(=O)=O);!$(N-C=N)]", "aniline": "[NX3;H2,H1;$(N-a)]",
    "pyridine": "[nX2]", "amide": "C(=O)[NX3]", "imidazole": "c1ncc[nH]1", "guan": "NC(=N)N",
    "ester": "[CX3](=O)[OX2][#6]", "lactone": "[C;R](=O)[O;R]", "glyco": "[OX2H][CX4][CX4][OX2H]", "enol": "[OX2H]C=C",
    "oh_any": "[OX2H]", "nh_any": "[#7;!H0]", "quat": "[N+;!$(N=O);!$(N-[O-])]", "nitro": "[N+](=O)[O-]", "thiol": "[SX2H]",
    "carbonyl": "[CX3]=O", "halogen": "[Cl,Br,I]",
    "acid_any": "[$([CX3](=O)[OX2H1]),$(S(=O)(=O)[OH]),$(P(=O)[OH]),$(c[OX2H1])]",
}


def _ap_roc_auc(y_true, y_score):
    import numpy as np
    from scipy.stats import rankdata
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _ap_featurizer():
    import numpy as np
    from scipy import sparse
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    pats = [Chem.MolFromSmarts(v) for v in _AP_SMARTS.values()]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    sm_off = 2048 + 167
    d_off = sm_off + len(pats)
    dim = d_off + 19

    def feat_matrix(smiles_list, deadline=None):
        import time
        rows, cols, vals = [], [], []
        ok = np.zeros(len(smiles_list), dtype=bool)
        for idx, smi in enumerate(smiles_list):
            if deadline is not None and (idx & 2047) == 0 and time.monotonic() > deadline:
                raise TimeoutError("APRIOR 2.0 featurisation over budget")
            try:
                m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
            except Exception:
                m = None
            if m is None:
                continue
            ok[idx] = True
            fp = gen.GetCountFingerprintAsNumPy(m)
            for k in np.flatnonzero(fp):
                rows.append(idx); cols.append(int(k)); vals.append(float(fp[k]))
            mk = MACCSkeys.GenMACCSKeys(m)
            for b in mk.GetOnBits():
                rows.append(idx); cols.append(2048 + int(b)); vals.append(1.0)
            for j, p in enumerate(pats):
                cnt = len(m.GetSubstructMatches(p))
                if cnt:
                    rows.append(idx); cols.append(sm_off + j); vals.append(float(cnt))
            n_heavy = float(m.GetNumHeavyAtoms())
            n_c = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C"))
            n_n = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "N"))
            n_o = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "O"))
            n_s = float(sum(1 for a in m.GetAtoms() if a.GetSymbol() == "S"))
            denom_c = max(n_c, 1.0)
            dv_list = [
                Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
                float(rdMolDescriptors.CalcNumHBD(m)), float(rdMolDescriptors.CalcNumHBA(m)),
                float(rdMolDescriptors.CalcNumAromaticRings(m)), n_heavy, n_n, n_o, n_s,
                float(Chem.GetFormalCharge(m)),
                float(rdMolDescriptors.CalcFractionCSP3(m)), float(rdMolDescriptors.CalcNumRings(m)),
                float(rdMolDescriptors.CalcNumAliphaticRings(m)), float(rdMolDescriptors.CalcNumRotatableBonds(m)),
                float(Descriptors.MolMR(m)), float(Descriptors.ExactMolWt(m)),
                n_o / denom_c, n_n / denom_c,
            ]
            for j, dv in enumerate(dv_list):
                if dv != 0.0 and np.isfinite(dv):
                    rows.append(idx); cols.append(d_off + j); vals.append(float(dv))
        mat = sparse.csr_matrix(
            (np.asarray(vals, np.float32), (np.asarray(rows, np.int32), np.asarray(cols, np.int32))),
            shape=(len(smiles_list), dim), dtype=np.float32,
        )
        return mat, ok
    return feat_matrix


def ap_train(train_path, n_train=_AP_N_TRAIN, trees=_AP_TREES, deadline=None, seed=0):
    """Stream train.parquet, train 6-adduct APRIOR 2.0 models, and verify held-out enveda-np-examples gate."""
    import time
    from collections import defaultdict
    import numpy as np
    import pyarrow.parquet as pq
    import lightgbm as lgb

    t0 = time.monotonic()
    pf = pq.ParquetFile(train_path)
    ex_smi, ex_adds = {}, defaultdict(set)
    e180_smi, e180_adds = {}, defaultdict(set)
    both_adds = defaultdict(set)
    nh4_adds = defaultdict(set)
    h2o_adds = defaultdict(set)
    other_smi = {}
    wanted_set = set(_AP_TA)

    for rg in range(pf.num_row_groups):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("APRIOR 2.0 streaming over budget")
        tbl = pf.read_row_group(rg, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
        for lib, ik, smi, add in zip(
            tbl.column("ingest_lib").to_pylist(),
            tbl.column("inchikey14").to_pylist(),
            tbl.column("normalized_smiles").to_pylist(),
            tbl.column("adduct").to_pylist(),
        ):
            if not ik or not smi or not add:
                continue
            if lib == "enveda-np-examples":
                ex_smi[ik] = smi
                if add in wanted_set:
                    ex_adds[ik].add(add)
            elif lib == "enveda-180":
                e180_smi.setdefault(ik, smi)
                if add in wanted_set:
                    e180_adds[ik].add(add)
            else:
                if add not in wanted_set:
                    continue
                other_smi.setdefault(ik, smi)
                if lib in _AP_BOTH_LIBS:
                    both_adds[ik].add(add)
                if lib in _AP_NH4_LIBS:
                    nh4_adds[ik].add(add)
                if lib in _AP_H2O_LIBS:
                    h2o_adds[ik].add(add)

    ex_keys = sorted(ex_smi.keys())
    holdout = set(ex_keys)
    rng = np.random.default_rng(seed)

    def _sample(keys_iter, cap):
        arr = np.array(sorted(keys_iter - holdout))
        if len(arr) > cap:
            arr = arr[rng.permutation(len(arr))[:cap]]
        return [str(x) for x in arr]

    scale = max(1, int(n_train)) / 60000.0
    cap_ob = max(500, int(round(25000 * scale)))
    cap_pos = max(1000, int(round(40000 * scale)))

    k_e180 = _sample(set(e180_smi.keys()), int(n_train))
    k_ob = _sample({k for k, a in both_adds.items() if (a & _AP_POS) and (a & _AP_NEG)}, cap_ob)
    k_nh4 = _sample({k for k, a in nh4_adds.items() if (a & _AP_POS)}, cap_pos)
    k_h2o = _sample({k for k, a in h2o_adds.items() if (a & _AP_POS)}, cap_pos)

    # Deduplicated SMILES union
    pool_smis = {}
    for k in k_e180:
        pool_smis[e180_smi[k]] = 1
    for k in k_ob + k_nh4 + k_h2o:
        pool_smis[other_smi[k]] = 1
    for k in ex_keys:
        pool_smis[ex_smi[k]] = 1
    all_smis = sorted(pool_smis.keys())
    smi_idx = {s: i for i, s in enumerate(all_smis)}

    feat_fn = _ap_featurizer()
    X_all, ok_all = feat_fn(all_smis, deadline=deadline)

    def _valid_indices(ks, smap):
        idxs, kept = [], []
        for k in ks:
            i = smi_idx[smap[k]]
            if ok_all[i]:
                idxs.append(i); kept.append(k)
        return np.asarray(idxs, np.int32), kept

    i_e180, k_e180 = _valid_indices(k_e180, e180_smi)
    i_ob, k_ob = _valid_indices(k_ob, other_smi)
    i_nh4, k_nh4 = _valid_indices(k_nh4, other_smi)
    i_h2o, k_h2o = _valid_indices(k_h2o, other_smi)
    i_ex, k_ex = _valid_indices(ex_keys, ex_smi)

    i_mix = np.concatenate([i_e180, i_ob])
    k_mix = k_e180 + k_ob
    mix_adds = {**e180_adds, **{k: both_adds[k] for k in k_ob}}

    pool_spec = {
        "[M+H]+": (i_mix, k_mix, mix_adds),
        "[M-H]-": (i_e180, k_e180, e180_adds),
        "[M+CH2O2-H]-": (i_mix, k_mix, mix_adds),
        "[M+Na]+": (i_e180, k_e180, e180_adds),
        "[M+NH4]+": (i_nh4, k_nh4, nh4_adds),
        "[M-H2O+H]+": (i_h2o, k_h2o, h2o_adds),
    }

    models, ex_aucs, train_rates = [], {}, []
    lgb_params = {
        "objective": "binary", "learning_rate": 0.05, "num_leaves": 63,
        "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1,
        "colsample_bytree": 0.5, "seed": seed, "num_threads": 4, "verbose": -1,
    }
    for a in _AP_OBS:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("APRIOR 2.0 training over budget")
        tr_i, tr_k, tr_map = pool_spec[a]
        y = np.array([1.0 if a in tr_map.get(k, ()) else 0.0 for k in tr_k], dtype=np.float32)
        train_rates.append(round(float(y.mean()), 4))
        ds = lgb.Dataset(X_all[tr_i], label=y, free_raw_data=False)
        m = lgb.train(lgb_params, ds, num_boost_round=trees)
        models.append(m)
        if len(i_ex):
            p_ex = m.predict(X_all[i_ex])
            y_ex = np.array([1 if a in ex_adds[k] else 0 for k in k_ex], dtype=np.int32)
            ex_aucs[a] = round(_ap_roc_auc(y_ex, p_ex), 4)

    mean_ex_auc = round(float(np.nanmean(list(ex_aucs.values()))), 4) if ex_aucs else 0.0
    if int(n_train) >= 10000 and ex_aucs:
        assert mean_ex_auc >= 0.78, f"APRIOR 2.0 gate failed: mean_ex_auc={mean_ex_auc}"
        assert ex_aucs.get("[M-H]-", 0.0) >= 0.80, ex_aucs
        assert ex_aucs.get("[M+CH2O2-H]-", 0.0) >= 0.85, ex_aucs
        assert ex_aucs.get("[M+NH4]+", 0.0) >= 0.80, ex_aucs
        assert ex_aucs.get("[M-H2O+H]+", 0.0) >= 0.78, ex_aucs

    info = dict(
        version=_AP_VERSION, n_e180=len(k_e180), n_ob=len(k_ob), n_nh4=len(k_nh4), n_h2o=len(k_h2o),
        train_rates=train_rates, ex_holdout_n=len(k_ex), ex_aucs=ex_aucs, mean_ex_auc=mean_ex_auc,
        engine="lightgbm", train_s=round(time.monotonic() - t0, 1),
    )
    return models, info


def ap_loglik(models, feat_fn, smiles_list, observed):
    """Log-likelihood of the observed pattern (dict adduct -> bool over _AP_OBS) for each candidate SMILES."""
    import numpy as np
    X, ok = feat_fn(smiles_list)
    if not np.any(ok):
        return [None] * len(smiles_list)
    P = np.clip(np.stack([m.predict(X) for m in models], axis=1), _AP_CLIP, 1.0 - _AP_CLIP)
    y = np.array([float(observed[a]) for a in _AP_OBS], np.float64)
    ll = (y[None, :] * np.log(P) + (1.0 - y[None, :]) * np.log(1.0 - P)).sum(1)
    return [float(v) if o else None for v, o in zip(ll, ok)]


def ap_rerank(candidates, ll, lam=_AP_LAM, gamma=_AP_GAMMA, keep1=_AP_KEEP1):
    """Stable re-order by -gamma*ln(rank) + lam*loglik. Candidates without a log-likelihood get the list's median."""
    import math
    known = sorted(v for v in ll if v is not None)
    if not known:
        return list(candidates)
    med = known[len(known) // 2]
    score = [-gamma * math.log(i + 1) + lam * (v if v is not None else med) for i, v in enumerate(ll)]
    order = sorted(range(len(candidates)), key=lambda i: (-score[i], i))
    if keep1:
        order = [0] + [i for i in order if i != 0]
    return [candidates[i] for i in order]


def ap_run(work, inp, pipeline_done, enabled=True, cap_s=_AP_CAP_S):
    import csv, io, json, os, time, uuid
    from pathlib import Path
    started = time.monotonic()
    audit = dict(version=_AP_VERSION, status="started", lam=_AP_LAM, gamma=_AP_GAMMA, keep1=_AP_KEEP1, n_train=_AP_N_TRAIN)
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

            def locate(name):
                files = sorted(Path(inp).rglob(name), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))
                if not files:
                    raise FileNotFoundError(name + " absent")
                return files[0]
            import pandas as pd
            test = pd.read_parquet(locate("test.parquet"), columns=["molecule_id", "adduct"])
            seen = test.groupby(test["molecule_id"].astype(str))["adduct"].agg(lambda s: set(map(str, s)))
            models, info = ap_train(locate("train.parquet"), deadline=deadline)
            audit.update(info)
            feat_fn = _ap_featurizer()

            # Batch-featurize all unique candidate SMILES once for speed
            uniq_smis = sorted({s for mid, cands in lists.items() if mid in seen and (seen[mid] & set(_AP_TA)) for s in cands})
            smi_to_probs = {}
            if uniq_smis:
                import numpy as np
                X_u, ok_u = feat_fn(uniq_smis, deadline=deadline)
                P_u = np.clip(np.stack([m.predict(X_u) for m in models], axis=1), _AP_CLIP, 1.0 - _AP_CLIP)
                for idx, s in enumerate(uniq_smis):
                    smi_to_probs[s] = P_u[idx] if ok_u[idx] else None

            protected = set()
            if _AP_PROTECT and not _AP_KEEP1:
                pre = Path(work) / "submission_pre_apex_extlib.csv"
                if pre.is_file():
                    prow = list(csv.reader(io.StringIO(pre.read_text(encoding="utf-8"), newline="")))[1:]
                    pre_lead = {r[0]: r[1].split(";")[0] for r in prow if len(r) == 2}
                    apex = {m for m in lists if m in pre_lead and pre_lead[m] != lists[m][0]}
                    protected |= apex
                    audit["protected_apex"] = len(apex)
                ev = Path(work) / "frozen_candidate_evidence.parquet"
                if ev.is_file():
                    lib = pd.read_parquet(ev, columns=["molecule_id", "library_max"])
                    lib = lib.groupby(lib["molecule_id"].astype(str))["library_max"].max()
                    strong = {m for m, v in lib.items() if m in lists and float(v) >= _AP_PROTECT_LIB}
                    protected |= strong
                    audit["protected_lib"] = len(strong)
                audit["protected"] = len(protected)

            import numpy as np
            output, moved_top1, scored = {}, 0, 0
            for mid, cands in lists.items():
                if time.monotonic() > deadline:
                    raise TimeoutError("APRIOR 2.0 time budget exhausted")
                if mid not in seen or not (seen[mid] & set(_AP_TA)):
                    output[mid] = cands
                    continue
                y = np.array([1.0 if a in seen[mid] else 0.0 for a in _AP_OBS], dtype=np.float64)
                ll = []
                for s in cands:
                    p = smi_to_probs.get(s)
                    if p is None:
                        ll.append(None)
                    else:
                        ll.append(float((y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).sum()))
                output[mid] = ap_rerank(cands, ll, keep1=_AP_KEEP1 or mid in protected)
                scored += 1
                moved_top1 += output[mid][0] != cands[0]
            changed = sum(output[m] != lists[m] for m in lists)
            audit.update(molecules=len(lists), scored=scored, changed_lists=changed, top1_changed=moved_top1)
            if changed:
                stream = io.StringIO(newline="")
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["molecule_id", "smiles"])
                writer.writerows((m, ";".join(output[m])) for m in lists)
                after = stream.getvalue().encode("utf-8")
                check = {r[0]: r[1].split(";") for r in list(csv.reader(io.StringIO(after.decode("utf-8"), newline="")))[1:]}
                if list(check) != list(lists) or any(sorted(check[m]) != sorted(lists[m]) for m in lists):
                    raise ValueError("candidate permutation check failed")
                if target.read_bytes() != before:
                    raise RuntimeError("submission changed concurrently")
                (Path(work) / "submission_pre_aprior.csv").write_bytes(before)
                tmp = target.with_name("submission.csv.aprior_" + uuid.uuid4().hex)
                with tmp.open("xb") as handle:
                    handle.write(after)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
            audit["status"] = "applied"
    except Exception as error:
        audit.update(status="failed closed: original bytes kept", exception=repr(error)[:500])
    audit["elapsed_s"] = round(time.monotonic() - started, 1)
    try:
        (Path(work) / "aprior_audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    except Exception:
        pass
    return audit


if "ROOT" in globals():
    import time as _ap_t, json as _ap_json
    _ap_left = 8.7 * 3600 - (_ap_t.time() - float(globals().get("NB_T0", _ap_t.time())))
    if bool(globals().get("PIPELINE_DONE")):
        if _ap_left < 600:
            print("[aprior] skipped: session time guard, %.0f s left" % _ap_left, flush=True)
        else:
            _ap_audit = ap_run(str(ROOT), str(INPUT), True, enabled=_AP_ON, cap_s=min(_AP_CAP_S, _ap_left - 300))
            print("[aprior]", _ap_json.dumps(_ap_audit), flush=True)
    else:
        try:
            _ap_t0 = _ap_t.monotonic()
            assert ap_rerank(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=False) == ["B", "C", "A"]
            assert ap_rerank(["A", "B", "C"], [-3.0, -0.1, -0.2], lam=1.0, gamma=1.5, keep1=True) == ["A", "B", "C"]
            assert ap_rerank(["A", "B", "C"], [-0.5, -0.1, -0.2], lam=0.5, gamma=1.5, keep1=False) == ["A", "B", "C"]
            assert ap_rerank(["A", "B"], [None, None]) == ["A", "B"]
            _ap_train = sorted(INPUT.rglob("train.parquet"), key=lambda p: ("mass-spectra" not in str(p).lower(), len(str(p))))[0]
            _ap_models, _ap_info = ap_train(_ap_train, n_train=3000, trees=50)
            import pandas as _ap_pd
            _ap_test = _ap_pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "adduct"])
            _ap_seen = _ap_test.groupby(_ap_test["molecule_id"].astype(str))["adduct"].agg(lambda s: set(map(str, s)))
            _ap_f = _ap_featurizer()
            _ap_ll = [ap_loglik(_ap_models, _ap_f, ["CC(=O)O", "CCOC(C)=O", "OCC(O)CO", "c1ccccc1O"],
                                {a: (a in _ap_seen[m]) for a in _AP_OBS}) for m in list(_ap_seen.index)[:20]]
            assert all(len(v) == 4 and all(x is not None for x in v) for v in _ap_ll), _ap_ll[:2]
            print("[aprior] commit dry run ok:", _ap_json.dumps(_ap_info), "| %d molecules scored | %.1f s"
                  % (len(_ap_ll), _ap_t.monotonic() - _ap_t0), flush=True)
        except Exception as _ap_exc:
            print("[aprior] commit dry run FAILED:", repr(_ap_exc)[:400], flush=True)
'''


def _find_cell_idx(cells: list[dict], marker: str) -> int:
    for i, c in enumerate(cells):
        src = "".join(c.get("source", []))
        if marker in src:
            return i
    raise KeyError(f"Marker not found: {marker}")


def build_notebook(base: str, out_dir: Path) -> Path:
    if base == "0505":
        src_nb = Path("kaggle/submit-0505-nistclean/enveda-casmi-stack-npx-e180x-1-1-lb-0-505.ipynb")
        src_meta = Path("kaggle/submit-0505-nistclean/kernel-metadata.json")
        slug = "nguynhucng/casmi26-0505-aprior2"
        title = "CASMI26 0505 APRIOR2 UNIQ"
        nb_name = "casmi26-0505-aprior2.ipynb"
    elif base == "npx2":
        src_nb = Path("kaggle/submit-0505-npx2-e180x12/casmi26-0505-npx2-e180x12.ipynb")
        src_meta = Path("kaggle/submit-0505-npx2-e180x12/kernel-metadata.json")
        slug = "nguynhucng/casmi26-0505-npx2-aprior2"
        title = "CASMI26 0505 NPX2 E180X12 APRIOR2"
        nb_name = "casmi26-0505-npx2-aprior2.ipynb"
    else:
        raise ValueError(f"Unsupported base: {base}")

    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # 1. Replace APRIOR cell (Cell 38)
    ap_idx = _find_cell_idx(cells, "def ap_train(")
    cells[ap_idx]["source"] = [line + "\n" for line in APRIOR2_CELL.splitlines()]
    if cells[ap_idx]["source"]:
        cells[ap_idx]["source"][-1] = cells[ap_idx]["source"][-1].rstrip("\n")

    # 2. Move UNIQ markdown+code cells AFTER E180X code cell
    uq_code_idx = _find_cell_idx(cells, "_UNIQ_NOTEBOOK = True")
    uq_md_idx = uq_code_idx - 1
    if uq_md_idx >= 0 and cells[uq_md_idx]["cell_type"] == "markdown" and "UNIQ" in "".join(cells[uq_md_idx]["source"]):
        move_idxs = {uq_md_idx, uq_code_idx}
        uq_pair = [cells[uq_md_idx], cells[uq_code_idx]]
    else:
        move_idxs = {uq_code_idx}
        uq_pair = [cells[uq_code_idx]]

    # Remove UNIQ pair, then insert right after E180X code cell
    remaining = [c for idx, c in enumerate(cells) if idx not in move_idxs]
    e180x_idx = _find_cell_idx(remaining, "_EX_ON")
    assert remaining[e180x_idx]["cell_type"] == "code"
    nb["cells"] = remaining[: e180x_idx + 1] + uq_pair + remaining[e180x_idx + 1 :]

    # Verify final overlay ordering
    final_cells = nb["cells"]
    p_ap = _find_cell_idx(final_cells, '_AP_VERSION = "2.0.0"')
    p_npx = _find_cell_idx(final_cells, "_NPX_")
    p_e180x = _find_cell_idx(final_cells, "_EX_ON")
    p_uniq = _find_cell_idx(final_cells, "_UNIQ_NOTEBOOK = True")
    assert p_ap < p_npx < p_e180x < p_uniq, (p_ap, p_npx, p_e180x, p_uniq)

    for c in final_cells:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None

    out_dir.mkdir(parents=True, exist_ok=True)
    out_nb = out_dir / nb_name
    nb_bytes = json.dumps(nb, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook too large: {len(nb_bytes)} bytes"
    out_nb.write_bytes(nb_bytes)

    meta = json.loads(src_meta.read_text(encoding="utf-8"))
    meta["id"] = slug
    meta["title"] = title
    meta["code_file"] = nb_name
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[build] base={base} -> {out_nb} ({len(nb_bytes):,} bytes < 1 MiB) | order: APRIOR2({p_ap}) < NPX({p_npx}) < E180X({p_e180x}) < UNIQ({p_uniq})")
    return out_nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=("0505", "npx2"), default="0505")
    ap.add_argument("--out-dir", type=Path, default=Path("kaggle/submit-0505-aprior2"))
    args = ap.parse_args()
    build_notebook(args.base, args.out_dir)


if __name__ == "__main__":
    main()
