"""Build clean (NO_PPM_NO_DESC) Union >25 candidate feature table for 400-mol zero-leak offline val.

Sources (all from stage_cache_0512/, zero leakage):
  - All 14 stage-boundary submission*.csv files (rank, reciprocal rank, presence count)
  - vt_lists.json (fz, prior, s, pc, nb, ps, sn, tower_fz, n_window, best_pool_fz, pool_fz_mean, n_pool)
  - frozen_candidate_evidence.parquet (library_max, proxy_gl, ice, gl, main_rank, prefusion_rank, engine2_rank, pubchem_rank)
  - Structural consensus (Morgan r=2 Tanimoto similarity weighted by stage consensus / VT / ICE / GL, Murcko scaffold frequency, formula frequency)

Strictly NO precursor_mz / ppm / molecular descriptors (to guarantee zero synthetic-vs-timsTOF leak).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def _ik14(s: str) -> str:
    m = Chem.MolFromSmiles(s)
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def _mol_info(s: str):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return "", "", "", None
    try:
        ik = Chem.MolToInchiKey(m)[:14]
        fm = rdMolDescriptors.CalcMolFormula(m)
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        return ik, fm, sc, fp
    except Exception:
        return "", "", "", None


def main() -> None:
    t0 = time.time()
    val_dir = Path("artifacts/offline_pipeline_val")
    sc_dir = val_dir / "stage_cache_0512"
    gt = pd.read_parquet(val_dir / "ground_truth.parquet")
    ev = pd.read_parquet(sc_dir / "frozen_candidate_evidence.parquet")
    vt = json.loads((sc_dir / "vt_lists.json").read_text())

    gt_map = {str(r.molecule_id): (str(r.class_label), str(r.inchikey14)[:14]) for r in gt.itertuples(index=False)}

    # Load all stage CSVs
    csv_files = sorted(sc_dir.glob("submission*.csv"))
    stage_names = [p.stem for p in csv_files]
    stage_ranks: dict[str, dict[str, dict[str, int]]] = {mid: {} for mid in gt_map}
    for p, st_name in zip(csv_files, stage_names):
        df = pd.read_csv(p)
        for r in df.itertuples(index=False):
            mid = str(r.molecule_id)
            if mid not in stage_ranks:
                continue
            for rk, s in enumerate(str(r.smiles).split(";"), 1):
                s = s.strip()
                if not s:
                    continue
                stage_ranks[mid].setdefault(s, {})[st_name] = rk

    # Index evidence parquet by (molecule_id, smiles) and (molecule_id, metric_key)
    ev_by_smi = {}
    ev_by_key = {}
    mol_lib_max = {}
    for r in ev.itertuples(index=False):
        mid = str(r.molecule_id)
        lm = float(r.library_max) if pd.notna(r.library_max) else 0.0
        mol_lib_max[mid] = max(mol_lib_max.get(mid, 0.0), lm)
        rec = {
            "ev_lib_max": lm,
            "ev_proxy_gl": float(r.proxy_gl) if pd.notna(r.proxy_gl) else np.nan,
            "ev_ice": float(r.ice) if pd.notna(r.ice) else np.nan,
            "ev_gl": float(r.gl) if pd.notna(r.gl) else np.nan,
            "ev_main_rk": float(r.main_rank) if pd.notna(r.main_rank) else 999.0,
            "ev_prefus_rk": float(r.prefusion_rank) if pd.notna(r.prefusion_rank) else 999.0,
            "ev_eng2_rk": float(r.engine2_rank) if pd.notna(r.engine2_rank) else 999.0,
            "ev_pc_rk": float(r.pubchem_rank) if pd.notna(r.pubchem_rank) else 999.0,
            "ev_base_rk": float(r.baseline_rank) if pd.notna(r.baseline_rank) else 999.0,
        }
        ev_by_smi[(mid, str(r.smiles).strip())] = rec
        mk = str(r.metric_key)[:14] if pd.notna(r.metric_key) else ""
        if mk:
            ev_by_key[(mid, mk)] = rec

    # Index VT lists
    vt_by_smi: dict[tuple[str, str], dict] = {}
    vt_mol_meta: dict[str, dict] = {}
    for mid, obj in vt.items():
        if mid not in gt_map:
            continue
        vt_mol_meta[mid] = {
            "vt_n_window": float(obj.get("n_window", 0) or 0),
            "vt_fz_mean": float(obj.get("fz_mean", 0.0) or 0.0),
            "vt_fz_sd": float(obj.get("fz_sd", 1.0) or 1.0),
            "vt_n_in_pool": float(obj.get("n_in_pool", 0) or 0),
            "vt_best_pool_fz": float(obj.get("best_pool_fz", 0.0) or 0.0),
            "vt_pool_fz_mean": float(obj.get("pool_fz_mean", 0.0) or 0.0),
            "vt_n_pool": float(obj.get("n_pool", 0) or 0),
        }
        smis = obj.get("smiles", [])
        keys = obj.get("keys", [""] * len(smis))
        t_keys = obj.get("tower_keys", [])
        t_fz = obj.get("tower_fz", [])
        t_map = {str(k)[:14]: float(v) for k, v in zip(t_keys, t_fz)} if t_keys and t_fz else {}
        for i, s in enumerate(smis):
            s = str(s).strip()
            if not s:
                continue
            stage_ranks[mid].setdefault(s, {})
            k14 = str(keys[i])[:14] if i < len(keys) else ""
            rec = {"vt_rk": float(i + 1), "vt_in": 1.0}
            for fld in ("fz", "prior", "s", "pc", "nb", "ps", "sn"):
                arr = obj.get(fld, [])
                rec[f"vt_{fld}"] = float(arr[i]) if (isinstance(arr, list) and i < len(arr) and arr[i] is not None) else np.nan
            rec["vt_tower_fz"] = t_map.get(k14, np.nan)
            vt_by_smi[(mid, s)] = rec

    # Deduplicate by inchikey14 per molecule (keeping best-ranked canonical SMILES)
    rows = []
    mol_cache = {}
    for mid, (cls, gt_ik) in gt_map.items():
        cands_raw = stage_ranks[mid]
        by_ik: dict[str, tuple[str, dict[str, int]]] = {}
        for s, st_d in cands_raw.items():
            if s not in mol_cache:
                mol_cache[s] = _mol_info(s)
            ik, fm, sc, fp = mol_cache[s]
            if not ik:
                continue
            cur_rk = st_d.get("submission", 999)
            if ik not in by_ik:
                by_ik[ik] = (s, dict(st_d))
            else:
                prev_s, prev_d = by_ik[ik]
                merged = dict(prev_d)
                for k_st, v_rk in st_d.items():
                    if k_st not in merged or v_rk < merged[k_st]:
                        merged[k_st] = v_rk
                best_s = s if cur_rk < prev_d.get("submission", 999) else prev_s
                by_ik[ik] = (best_s, merged)

        # Build per-molecule candidate records & compute structural consensus
        cand_items = []
        for ik, (s, st_d) in by_ik.items():
            _, fm, sc, fp = mol_cache[s]
            ev_r = ev_by_smi.get((mid, s)) or ev_by_key.get((mid, ik)) or {}
            vt_r = vt_by_smi.get((mid, s), {})
            rrf_all = sum(1.0 / (10.0 + rk) for rk in st_d.values())
            cand_items.append((ik, s, fm, sc, fp, st_d, ev_r, vt_r, rrf_all))

        n_c = len(cand_items)
        if n_c == 0:
            continue
        fm_cnt = Counter(x[2] for x in cand_items if x[2])
        sc_cnt = Counter(x[3] for x in cand_items if x[3])
        fps = [x[4] for x in cand_items]
        rrfs = np.array([x[8] for x in cand_items], dtype=np.float64)
        w_rrf = rrfs / (rrfs.sum() + 1e-9)

        # Pairwise Tanimoto matrix
        tan_mat = np.zeros((n_c, n_c), dtype=np.float32)
        for i in range(n_c):
            if fps[i] is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], [f if f is not None else fps[i] for f in fps])
            tan_mat[i] = sims
            tan_mat[i, i] = 0.0

        # Ice & GL z-scores within molecule
        ices = np.array([x[6].get("ev_ice", np.nan) for x in cand_items], dtype=np.float64)
        gls = np.array([x[6].get("ev_gl", np.nan) for x in cand_items], dtype=np.float64)
        fzs = np.array([x[7].get("vt_fz", np.nan) for x in cand_items], dtype=np.float64)
        ice_mu, ice_sd = np.nanmean(ices) if np.any(np.isfinite(ices)) else 0.0, np.nanstd(ices) + 1e-6 if np.any(np.isfinite(ices)) else 1.0
        gl_mu, gl_sd = np.nanmean(gls) if np.any(np.isfinite(gls)) else 0.0, np.nanstd(gls) + 1e-6 if np.any(np.isfinite(gls)) else 1.0
        fz_mu, fz_sd = np.nanmean(fzs) if np.any(np.isfinite(fzs)) else 0.0, np.nanstd(fzs) + 1e-6 if np.any(np.isfinite(fzs)) else 1.0

        # Weight by top-10 submission rank
        sub_rks = np.array([x[5].get("submission", 999) for x in cand_items], dtype=np.float64)
        w_top10 = np.where(sub_rks <= 10, 1.0 / (sub_rks + 2.0), 0.0)
        if w_top10.sum() > 0:
            w_top10 /= w_top10.sum()

        mol_meta = vt_mol_meta.get(mid, {})
        mlib = mol_lib_max.get(mid, 0.0)

        for i, (ik, s, fm, sc, fp, st_d, ev_r, vt_r, rrf_all) in enumerate(cand_items):
            sub_rk = float(st_d.get("submission", 999))
            best_rk = float(min(st_d.values())) if st_d else 999.0
            mean_rk = float(np.mean(list(st_d.values()))) if st_d else 999.0
            n_stages = float(len(st_d))
            tan_mean = float(tan_mat[i].sum() / max(1, n_c - 1))
            tan_w_rrf = float(np.dot(tan_mat[i], w_rrf))
            tan_w_top10 = float(np.dot(tan_mat[i], w_top10))
            tan_max = float(tan_mat[i].max()) if n_c > 1 else 0.0
            tan_gt05 = float((tan_mat[i] >= 0.5).sum()) / max(1, n_c - 1)

            rec = {
                "molecule_id": mid,
                "class_label": cls,
                "smiles": s,
                "inchikey14": ik,
                "label": int(ik == gt_ik),
                "mol_lib_max": mlib,
                "n_cands": float(n_c),
                "sub_rk": sub_rk,
                "sub_rr": 1.0 / (sub_rk + 2.0) if sub_rk < 999 else 0.0,
                "best_rk": best_rk,
                "mean_rk": mean_rk,
                "n_stages": n_stages,
                "rrf_all": rrf_all,
                "rrf_share": rrf_all / (rrfs.sum() + 1e-9),
                "fm_frac": fm_cnt.get(fm, 0) / n_c,
                "sc_frac": sc_cnt.get(sc, 0) / n_c if sc else 0.0,
                "tan_mean": tan_mean,
                "tan_w_rrf": tan_w_rrf,
                "tan_w_top10": tan_w_top10,
                "tan_max": tan_max,
                "tan_gt05": tan_gt05,
                "ev_lib_max": ev_r.get("ev_lib_max", 0.0),
                "ev_proxy_gl": ev_r.get("ev_proxy_gl", np.nan),
                "ev_ice": ev_r.get("ev_ice", np.nan),
                "ev_gl": ev_r.get("ev_gl", np.nan),
                "ev_ice_z": (ices[i] - ice_mu) / ice_sd if np.isfinite(ices[i]) else np.nan,
                "ev_gl_z": (gls[i] - gl_mu) / gl_sd if np.isfinite(gls[i]) else np.nan,
                "ev_main_rr": 1.0 / (ev_r.get("ev_main_rk", 999.0) + 2.0) if ev_r.get("ev_main_rk", 999.0) < 999 else 0.0,
                "ev_prefus_rr": 1.0 / (ev_r.get("ev_prefus_rk", 999.0) + 2.0) if ev_r.get("ev_prefus_rk", 999.0) < 999 else 0.0,
                "ev_eng2_rr": 1.0 / (ev_r.get("ev_eng2_rk", 999.0) + 2.0) if ev_r.get("ev_eng2_rk", 999.0) < 999 else 0.0,
                "ev_pc_rr": 1.0 / (ev_r.get("ev_pc_rk", 999.0) + 2.0) if ev_r.get("ev_pc_rk", 999.0) < 999 else 0.0,
                "ev_base_rr": 1.0 / (ev_r.get("ev_base_rk", 999.0) + 2.0) if ev_r.get("ev_base_rk", 999.0) < 999 else 0.0,
                "vt_in": vt_r.get("vt_in", 0.0),
                "vt_rr": 1.0 / (vt_r.get("vt_rk", 999.0) + 2.0) if vt_r.get("vt_rk", 999.0) < 999 else 0.0,
                "vt_fz": vt_r.get("vt_fz", np.nan),
                "vt_fz_z": (fzs[i] - fz_mu) / fz_sd if np.isfinite(fzs[i]) else np.nan,
                "vt_prior": vt_r.get("vt_prior", np.nan),
                "vt_s": vt_r.get("vt_s", np.nan),
                "vt_pc": vt_r.get("vt_pc", np.nan),
                "vt_nb": vt_r.get("vt_nb", np.nan),
                "vt_ps": vt_r.get("vt_ps", np.nan),
                "vt_sn": vt_r.get("vt_sn", np.nan),
                "vt_tower_fz": vt_r.get("vt_tower_fz", np.nan),
                **mol_meta,
            }
            for st_name in stage_names:
                rk = st_d.get(st_name, 999)
                rec[f"rr_{st_name}"] = 1.0 / (rk + 2.0) if rk < 999 else 0.0
            rows.append(rec)

    out_df = pd.DataFrame(rows)
    out_p = val_dir / "union_features_400mol.parquet"
    out_df.to_parquet(out_p, index=False)
    print(f"[union] Built {len(out_df)} rows ({out_df['molecule_id'].nunique()} mols, avg {len(out_df)/out_df['molecule_id'].nunique():.1f} cands/mol) in {time.time()-t0:.1f}s -> {out_p}")
    for cls in ("C1", "C2", "C3"):
        sub_d = out_df[out_df["class_label"] == cls]
        hits = sub_d.groupby("molecule_id")["label"].max().sum()
        n_m = sub_d["molecule_id"].nunique()
        print(f"  {cls}: union_hit={hits}/{n_m} ({100*hits/n_m:.1f}%)")


if __name__ == "__main__":
    main()
