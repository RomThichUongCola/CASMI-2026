"""Build deployment-faithful per-candidate features for the Listwise Isomer Reranker on the 400 clean-val molecules.

Adds to clean502525_cand_features.parquet (base 0.512-pipeline Top-25 per molecule):
  - pg_ens : 3-Model Pos-GLACIER ensemble (0.40*v1 + 0.30*v2 + 0.30*v3) mean exact Spectral Entropy over Positive spectra
  - ng_ens : 4-Model Neg-GLACIER ensemble (0.20*v1 + 0.25*v2 + 0.35*v3 + 0.20*v4) over Negative spectra
  - tan_c5 / tan_call : Morgan Tanimoto centrality to Top-5 / all candidates of the same molecule
Only models that are ALREADY on Kaggle are used, so every feature is reproducible at inference time.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from casmi.neg_glacier import (
    NegGLACIERNet,
    channel_mzs_from_frag_mass,
    featurize_neg_glacier,
    spectral_entropy_sim,
)
from casmi.pos_glacier import channel_mzs_pos_from_frag_mass

CK = Path("/workspace/c2c3_dev/ckpts")
POS_CKPTS = [
    (CK / "pos_glacier_v1/pos_glacier_v1_entropy_ema.pt", 0.40),
    (CK / "pos_glacier_v2/pos_glacier_v2_contrastive_ema.pt", 0.30),
    (CK / "pos_glacier_v3/pos_glacier_v3_ext_ema.pt", 0.30),
]
NEG_CKPTS = [
    (CK / "neg_glacier_v1/neg_glacier_v1_ema.pt", 0.20),
    (CK / "neg_glacier_v2/neg_glacier_v2_ext_ema.pt", 0.25),
    (CK / "neg_glacier_v3/neg_glacier_v3_entropy_ema.pt", 0.35),
    (CK / "neg_glacier_v4/neg_glacier_v4_physfix_ema.pt", 0.20),
]


def _feat_worker(smi: str):
    return smi, featurize_neg_glacier(smi)


def _parse_ce(v) -> float:
    if v is None:
        return 25.0
    if isinstance(v, (list, tuple, np.ndarray)):
        arr = [float(x) for x in v if x is not None and np.isfinite(float(x))]
        return float(np.mean(arr)) if arr else 25.0
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else 25.0
    except Exception:
        return 25.0


def _is_neg(sp) -> bool:
    return str(sp.adduct).strip().endswith("-") or "neg" in str(getattr(sp, "ionization_mode", "")).lower()


@torch.inference_mode()
def score_ensemble(ckpts, mode: str, cand_by_mid, spec_by_mid, smi_to_feat, dev) -> dict[tuple[str, str], float]:
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    valid_smis = list(smi_to_feat.keys())
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    out: dict[tuple[str, str], float] = {}
    w_tot = sum(w for _, w in ckpts)
    for ck_path, w in ckpts:
        ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        mk = dict(ck["model_kwargs"]); mk["dropout"] = 0.0
        net = NegGLACIERNet(**mk).to(dev)
        net.load_state_dict(ck["state_dict"], strict=True)
        net.eval()
        aa_nl = bool(ck.get("adduct_aware_nl", False))
        hf_l, fv_l = [], []
        for i0 in range(0, len(valid_smis), 128):
            bf = [smi_to_feat[s] for s in valid_smis[i0 : i0 + 128]]
            az = torch.from_numpy(np.stack([f["atom_z"] for f in bf])).to(dev)
            af = torch.from_numpy(np.stack([f["atom_feat"] for f in bf])).to(dev)
            bm = torch.from_numpy(np.stack([f["bond_mat"] for f in bf])).to(dev)
            na = torch.tensor([f["n_atoms"] for f in bf], dtype=torch.long, device=dev)
            fb = torch.from_numpy(np.stack([f["frag_bits"] for f in bf])).to(dev)
            fp = torch.from_numpy(np.stack([f["frag_phys"] for f in bf])).to(dev)
            nf = torch.tensor([f["n_frags"] for f in bf], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                h_f, f_v = net.encode_graph_and_frags(az, af, bm, na, fb, fp, nf)
            hf_l.append(h_f.float().cpu()); fv_l.append(f_v.cpu())
        all_hf = torch.cat(hf_l, 0); all_fv = torch.cat(fv_l, 0)

        for mid, cands in cand_by_mid.items():
            sps = [sp for sp in spec_by_mid.get(mid, []) if (_is_neg(sp) if mode == "neg" else not _is_neg(sp))]
            sps = [sp for sp in sps if len(sp.ms2_mzs) > 0]
            vc = [(s, smi_to_idx[s], smi_to_feat[s]) for s in cands if s in smi_to_idx]
            if not sps or not vc:
                continue
            idxs = [x[1] for x in vc]
            hf_b = all_hf[idxs].to(dev); fv_b = all_fv[idxs].to(dev)
            M = len(vc)
            acc = np.zeros(M); cnt = np.zeros(M)
            for sp in sps:
                qmz = np.asarray(sp.ms2_mzs, dtype=np.float32)
                qint = np.asarray(sp.ms2_normalized_intensities, dtype=np.float32)
                qpmz = float(sp.precursor_mz); qadd = str(sp.adduct)
                add_t = torch.full((M,), map_adduct_id(qadd), dtype=torch.long, device=dev)
                inst_t = torch.full((M,), map_inst_id(str(getattr(sp, "instrument_type", "timsTOF"))), dtype=torch.long, device=dev)
                ce_t = torch.full((M,), _parse_ce(getattr(sp, "collision_energy_ev", 25.0)), dtype=torch.float32, device=dev)
                pmz_t = torch.full((M,), qpmz, dtype=torch.float32, device=dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    pred = net.forward_from_frags(hf_b, fv_b, add_t, inst_t, ce_t, pmz_t).float().cpu().numpy()
                for k, (_, _, ft) in enumerate(vc):
                    if mode == "neg":
                        p_mz = channel_mzs_from_frag_mass(ft["frag_mass"], float(ft["prec_mass"]), qpmz, int(ft["n_frags"]), adduct_aware_nl=aa_nl)
                    else:
                        p_mz = channel_mzs_pos_from_frag_mass(ft["frag_mass"], float(ft["prec_mass"]), qpmz, int(ft["n_frags"]), adduct=qadd)
                    ok = (p_mz > 35.0) & (pred[k] > 1e-4)
                    acc[k] += spectral_entropy_sim(qmz, qint, p_mz[ok], pred[k][ok]) if ok.any() else 0.0
                    cnt[k] += 1.0
            for k, (s, _, _) in enumerate(vc):
                key = (mid, s)
                out[key] = out.get(key, 0.0) + (w / w_tot) * float(acc[k] / max(cnt[k], 1.0))
        del net, all_hf, all_fv
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[lw-feat] {mode} {ck_path.name} done", flush=True)
    return out


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    cf["molecule_id"] = cf["molecule_id"].astype(str)
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    test_df["molecule_id"] = test_df["molecule_id"].astype(str)
    spec_by_mid = {m: list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    cand_by_mid = {m: g.sort_values("sub_rk")["smiles"].astype(str).tolist() for m, g in cf.groupby("molecule_id", sort=False)}

    uniq = sorted(set(cf["smiles"].astype(str)))
    smi_to_feat = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, f in ex.map(_feat_worker, uniq, chunksize=64):
            if f is not None:
                smi_to_feat[s] = f
    print(f"[lw-feat] featurized {len(smi_to_feat)}/{len(uniq)} candidates in {time.time()-t0:.1f}s", flush=True)

    pg = score_ensemble(POS_CKPTS, "pos", cand_by_mid, spec_by_mid, smi_to_feat, dev)
    ng = score_ensemble(NEG_CKPTS, "neg", cand_by_mid, spec_by_mid, smi_to_feat, dev)
    cf["pg_ens"] = [pg.get((m, s), np.nan) for m, s in zip(cf["molecule_id"], cf["smiles"].astype(str))]
    cf["ng_ens"] = [ng.get((m, s), np.nan) for m, s in zip(cf["molecule_id"], cf["smiles"].astype(str))]

    # Tanimoto centrality within each molecule's candidate list
    tc5, tca = {}, {}
    for mid, smis in cand_by_mid.items():
        fps = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None)
        n = len(smis)
        mat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            if fps[i] is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], [f if f is not None else fps[i] for f in fps])
            mat[i] = np.array(sims, dtype=np.float32)
            for j in range(n):
                if fps[j] is None:
                    mat[i, j] = 0.0
            mat[i, i] = 0.0
        for i, s in enumerate(smis):
            tc5[(mid, s)] = float(mat[i, : min(5, n)].sum() / max(min(5, n) - (1 if i < 5 else 0), 1))
            tca[(mid, s)] = float(mat[i].sum() / max(n - 1, 1))
    cf["tan_c5"] = [tc5.get((m, s), 0.0) for m, s in zip(cf["molecule_id"], cf["smiles"].astype(str))]
    cf["tan_call"] = [tca.get((m, s), 0.0) for m, s in zip(cf["molecule_id"], cf["smiles"].astype(str))]

    out_p = Path("/workspace/c2c3_dev/listwise_feats_clean400.parquet")
    cf.to_parquet(out_p, index=False)
    print(
        f"[lw-feat] wrote {out_p} | pg coverage={cf['pg_ens'].notna().mean():.3f} | ng coverage={cf['ng_ens'].notna().mean():.3f} "
        f"| {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
