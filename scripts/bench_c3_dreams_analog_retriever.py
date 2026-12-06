"""Benchmark 100% Non-Oracle DreaMS Cross-Mass Analog Retrieval + CopyEdit-v3 End-to-End
on the 37 MISSED pure de-novo Class 3 molecules (strict 0% leak: excludes all 400 clean-val ik14).

Uses the pre-trained DreaMS foundation model & pre-embedded libraries ALREADY mounted in the 0.515 notebook:
  /kaggle/input/casmi26-attributed-v4g-reproduction-assets/hengck23-dreams-enveda-casmi26/
    - embedding_model_state_dict.pt (369 MB)
    - MassSpecGym_DreaMS_embeddings.npy (903 MB) + MassSpecGym_DreaMS_meta.pkl
    - Enveda180_DreaMS_embeddings.npy (4.5 GB) + Enveda180_DreaMS_meta.pkl / index.parquet
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

DREAMS_DIR = Path("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/hengck23-dreams-enveda-casmi26")
sys.path.insert(0, str(DREAMS_DIR))
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from dreams_minimal_model import embed_preprocessed, load_model, preprocess_spectrum
from casmi.mol2spec import map_adduct_id, map_inst_id
from train_c3_copyedit_v2 import MAX_LEN, PAD_ID, SmilesVocab, _featurize_peaks
from train_c3_copyedit_v3_deltaformula import CopyEditV3, _mol_elem_vec, sample_parallel_v3


def _extract_smiles_ik(meta_obj, n_expected: int, label: str):
    """Extract aligned (smiles_list, ik14_list) from DreaMS meta pkl (dict or list or DataFrame)."""
    if isinstance(meta_obj, pd.DataFrame):
        cols = list(meta_obj.columns)
        print(f"[dreams] {label} meta is DataFrame shape={meta_obj.shape} cols={cols[:12]}", flush=True)
        smi_col = next((c for c in ["smiles", "SMILES", "canonical_smiles", "mol_smiles"] if c in cols), None)
        ik_col = next((c for c in ["inchikey", "inchikey14", "INCHIKEY", "ik14"] if c in cols), None)
        smis = meta_obj[smi_col].astype(str).tolist() if smi_col else [""] * len(meta_obj)
        iks = meta_obj[ik_col].astype(str).str[:14].tolist() if ik_col else [""] * len(meta_obj)
        return smis, iks
    if isinstance(meta_obj, dict):
        keys = list(meta_obj.keys())
        print(f"[dreams] {label} meta is dict keys={keys[:15]}", flush=True)
        # Check if dict of arrays/lists
        smi_key = next((k for k in ["smiles", "SMILES", "normalized_smiles", "canonical_smiles", "mol_smiles"] if k in meta_obj), None)
        ik_key = next((k for k in ["inchikey14", "inchikey", "INCHIKEY", "ik14"] if k in meta_obj), None)
        if smi_key is not None:
            smis = [str(x) if x is not None else "" for x in meta_obj[smi_key]]
            if ik_key is not None:
                iks = [str(x)[:14] if x is not None else "" for x in meta_obj[ik_key]]
            else:
                iks = [""] * len(smis)
            return smis, iks
    if isinstance(meta_obj, (list, tuple)):
        print(f"[dreams] {label} meta is list len={len(meta_obj)} sample={type(meta_obj[0])}", flush=True)
        if len(meta_obj) > 0 and isinstance(meta_obj[0], dict):
            k0 = list(meta_obj[0].keys())
            print(f"[dreams] {label} meta[0] keys={k0[:15]}", flush=True)
            smi_k = next((k for k in ["smiles", "SMILES", "canonical_smiles", "mol_smiles"] if k in k0), None)
            ik_k = next((k for k in ["inchikey", "inchikey14", "INCHIKEY", "ik14"] if k in k0), None)
            smis = [str(d.get(smi_k, "") or "") for d in meta_obj] if smi_k else [""] * len(meta_obj)
            iks = [str(d.get(ik_k, "") or "")[:14] for d in meta_obj] if ik_k else [""] * len(meta_obj)
            return smis, iks
    raise RuntimeError(f"Unsupported meta format for {label}: {type(meta_obj)}")


@torch.no_grad()
def cosine_topk_streaming(
    q_emb: np.ndarray,
    ref_emb_mmap: np.ndarray,
    k: int = 300,
    chunk_size: int = 50000,
    device: str = "cuda",
    q_pmz: np.ndarray | None = None,
    ref_pmz: np.ndarray | None = None,
    max_dmass: float | None = None,
    q_mode: np.ndarray | None = None,
    ref_mode: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream reference embeddings (mmap) on GPU to get exact Top-K cosine neighbors with optional mass/mode filter."""
    q = F.normalize(torch.as_tensor(q_emb, dtype=torch.float32, device=device), dim=1)
    q_pmz_t = torch.as_tensor(q_pmz, dtype=torch.float32, device=device).unsqueeze(1) if (q_pmz is not None and ref_pmz is not None and max_dmass is not None) else None
    q_mode_t = torch.as_tensor(q_mode, dtype=torch.int8, device=device).unsqueeze(1) if (q_mode is not None and ref_mode is not None) else None
    n_q = q.shape[0]
    n_ref = ref_emb_mmap.shape[0]
    best_s = torch.full((n_q, k), -1e9, dtype=torch.float32, device=device)
    best_i = torch.full((n_q, k), -1, dtype=torch.long, device=device)
    for r0 in range(0, n_ref, chunk_size):
        r1 = min(r0 + chunk_size, n_ref)
        r = torch.as_tensor(np.array(ref_emb_mmap[r0:r1], dtype=np.float32, copy=True), device=device)
        r = F.normalize(r, dim=1)
        sim = q @ r.T
        if q_pmz_t is not None:
            rp = torch.as_tensor(ref_pmz[r0:r1], dtype=torch.float32, device=device).unsqueeze(0)
            sim = sim.masked_fill((q_pmz_t - rp).abs() > max_dmass, -1e9)
        if q_mode_t is not None:
            rm = torch.as_tensor(ref_mode[r0:r1], dtype=torch.int8, device=device).unsqueeze(0)
            sim = sim.masked_fill(q_mode_t != rm, -1e9)
        ck = min(k, r1 - r0)
        sc, idx = torch.topk(sim, k=ck, dim=1, largest=True, sorted=True)
        idx = idx + r0
        ms = torch.cat([best_s, sc], dim=1)
        mi = torch.cat([best_i, idx], dim=1)
        best_s, ord_ = torch.topk(ms, k=k, dim=1, largest=True, sorted=True)
        best_i = torch.gather(mi, dim=1, index=ord_)
    return best_i.cpu().numpy(), best_s.cpu().numpy()


def _parse_ion_mode(val) -> int:
    s = str(val or "").strip().lower()
    if s in ("neg", "negative", "-", "-1", "n") or s.endswith("-"):
        return -1
    if s in ("pos", "positive", "+", "1", "p") or s.endswith("+"):
        return 1
    return 0


def _eval_lib(
    label: str,
    q_embs: np.ndarray,
    q_mids: list[str],
    q_pmz: np.ndarray,
    q_mode: np.ndarray,
    q_fps: list,
    q_masses: list[float],
    all_clean_iks: set[str],
    ref_emb_path: Path,
    ref_meta_path: Path,
    k_raw: int = 400,
    k_unique: int = 50,
    max_dmass: float | None = 120.0,
    match_mode: bool = True,
):
    t0 = time.time()
    ref_emb = np.load(ref_emb_path, mmap_mode="r")
    with open(ref_meta_path, "rb") as f:
        ref_meta = pickle.load(f)
    smis, iks = _extract_smiles_ik(ref_meta, len(ref_emb), label)
    ref_pmz = None
    ref_mode = None
    if isinstance(ref_meta, dict):
        if "precursor_mz" in ref_meta:
            ref_pmz = np.asarray(ref_meta["precursor_mz"], dtype=np.float32)
        elif "PRECURSOR_MZ" in ref_meta:
            ref_pmz = np.asarray(ref_meta["PRECURSOR_MZ"], dtype=np.float32)
        if match_mode:
            mk = next((k for k in ["ionization_mode", "ion_mode", "adduct", "ADDUCT"] if k in ref_meta), None)
            if mk is not None:
                ref_mode = np.array([_parse_ion_mode(x) for x in ref_meta[mk]], dtype=np.int8)
    print(
        f"[dreams] {label}: ref_emb={ref_emb.shape} loaded in {time.time()-t0:.1f}s "
        f"(dmass_filter={max_dmass if ref_pmz is not None else None}, mode_filter={ref_mode is not None})",
        flush=True,
    )

    # Search per-spectrum, then aggregate per molecule by max cosine score over spectra
    idx_raw, sc_raw = cosine_topk_streaming(
        q_embs,
        ref_emb,
        k=k_raw,
        chunk_size=50000,
        q_pmz=q_pmz,
        ref_pmz=ref_pmz,
        max_dmass=max_dmass,
        q_mode=q_mode,
        ref_mode=ref_mode,
    )

    # Group spectrum rows by molecule_id
    by_mid_rows: dict[str, list[int]] = {}
    for row_i, mid in enumerate(q_mids):
        by_mid_rows.setdefault(mid, []).append(row_i)

    # Deduplicate by ik14 and strictly filter out all 400 clean-val ik14s
    mol_hits: dict[str, list[tuple[float, str, str, float, float]]] = {}
    # Each hit: (cos_sim, can_smi, ik14, tanimoto, mol_mass)
    smi_cache: dict[str, tuple[str, str, object, float] | None] = {}

    def _parse(s: str, ik_hint: str):
        if s in smi_cache:
            return smi_cache[s]
        if not s or s == "nan" or s == "None":
            smi_cache[s] = None
            return None
        m = Chem.MolFromSmiles(s)
        if m is None:
            smi_cache[s] = None
            return None
        can = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
        if not can or "." in can:
            smi_cache[s] = None
            return None
        ik14 = ik_hint[:14] if (ik_hint and len(ik_hint) >= 14 and ik_hint != "nan") else Chem.MolToInchiKey(m)[:14]
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        mass = float(Descriptors.ExactMolWt(m))
        res = (can, ik14, fp, mass)
        smi_cache[s] = res
        return res

    ordered_mids = list(by_mid_rows.keys())
    for q_idx, mid in enumerate(ordered_mids):
        best_by_ik: dict[str, tuple[float, str, str, float, float]] = {}
        for r_i in by_mid_rows[mid]:
            for ref_j, sim_val in zip(idx_raw[r_i], sc_raw[r_i]):
                if ref_j < 0 or ref_j >= len(smis):
                    continue
                s = smis[ref_j]
                ik_h = iks[ref_j] if ref_j < len(iks) else ""
                if ik_h and ik_h[:14] in all_clean_iks:
                    continue
                parsed = _parse(s, ik_h)
                if parsed is None:
                    continue
                can, ik14, fp, mass = parsed
                if ik14 in all_clean_iks:
                    continue
                prev = best_by_ik.get(ik14)
                if prev is None or float(sim_val) > prev[0]:
                    tan = float(DataStructs.TanimotoSimilarity(q_fps[q_idx], fp))
                    best_by_ik[ik14] = (float(sim_val), can, ik14, tan, mass)
        hits = sorted(best_by_ik.values(), key=lambda x: -x[0])[:k_unique]
        mol_hits[mid] = hits

    # Print retrieval metrics
    top1_cos = [mol_hits[mid][0][0] if mol_hits[mid] else 0.0 for mid in ordered_mids]
    print(f"\n=== [{label}] DreaMS Cross-Mass Analog Retrieval (37 MISSED Pure De-Novo C3, 0% leak | top1_cos mean={np.mean(top1_cos):.3f}, max={np.max(top1_cos):.3f}) ===", flush=True)
    for K in [1, 5, 10, 20, 50]:
        best_tans = [max((h[3] for h in mol_hits[mid][:K]), default=0.0) for mid in ordered_mids]
        n55 = sum(t >= 0.55 for t in best_tans)
        n50 = sum(t >= 0.50 for t in best_tans)
        n45 = sum(t >= 0.45 for t in best_tans)
        n65 = sum(t >= 0.65 for t in best_tans)
        print(
            f"  Top-{K:2d}: mean_max_Tan={np.mean(best_tans):.3f} | "
            f">=0.65: {n65:2d}/37 ({100*n65/37:4.1f}%) | "
            f">=0.55: {n55:2d}/37 ({100*n55/37:4.1f}%) | "
            f">=0.50: {n50:2d}/37 ({100*n50/37:4.1f}%) | "
            f">=0.45: {n45:2d}/37 ({100*n45/37:4.1f}%)",
            flush=True,
        )
    return mol_hits


def main():
    t0 = time.time()
    dev = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")

    all_clean_iks = set(gt["inchikey14"].astype(str).str[:14])

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    print(f"[dreams] Evaluating on {len(missed)} MISSED pure de-novo C3 molecules (excl {len(all_clean_iks)} clean-val ik14s)", flush=True)

    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    # Embed all spectra of the 37 missed molecules with DreaMS
    q_x_list, q_mids, q_pmz_list, q_mode_list = [], [], [], []
    q_fps, q_masses, q_true_iks, q_true_smis = [], [], [], []
    for r in missed:
        mid = str(r.molecule_id)
        m_true = Chem.MolFromSmiles(str(r.smiles))
        q_fps.append(AllChem.GetMorganFingerprintAsBitVect(m_true, 2, nBits=1024))
        q_masses.append(float(Descriptors.ExactMolWt(m_true)))
        q_true_iks.append(str(r.inchikey14)[:14])
        q_true_smis.append(str(r.smiles))
        for sp in spec_by_mid.get(mid, []):
            mzs = np.asarray(sp.ms2_mzs, dtype=np.float32)
            ints = np.asarray(sp.ms2_normalized_intensities, dtype=np.float32)
            pmz = float(sp.precursor_mz)
            if len(mzs) == 0:
                continue
            q_x_list.append(preprocess_spectrum(mzs, ints, pmz))
            q_mids.append(mid)
            q_pmz_list.append(pmz)
            imode = getattr(sp, "ionization_mode", None) or getattr(sp, "adduct", "")
            q_mode_list.append(_parse_ion_mode(imode))

    q_x = np.stack(q_x_list)
    q_pmz = np.asarray(q_pmz_list, dtype=np.float32)
    q_mode = np.asarray(q_mode_list, dtype=np.int8)
    print(f"[dreams] Loading DreaMS model from {DREAMS_DIR / 'embedding_model_state_dict.pt'} ...", flush=True)
    dreams_model = load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device="cuda")
    q_embs = embed_preprocessed(dreams_model, q_x)
    print(f"[dreams] Embedded {len(q_x)} query spectra -> {q_embs.shape} in {time.time()-t0:.1f}s", flush=True)
    del dreams_model
    torch.cuda.empty_cache()

    # 1. Enveda180 DreaMS with |dMass| <= 120 Da + same ionization_mode
    union_hits = _eval_lib(
        "Enveda180_DreaMS_ModeMass120",
        q_embs, q_mids, q_pmz, q_mode, q_fps, q_masses, all_clean_iks,
        DREAMS_DIR / "Enveda180_DreaMS_embeddings.npy",
        DREAMS_DIR / "Enveda180_DreaMS_meta.pkl",
        max_dmass=120.0,
        match_mode=True,
    )
    ordered_mids = [str(r.molecule_id) for r in missed]

    # Save top-20 union analogs for reuse
    out_json = Path("/workspace/c2c3_dev/dreams_c3_analogs_top20.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                mid: [{"cos": h[0], "smi": h[1], "ik14": h[2], "tan": h[3], "mass": h[4]} for h in union_hits[mid][:20]]
                for mid in ordered_mids
            },
            f,
            indent=2,
        )
    print(f"[dreams] Saved Top-20 analogs -> {out_json}", flush=True)

    # 4. 100% Non-Oracle End-to-End CopyEdit-v3-DeltaFormula using DreaMS Top-10 Analogs + Base Top-2 Predicted Formula!
    ckpt_path = Path("/workspace/c2c3_dev/ckpts/c3_copyedit_v3/best.pt")
    if not ckpt_path.exists():
        print("[dreams] CopyEdit-v3 ckpt not found, skipping E2E.", flush=True)
        return

    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    vocab = SmilesVocab(ck["vocab"]) if "vocab" in ck else SmilesVocab()
    model = CopyEditV3(len(vocab)).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"\n=== 100% NON-ORACLE E2E: DreaMS Top-10 Analogs + Base Top-2 Formula -> CopyEdit-v3 ===", flush=True)

    n_rec_top5 = 0
    n_rec_top10 = 0
    n_rec_top10_f2 = 0
    t_e2e = time.time()
    for q_idx, r in enumerate(missed):
        mid = str(r.molecule_id)
        true_ik = str(r.inchikey14)[:14]

        # Non-oracle Top-2 predicted formulas from base Top-5 candidates
        sub = cf[cf["mid"] == mid].sort_values("sub_rk").head(5)
        form_counts = Counter()
        form_elem_map = {}
        for cr in sub.itertuples(index=False):
            smi_c = getattr(cr, "smiles", None)
            if not smi_c or not isinstance(smi_c, str):
                continue
            mc = Chem.MolFromSmiles(smi_c)
            if mc is None:
                continue
            f_str = rdMolDescriptors.CalcMolFormula(mc)
            form_counts[f_str] += 1
            if f_str not in form_elem_map:
                form_elem_map[f_str] = (_mol_elem_vec(mc), float(Descriptors.ExactMolWt(mc)))
        top_forms = [f for f, _ in form_counts.most_common(2)]
        if not top_forms:
            continue

        # Build spectrum tensor (best spectrum = most peaks)
        sps = spec_by_mid.get(mid, [])
        if not sps:
            continue
        sp = max(sps, key=lambda x: len(x.ms2_mzs))
        p_arr, p_pad_arr = _featurize_peaks(
            np.asarray(sp.ms2_mzs, dtype=np.float32),
            np.asarray(sp.ms2_normalized_intensities, dtype=np.float32),
            float(sp.precursor_mz),
        )
        pk = torch.from_numpy(p_arr).unsqueeze(0).to(dev)
        ppad = torch.from_numpy(p_pad_arr).unsqueeze(0).to(dev)
        add_t = torch.tensor([map_adduct_id(getattr(sp, "adduct", ""))], dtype=torch.long, device=dev)
        inst_t = torch.tensor([map_inst_id(getattr(sp, "instrument", ""))], dtype=torch.long, device=dev)
        ce_val = float(getattr(sp, "collision_energy", 30.0) or 30.0)
        ce_t = torch.tensor([np.clip(ce_val / 100.0, 0.0, 2.0)], dtype=torch.float32, device=dev)
        has_df = torch.ones((1, 1), dtype=torch.float32, device=dev)

        analogs = union_hits[mid][:10]
        hit_top5 = False
        hit_top10 = False
        hit_top10_f2 = False

        for f_rank, f_str in enumerate(top_forms):
            tgt_elem, tgt_mass = form_elem_map[f_str]
            m_tgt_t = torch.tensor([tgt_mass / 500.0], dtype=torch.float32, device=dev)
            for a_rank, (cos_s, a_smi, a_ik, a_tan, a_mass) in enumerate(analogs):
                if f_rank == 1 and a_rank >= 5:
                    break  # For 2nd formula, test Top-5 DreaMS analogs
                ma = Chem.MolFromSmiles(a_smi)
                if ma is None:
                    continue
                a_elem = _mol_elem_vec(ma)
                d_elem = torch.from_numpy((tgt_elem - a_elem).astype(np.float32)).unsqueeze(0).to(dev)
                d_mass = torch.tensor([(tgt_mass - a_mass) / 100.0], dtype=torch.float32, device=dev)
                enc = vocab.encode(a_smi)[:MAX_LEN]
                p_ids = torch.tensor([enc], dtype=torch.long, device=dev)

                gen_smis = sample_parallel_v3(
                    model, vocab, pk, ppad, p_ids, add_t, inst_t, ce_t,
                    m_tgt_t, d_mass, d_elem, has_df,
                    n_samples=128, temperature=0.80, max_steps=96,
                )
                for gs in gen_smis:
                    mg = Chem.MolFromSmiles(gs)
                    if mg is None:
                        continue
                    if Chem.MolToInchiKey(mg)[:14] == true_ik:
                        if f_rank == 0 and a_rank < 5:
                            hit_top5 = True
                        if f_rank == 0:
                            hit_top10 = True
                        hit_top10_f2 = True
                        break
                if hit_top5:
                    break
            if hit_top5:
                break

        if hit_top5:
            n_rec_top5 += 1
        if hit_top10:
            n_rec_top10 += 1
        if hit_top10_f2:
            n_rec_top10_f2 += 1
        if hit_top10_f2:
            best_a_tan = max((h[3] for h in analogs), default=0.0)
            print(f"  [HIT!] {mid} | best_DreaMS_Tan={best_a_tan:.3f} | top5={hit_top5} top10={hit_top10} f2={hit_top10_f2}", flush=True)

    print(
        f"\n[E2E RESULT in {time.time()-t_e2e:.1f}s] 100% Non-Oracle DreaMS + CopyEdit-v3 on 37 MISSED Pure De-Novo C3:\n"
        f"  - Top-5 DreaMS + Top-1 Formula : {n_rec_top5:2d}/37 ({100*n_rec_top5/37:4.1f}%)\n"
        f"  - Top-10 DreaMS + Top-1 Formula: {n_rec_top10:2d}/37 ({100*n_rec_top10/37:4.1f}%)\n"
        f"  - Top-10 DreaMS + Top-2 Formula: {n_rec_top10_f2:2d}/37 ({100*n_rec_top10_f2/37:4.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
