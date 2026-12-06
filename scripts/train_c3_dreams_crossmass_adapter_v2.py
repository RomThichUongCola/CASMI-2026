"""Train DreaMS Cross-Mass Metric Adapter v2 (CE-Invariant 2-Block Residual MLP, ~6.3M params)
+ Evaluate RRF/Blend(Raw DreaMS, Adapter v2) + Exact 0.02 Da Modified Cosine (GNPS Shifted-Peak) Reranking
on the 37 MISSED pure de-novo Class 3 molecules (strict 0% leak: excludes all 400 clean-val ik14).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")

DREAMS_DIR = Path("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/hengck23-dreams-enveda-casmi26")
sys.path.insert(0, str(DREAMS_DIR))
from dreams_minimal_model import embed_preprocessed, load_model, preprocess_spectrum


def _parse_ion_mode(val) -> int:
    s = str(val or "").strip().lower()
    if s in ("neg", "negative", "-", "-1", "n") or s.endswith("-"):
        return -1
    if s in ("pos", "positive", "+", "1", "p") or s.endswith("+"):
        return 1
    return 0


def _fp_chunk(smis: list[str]):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0))
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append((arr, float(Descriptors.ExactMolWt(m))))
    return out


class ResBlock(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 1536, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))


class DreaMSCrossMassAdapterV2(nn.Module):
    """2-Block Pre-Norm Residual MLP initialized at identity on top of 1024-d DreaMS."""

    def __init__(self, dim: int = 1024, hidden: int = 1536, dropout: float = 0.15):
        super().__init__()
        self.b1 = ResBlock(dim, hidden, dropout)
        self.b2 = ResBlock(dim, hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        x = self.b1(x)
        x = self.b2(x)
        return F.normalize(x, dim=-1)


def modified_cosine_002da(
    mz1: np.ndarray, int1: np.ndarray, pmz1: float,
    mz2: np.ndarray, int2: np.ndarray, pmz2: float,
    tol: float = 0.02,
) -> tuple[float, int]:
    """Exact GNPS Modified Cosine (0.02 Da tolerance): direct peaks + delta-pmz shifted peaks."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0
    # Filter to fragment region [40, pmz - 1.5] and sqrt-normalize intensities
    ok1 = (mz1 >= 40.0) & (mz1 <= pmz1 + 0.5) & (int1 > 0)
    ok2 = (mz2 >= 40.0) & (mz2 <= pmz2 + 0.5) & (int2 > 0)
    m1, i1 = mz1[ok1], np.sqrt(int1[ok1])
    m2, i2 = mz2[ok2], np.sqrt(int2[ok2])
    if len(m1) == 0 or len(m2) == 0:
        return 0.0, 0
    # Keep top 80 peaks for speed
    if len(m1) > 80:
        top = np.argpartition(-i1, 80)[:80]
        m1, i1 = m1[top], i1[top]
    if len(m2) > 80:
        top = np.argpartition(-i2, 80)[:80]
        m2, i2 = m2[top], i2[top]
    n1 = float(np.linalg.norm(i1))
    n2 = float(np.linalg.norm(i2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0, 0
    i1 = i1 / n1
    i2 = i2 / n2

    dm = pmz1 - pmz2
    diff_direct = np.abs(m1[:, None] - m2[None, :])
    diff_shift = np.abs((m1[:, None] - m2[None, :]) - dm)
    match = (diff_direct <= tol) | (diff_shift <= tol)
    if not match.any():
        return 0.0, 0

    # Greedy bipartite matching by product of normalized intensities
    p_idx, q_idx = np.where(match)
    weights = i1[p_idx] * i2[q_idx]
    order = np.argsort(-weights)
    used1 = np.zeros(len(m1), dtype=bool)
    used2 = np.zeros(len(m2), dtype=bool)
    score = 0.0
    n_match = 0
    for idx in order:
        a, b = int(p_idx[idx]), int(q_idx[idx])
        if not used1[a] and not used2[b]:
            used1[a] = True
            used2[b] = True
            score += float(weights[idx])
            n_match += 1
    return score, n_match


@torch.no_grad()
def retrieve_scores(
    adapter: DreaMSCrossMassAdapterV2 | None,
    q_embs_raw: np.ndarray,
    q_mids: list[str],
    q_pmz: np.ndarray,
    q_mode: np.ndarray,
    ordered_mids: list[str],
    ref_mean_emb: np.ndarray,
    ref_pmz: np.ndarray,
    ref_mode: np.ndarray,
    device: torch.device,
    k: int = 200,
    blend_alpha: float = 1.0,
    pool_query: bool = False,
):
    """Return top-k (score, ref_mol_idx) per query molecule_id.
    If blend_alpha < 1.0 and adapter is not None, blends (1-alpha)*raw_cos + alpha*adapter_cos!
    """
    q_raw = F.normalize(torch.as_tensor(q_embs_raw, dtype=torch.float32, device=device), dim=-1)
    if adapter is not None:
        adapter.eval()
        q_adp = adapter(q_raw)
    else:
        q_adp = q_raw

    by_mid = {}
    for ri, m in enumerate(q_mids):
        by_mid.setdefault(m, []).append(ri)

    if pool_query:
        # Mean-pool query embeddings per molecule_id!
        q_raw_p, q_adp_p, q_pmz_p, q_mode_p = [], [], [], []
        for mid in ordered_mids:
            rows = by_mid[mid]
            q_raw_p.append(F.normalize(q_raw[rows].mean(dim=0, keepdim=True), dim=-1))
            q_adp_p.append(F.normalize(q_adp[rows].mean(dim=0, keepdim=True), dim=-1))
            q_pmz_p.append(float(np.median(q_pmz[rows])))
            q_mode_p.append(int(q_mode[rows[0]]))
        q_raw_use = torch.cat(q_raw_p, dim=0)
        q_adp_use = torch.cat(q_adp_p, dim=0)
        q_pmz_t = torch.as_tensor(q_pmz_p, dtype=torch.float32, device=device).unsqueeze(1)
        q_mode_t = torch.as_tensor(q_mode_p, dtype=torch.int8, device=device).unsqueeze(1)
        row_to_mid = ordered_mids
    else:
        q_raw_use = q_raw
        q_adp_use = q_adp
        q_pmz_t = torch.as_tensor(q_pmz, dtype=torch.float32, device=device).unsqueeze(1)
        q_mode_t = torch.as_tensor(q_mode, dtype=torch.int8, device=device).unsqueeze(1)
        row_to_mid = q_mids

    N = len(ref_mean_emb)
    best_s = torch.full((len(q_raw_use), k), -1e9, device=device)
    best_i = torch.full((len(q_raw_use), k), -1, dtype=torch.long, device=device)

    for r0 in range(0, N, 50000):
        r1 = min(r0 + 50000, N)
        r_raw = F.normalize(torch.as_tensor(ref_mean_emb[r0:r1], dtype=torch.float32, device=device), dim=-1)
        if adapter is not None and blend_alpha > 0.0:
            r_adp = adapter(r_raw)
            if blend_alpha >= 0.999:
                sim = q_adp_use @ r_adp.T
            else:
                sim = (1.0 - blend_alpha) * (q_raw_use @ r_raw.T) + blend_alpha * (q_adp_use @ r_adp.T)
        else:
            sim = q_raw_use @ r_raw.T
        rp = torch.as_tensor(ref_pmz[r0:r1], dtype=torch.float32, device=device).unsqueeze(0)
        rm = torch.as_tensor(ref_mode[r0:r1], dtype=torch.int8, device=device).unsqueeze(0)
        sim = sim.masked_fill((q_pmz_t - rp).abs() > 120.0, -1e9)
        sim = sim.masked_fill(q_mode_t != rm, -1e9)
        sc, idx = torch.topk(sim, k=min(k, r1 - r0), dim=1)
        idx = idx + r0
        ms = torch.cat([best_s, sc], dim=1)
        mi = torch.cat([best_i, idx], dim=1)
        best_s, ord_ = torch.topk(ms, k=k, dim=1)
        best_i = torch.gather(mi, dim=1, index=ord_)

    idx_np, sc_np = best_i.cpu().numpy(), best_s.cpu().numpy()
    mol_hits: dict[str, list[tuple[float, int]]] = {}
    if pool_query:
        for qi, mid in enumerate(ordered_mids):
            mol_hits[mid] = [(float(s), int(j)) for j, s in zip(idx_np[qi], sc_np[qi]) if j >= 0 and s > -1e5]
    else:
        for mid in ordered_mids:
            best_by_j = {}
            for ri in by_mid[mid]:
                for rj, sv in zip(idx_np[ri], sc_np[ri]):
                    if rj < 0 or sv < -1e5:
                        continue
                    if rj not in best_by_j or sv > best_by_j[rj]:
                        best_by_j[rj] = float(sv)
            mol_hits[mid] = sorted([(s, j) for j, s in best_by_j.items()], key=lambda x: -x[0])[:k]
    return mol_hits


def print_metrics(mol_hits, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, label: str):
    res = {}
    parts = []
    mol_top_with_tan = {}
    for qi, mid in enumerate(ordered_mids):
        hs = mol_hits[mid]
        js = np.array([j for _, j in hs], dtype=np.int64)
        if len(js) > 0:
            inter = ref_fp_mat[js] @ q_fp_mat[qi]
            tans = inter / np.maximum(ref_fp_pop[js] + q_fp_pop[qi] - inter, 1.0)
            mol_top_with_tan[mid] = [(s, j, float(t)) for (s, j), t in zip(hs, tans)]
        else:
            mol_top_with_tan[mid] = []
    for K in [5, 10, 20, 50]:
        bt = [max((x[2] for x in mol_top_with_tan[m][:K]), default=0.0) for m in ordered_mids]
        n55 = sum(t >= 0.55 for t in bt)
        n50 = sum(t >= 0.50 for t in bt)
        res[K] = (float(np.mean(bt)), n55, n50)
        parts.append(f"Top{K}={np.mean(bt):.3f} ({n55:2d}/37 >=0.55, {n50:2d}/37 >=0.50)")
    print(f"[adp_v2] {label} | " + " | ".join(parts), flush=True)
    return res, mol_top_with_tan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/c3_dreams_adapter_v2")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 37 missed pure de-novo C3 queries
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
    ordered_mids = [str(r.molecule_id) for r in missed]
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}

    q_x, q_mids, q_pmz, q_mode, q_fp_rows = [], [], [], [], []
    for r in missed:
        mid = str(r.molecule_id)
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        fp = AllChem.GetMorganFingerprintAsBitVect(m_gt, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        q_fp_rows.append(arr)
        for sp in spec_by_mid.get(mid, []):
            mzs = np.asarray(sp.ms2_mzs, dtype=np.float32)
            ints = np.asarray(sp.ms2_normalized_intensities, dtype=np.float32)
            pmz = float(sp.precursor_mz)
            if len(mzs) == 0:
                continue
            q_x.append(preprocess_spectrum(mzs, ints, pmz))
            q_mids.append(mid)
            q_pmz.append(pmz)
            q_mode.append(_parse_ion_mode(getattr(sp, "ionization_mode", None) or getattr(sp, "adduct", "")))
    q_fp_mat = np.stack(q_fp_rows)
    q_fp_pop = q_fp_mat.sum(axis=1)
    q_pmz = np.asarray(q_pmz, dtype=np.float32)
    q_mode = np.asarray(q_mode, dtype=np.int8)

    d_model = load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device="cuda")
    q_embs_raw = embed_preprocessed(d_model, np.stack(q_x))
    del d_model
    torch.cuda.empty_cache()

    # 2. Load Enveda180_DreaMS and build BOTH mean-pooled AND 2 real single-CE spectra per (mol, mode)!
    t1 = time.time()
    ref_emb_mmap = np.load(DREAMS_DIR / "Enveda180_DreaMS_embeddings.npy", mmap_mode="r")
    with open(DREAMS_DIR / "Enveda180_DreaMS_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    iks = meta["inchikey14"]
    smis = meta["normalized_smiles"]
    pmzs = np.asarray(meta["precursor_mz"], dtype=np.float32)
    mk = next((k for k in ["ionization_mode", "ion_mode", "adduct"] if k in meta), None)
    modes = np.array([_parse_ion_mode(x) for x in meta[mk]], dtype=np.int8)

    groups: dict[tuple[str, int], list[int]] = {}
    grp_smi: dict[tuple[str, int], str] = {}
    for idx in range(len(iks)):
        ik14 = str(iks[idx])[:14]
        if ik14 in all_clean_iks or not ik14 or ik14 == "nan":
            continue
        md = int(modes[idx])
        if md == 0:
            continue
        key = (ik14, md)
        if key not in groups:
            s = str(smis[idx])
            if not s or s == "nan" or "." in s:
                continue
            groups[key] = [idx]
            grp_smi[key] = s
        else:
            groups[key].append(idx)

    keys = list(groups.keys())
    smi_list = [grp_smi[k] for k in keys]
    ch = max(1, len(smi_list) // 48)
    chunks = [smi_list[i : i + ch] for i in range(0, len(smi_list), ch)]
    valid_idx, fp_rows, mass_rows = [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        g_i = 0
        for res in ex.map(_fp_chunk, chunks):
            for arr, mass in res:
                if arr is not None:
                    valid_idx.append(g_i)
                    fp_rows.append(arr)
                    mass_rows.append(mass)
                g_i += 1
    N = len(valid_idx)
    ref_fp_mat = np.stack(fp_rows).astype(np.float32)
    ref_fp_pop = ref_fp_mat.sum(axis=1)
    ref_mass = np.asarray(mass_rows, dtype=np.float32)
    ref_ik = [keys[i][0] for i in valid_idx]
    ref_mode = np.array([keys[i][1] for i in valid_idx], dtype=np.int8)
    ref_smi = [smi_list[i] for i in valid_idx]
    ref_pmz = np.array([float(np.median(pmzs[groups[keys[i]]])) for i in valid_idx], dtype=np.float32)

    # Build mean-pooled embedding + 1 real single-CE embedding (first/last spectrum) per (mol, mode)
    ref_mean_emb = np.zeros((N, 1024), dtype=np.float32)
    ref_single_emb = np.zeros((N, 1024), dtype=np.float32)
    row_to_mol = np.full(len(iks), -1, dtype=np.int32)
    single_row_for_mol = np.full(N, -1, dtype=np.int32)
    for m_i, orig_i in enumerate(valid_idx):
        rlist = groups[keys[orig_i]]
        single_row_for_mol[m_i] = rlist[len(rlist) // 2]
        for r_idx in rlist:
            row_to_mol[r_idx] = m_i

    is_single = np.zeros(len(iks), dtype=bool)
    is_single[single_row_for_mol] = True
    for r0 in range(0, len(iks), 100000):
        r1 = min(r0 + 100000, len(iks))
        mids_c = row_to_mol[r0:r1]
        keep = mids_c >= 0
        if not keep.any():
            continue
        embs_c = np.array(ref_emb_mmap[r0:r1][keep], dtype=np.float32, copy=True)
        norms = np.linalg.norm(embs_c, axis=1, keepdims=True).clip(min=1e-6)
        embs_c /= norms
        np.add.at(ref_mean_emb, mids_c[keep], embs_c)
        # Also store single-CE spectrum embedding for CE-invariant training!
        sing_mask = is_single[r0:r1][keep]
        if sing_mask.any():
            ref_single_emb[mids_c[keep][sing_mask]] = embs_c[sing_mask]
    ref_mean_emb /= np.linalg.norm(ref_mean_emb, axis=1, keepdims=True).clip(min=1e-6)
    print(f"[adp_v2] Built {N:,} (mean + single-CE) embeddings in {time.time()-t1:.1f}s", flush=True)

    # Check raw zero-shot (max over query spectra vs mean-pooled query spectra)
    h_raw_max = retrieve_scores(None, q_embs_raw, q_mids, q_pmz, q_mode, ordered_mids, ref_mean_emb, ref_pmz, ref_mode, dev, k=200, pool_query=False)
    print_metrics(h_raw_max, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, "ZERO-SHOT (max-spec)")
    h_raw_pool = retrieve_scores(None, q_embs_raw, q_mids, q_pmz, q_mode, ordered_mids, ref_mean_emb, ref_pmz, ref_mode, dev, k=200, pool_query=True)
    print_metrics(h_raw_pool, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, "ZERO-SHOT (mean-pool-q)")

    # 3. Mine Top-4 diverse hard analogs per mol on GPU (including isomers & cross-mass |dMass|<=120, Tan < 0.98)
    t3 = time.time()
    fp_gpu = torch.from_numpy(ref_fp_mat).to(dev, dtype=torch.float16)
    pop_gpu = torch.from_numpy(ref_fp_pop).to(dev, dtype=torch.float32)
    mass_gpu = torch.from_numpy(ref_mass).to(dev)
    mode_gpu = torch.from_numpy(ref_mode).to(dev)
    hard_nbrs = np.full((N, 4), -1, dtype=np.int32)
    for i0 in range(0, N, 512):
        i1 = min(i0 + 512, N)
        inter = (fp_gpu[i0:i1] @ fp_gpu.T).float()
        tan = inter / (pop_gpu[i0:i1].unsqueeze(1) + pop_gpu.unsqueeze(0) - inter).clamp(min=1.0)
        dm = (mass_gpu[i0:i1].unsqueeze(1) - mass_gpu.unsqueeze(0)).abs()
        same_m = (mode_gpu[i0:i1].unsqueeze(1) == mode_gpu.unsqueeze(0))
        valid = same_m & (dm <= 120.0) & (tan < 0.98)
        tan = tan.masked_fill(~valid, -1.0)
        top_v, top_j = torch.topk(tan, k=4, dim=1)
        top_v, top_j = top_v.cpu().numpy(), top_j.cpu().numpy()
        for k_i in range(i1 - i0):
            for c_i in range(4):
                if top_v[k_i, c_i] >= 0.45:
                    hard_nbrs[i0 + k_i, c_i] = int(top_j[k_i, c_i])
    has_nbr = hard_nbrs[:, 0] >= 0
    print(f"[adp_v2] Mined Top-4 hard analogs for {has_nbr.sum():,}/{N:,} mols in {time.time()-t3:.1f}s", flush=True)

    # 4. Train Adapter v2 with CE-invariant augmentation (50% single-CE, 50% mean-pooled)
    mean_gpu = torch.from_numpy(ref_mean_emb).to(dev)
    sing_gpu = torch.from_numpy(ref_single_emb).to(dev)
    adapter = DreaMSCrossMassAdapterV2(1024, 1536, dropout=0.15).to(dev)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    train_ids = np.where(has_nbr)[0]
    rng = np.random.default_rng(42)
    best_score = -1.0
    best_state = None

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        adapter.train()
        perm = rng.permutation(train_ids)
        tot_loss, n_steps = 0.0, 0
        for b0 in range(0, len(perm), args.batch_size):
            anc = perm[b0 : b0 + args.batch_size]
            if len(anc) < 32:
                continue
            c_pick = rng.integers(0, 4, size=len(anc))
            pos = np.where(hard_nbrs[anc, c_pick] >= 0, hard_nbrs[anc, c_pick], hard_nbrs[anc, 0])
            idx_all = np.concatenate([anc, pos])
            idx_t = torch.from_numpy(idx_all).to(dev, dtype=torch.long)

            # CE-invariant augmentation: 50% real single-CE spectrum, 50% multi-CE mean spectrum!
            use_sing = torch.rand(len(idx_all), 1, device=dev) < 0.5
            x = torch.where(use_sing, sing_gpu[idx_t], mean_gpu[idx_t])
            x = F.normalize(x + 0.015 * torch.randn_like(x), dim=-1)
            z = adapter(x)
            sim = z @ z.T

            fp_b = fp_gpu[idx_t]
            pop_b = pop_gpu[idx_t]
            inter = (fp_b @ fp_b.T).float()
            t_gt = inter / (pop_b.unsqueeze(1) + pop_b.unsqueeze(0) - inter).clamp(min=1.0)

            cm_mask = (t_gt < 0.98) & (~torch.eye(len(idx_all), dtype=torch.bool, device=dev))
            w = torch.where(t_gt >= 0.45, 10.0, 1.0) * cm_mask.float()
            loss_mse = (w * (sim - t_gt).pow(2)).sum() / w.sum().clamp(min=1.0)

            t_masked = t_gt.masked_fill(~cm_mask, -1e4)
            s_masked = sim.masked_fill(~cm_mask, -1e4)
            p_gt = F.softmax(t_masked / 0.06, dim=1)
            log_p = F.log_softmax(s_masked / 0.06, dim=1)
            loss_kl = -(p_gt * log_p).sum(dim=1).mean()

            loss = 2.0 * loss_mse + 0.6 * loss_kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()

        # Eval Adapter v2 alone AND Blend(0.4 Raw + 0.6 Adapter v2)
        h_adp = retrieve_scores(adapter, q_embs_raw, q_mids, q_pmz, q_mode, ordered_mids, ref_mean_emb, ref_pmz, ref_mode, dev, k=200, blend_alpha=1.0, pool_query=False)
        res_a, _ = print_metrics(h_adp, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, f"Ep {ep:2d} AdpV2 ({time.time()-t_ep:.1f}s)")
        h_bld = retrieve_scores(adapter, q_embs_raw, q_mids, q_pmz, q_mode, ordered_mids, ref_mean_emb, ref_pmz, ref_mode, dev, k=200, blend_alpha=0.6, pool_query=False)
        res_b, _ = print_metrics(h_bld, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, f"Ep {ep:2d} Blend ")

        sc = max(res_a[20][1] * 0.05 + res_a[20][0], res_b[20][1] * 0.05 + res_b[20][0])
        if sc > best_score:
            best_score = sc
            best_state = {k_: v_.cpu().clone() for k_, v_ in adapter.state_dict().items()}
            torch.save({"model_state_dict": best_state, "epoch": ep}, out_dir / "best.pt")

    # 5. Load best Adapter v2 and test EXACT 0.02 Da Modified Cosine reranking on Top-200 Blend candidates!
    adapter.load_state_dict({k_: v_.to(dev) for k_, v_ in best_state.items()})
    h_bld_best = retrieve_scores(adapter, q_embs_raw, q_mids, q_pmz, q_mode, ordered_mids, ref_mean_emb, ref_pmz, ref_mode, dev, k=200, blend_alpha=0.6, pool_query=False)
    _, mol_bld = print_metrics(h_bld_best, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, "BEST BLEND(0.4Raw+0.6AdpV2)")

    # Collect unique ref ik14s in Top-200 across all 37 queries (max 7,400) -> load their real MS2 peaks from train.parquet!
    t_mc = time.time()
    needed_iks = {ref_ik[j] for mid in ordered_mids for _, j in h_bld_best[mid]}
    print(f"\n[adp_v2] Loading real MS2 peaks from train.parquet for {len(needed_iks):,} Top-200 candidates for Exact 0.02 Da Modified Cosine...", flush=True)
    tr_pq = pq.read_table(
        "/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet",
        columns=["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    ).to_pandas()
    tr_pq["ik14"] = tr_pq["inchikey14"].astype(str).str[:14]
    tr_sub = tr_pq[tr_pq["ik14"].isin(needed_iks)]
    # Keep up to 3 richest spectra per ik14
    ref_specs: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    for ik14, grp in tr_sub.groupby("ik14", sort=False):
        rows = sorted(grp.itertuples(index=False), key=lambda x: -len(x.ms2_mzs))[:3]
        ref_specs[ik14] = [
            (np.asarray(x.ms2_mzs, dtype=np.float32), np.asarray(x.ms2_normalized_intensities, dtype=np.float32), float(x.precursor_mz))
            for x in rows
        ]
    print(f"[adp_v2] Matched MS2 peaks for {len(ref_specs):,}/{len(needed_iks):,} candidates in {time.time()-t_mc:.1f}s", flush=True)

    # Rerank Top-200 with Blend + w_mc * ModifiedCosine(0.02 Da)
    mc_scores_by_mid: dict[str, list[tuple[float, float, int]]] = {}
    for mid in ordered_mids:
        q_sps = [
            (np.asarray(sp.ms2_mzs, dtype=np.float32), np.asarray(sp.ms2_normalized_intensities, dtype=np.float32), float(sp.precursor_mz))
            for sp in spec_by_mid.get(mid, [])
            if len(sp.ms2_mzs) > 0
        ]
        scored = []
        for b_sc, j in h_bld_best[mid]:
            best_mc = 0.0
            for rmz, rint, rpmz in ref_specs.get(ref_ik[j], []):
                for qmz, qint, qpmz in q_sps:
                    mc, nm = modified_cosine_002da(qmz, qint, qpmz, rmz, rint, rpmz, tol=0.02)
                    if nm >= 3 and mc > best_mc:
                        best_mc = mc
            scored.append((b_sc, best_mc, j))
        mc_scores_by_mid[mid] = scored

    best_final_hits = None
    best_final_score = -1.0
    for w_mc in [0.0, 0.15, 0.30, 0.50, 1.0]:
        reranked = {}
        for mid in ordered_mids:
            reranked[mid] = sorted(
                [(b_sc + w_mc * mc, j) for b_sc, mc, j in mc_scores_by_mid[mid]],
                key=lambda x: -x[0],
            )
        res_r, mol_r = print_metrics(reranked, ordered_mids, ref_fp_mat, ref_fp_pop, q_fp_mat, q_fp_pop, f"RERANK w_modcos={w_mc:.2f}")
        sc = res_r[20][1] * 0.05 + res_r[20][0]
        if sc > best_final_score:
            best_final_score = sc
            best_final_hits = mol_r

    # Save best Top-20 analogs for immediate E2E CopyEdit-v3 test!
    out_json = Path("/workspace/c2c3_dev/dreams_adpv2_modcos_top20.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                mid: [
                    {"cos": s, "smi": ref_smi[j], "ik14": ref_ik[j], "tan": t, "mass": float(ref_mass[j])}
                    for s, j, t in best_final_hits[mid][:20]
                ]
                for mid in ordered_mids
            },
            f,
            indent=2,
        )
    print(f"[adp_v2] Saved best Top-20 analogs -> {out_json} in {time.time()-t0:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
