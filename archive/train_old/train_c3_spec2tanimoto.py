"""Train Spec2TanimotoNet (Hướng 2): Dedicated Cross-Mass Analog Retriever for Class 3!
  - Directly predicts exact structural Tanimoto similarity from MS2 spectrum:
      cos(z_spec(query_MS2), z_mol(candidate_mol)) ≈ Tanimoto(GT_mol, candidate_mol)
  - Trained on ~198k unique Pos+Neg molecules from train.parquet (0% leak on Clean-Val!)
    with explicit Hard Cross-Mass Analogs (Tan 0.45-0.95) in every batch!
  - Loss: Weighted MSE(S_ij, T_ij) + ListNet Soft-Tanimoto KL Ranking Loss
  - Evaluates EVERY epoch directly on the 37 MISSED pure de-novo C3 molecules (Top-5/10/20 max_Tan & >=0.55)!
  - Fast 8-epoch schedule (~20-25 min on RTX 3060)!
"""
from __future__ import annotations

import argparse
import json
import math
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
from rdkit.Chem import AllChem, Descriptors, MACCSkeys

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")

from casmi.mol2spec import map_adduct_id, map_inst_id
from train_c3_copyedit_v2 import N_PEAKS, _featurize_peaks

FP_DIM = 2048 + 167  # Morgan r=2 (2048) + MACCS (167) = 2215 bits


def _mol_fp2215_chunk(smis: list[str]):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0))
        else:
            fp2 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
            mac = MACCSkeys.GenMACCSKeys(m)
            a2 = np.zeros(2048, dtype=np.uint8)
            am = np.zeros(167, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp2, a2)
            DataStructs.ConvertToNumpyArray(mac, am)
            # Pack bits (2215 -> 277 bytes) to save RAM!
            packed = np.packbits(np.concatenate([a2, am]))
            out.append((packed, float(Descriptors.ExactMolWt(m))))
    return out


def unpack_fp_gpu(packed: torch.Tensor, n_bits: int = FP_DIM) -> torch.Tensor:
    """Fast GPU uint8 bit-unpacking -> float32 (B, n_bits)."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(packed.shape[0], -1)
    return bits[:, :n_bits].float()


class Spec2TanimotoNet(nn.Module):
    def __init__(self, d_model: int = 384, d_emb: int = 512, n_layers: int = 4, n_heads: int = 8, dropout: float = 0.12):
        super().__init__()
        self.adduct_emb = nn.Embedding(16, 32)
        self.inst_emb = nn.Embedding(4, 16)
        self.cond_proj = nn.Sequential(
            nn.Linear(32 + 16 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.peak_in = nn.Sequential(
            nn.Linear(5, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.spec_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, n_heads, d_model * 4, dropout, activation="gelu", batch_first=True, norm_first=True
            ),
            num_layers=n_layers,
        )
        self.spec_pool_q = nn.Linear(d_model, 1)
        self.spec_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_emb),
            nn.SiLU(),
            nn.Linear(d_emb, d_emb),
        )

        # Mass-Invariant Molecule Encoder over Morgan-2048 + MACCS-167 ONLY (NO mass shortcut!)
        self.mol_enc = nn.Sequential(
            nn.Linear(FP_DIM, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(768, d_emb),
        )

    def encode_spec(self, peaks, peak_pad, adduct_id, inst_id, ce_ev, prec_mz) -> torch.Tensor:
        # Mass-invariant conditioning: NO prec_mz, NO mz/pmz ratio (only frag m/z, intensity, neutral loss!)
        cont = torch.stack([
            ce_ev.float() / 100.0,
            torch.log1p(ce_ev.float().clamp(min=0.0)) / 5.0,
        ], dim=-1)
        c = self.cond_proj(torch.cat([self.adduct_emb(adduct_id), self.inst_emb(inst_id), cont], dim=-1)).unsqueeze(1)
        x = torch.cat([c, self.peak_in(peaks[:, :, :5].float())], dim=1)  # (B, 1+64, D)
        c_pad = torch.zeros((peaks.shape[0], 1), dtype=torch.bool, device=peaks.device)
        pad = torch.cat([c_pad, peak_pad], dim=1)
        h = self.spec_enc(x, src_key_padding_mask=pad)
        cls_h = h[:, 0, :]
        pk_h = h[:, 1:, :]
        w_logits = self.spec_pool_q(pk_h).squeeze(-1).masked_fill(peak_pad, -1e4)
        w = F.softmax(w_logits, dim=-1)
        attn_h = torch.bmm(w.unsqueeze(1), pk_h).squeeze(1)
        z = self.spec_head(torch.cat([cls_h, attn_h], dim=-1))
        return F.normalize(z.float(), p=2, dim=-1, eps=1e-6)

    def encode_mol(self, fp_bits: torch.Tensor, mass: torch.Tensor | None = None) -> torch.Tensor:
        z = self.mol_enc(fp_bits.float())
        return F.normalize(z.float(), p=2, dim=-1, eps=1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", default="/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/c3_spec2tanimoto")
    ap.add_argument("--max-mols", type=int, default=200000)
    ap.add_argument("--batch-size", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-workers", type=int, default=12)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    t0 = time.time()

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    ex_keys = set(gt["inchikey14"].astype(str).str[:14])
    print(f"[s2tan] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    meta = pq.read_table(
        args.train_parquet,
        columns=["inchikey14", "normalized_smiles", "instrument_type", "num_peaks"],
    ).to_pandas()
    meta["row_idx"] = np.arange(len(meta), dtype=np.int64)
    meta["ik14"] = meta["inchikey14"].astype(str).str[:14]
    valid = (~meta["ik14"].isin(ex_keys)) & (meta["num_peaks"].fillna(0) >= 4) & meta["normalized_smiles"].notna()
    meta = meta[valid].copy()
    meta["is_tims"] = meta["instrument_type"].astype(str).str.lower().str.contains("timstof").astype(np.int8)
    meta = meta.sort_values(["is_tims", "num_peaks"], ascending=[False, False]).drop_duplicates("ik14")
    if len(meta) > args.max_mols:
        meta = meta.sample(n=args.max_mols, random_state=42)
    meta = meta.reset_index(drop=True)

    smis = meta["normalized_smiles"].astype(str).tolist()
    ch = max(1, len(smis) // (args.n_workers * 4))
    chunks = [smis[i : i + ch] for i in range(0, len(smis), ch)]
    keep_rows, fp_packed_l, mass_l = [], [], []
    with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
        idx = 0
        for res in ex.map(_mol_fp2215_chunk, chunks):
            for pk_fp, m in res:
                if pk_fp is not None and 70.0 <= m <= 1100.0:
                    keep_rows.append(int(meta["row_idx"].iloc[idx]))
                    fp_packed_l.append(pk_fp); mass_l.append(m)
                idx += 1

    N = len(keep_rows)
    fp_packed = np.stack(fp_packed_l, axis=0)  # (N, 277) uint8 -> only 55 MB!
    masses = np.array(mass_l, dtype=np.float32)
    print(f"[s2tan] Featurized {N:,} unique mols in {time.time()-t0:.1f}s. Finding 1 hard cross-mass analog/mol on GPU...", flush=True)

    # Find 1 hard cross-mass analog per mol (Tan 0.45-0.95) on GPU using packed Morgan-1024 subset (first 128 bytes)
    t_fp_gpu = torch.from_numpy(fp_packed[:, :128]).to(dev)
    fp_u_all = unpack_fp_gpu(t_fp_gpu, 1024).half()  # (N, 1024) fp16 ~390 MB
    pop_all = fp_u_all.float().sum(dim=1)
    hard_nbr = np.full(N, -1, dtype=np.int32)
    with torch.no_grad():
        for s in range(0, N, 1024):
            e = min(N, s + 1024)
            inter = torch.matmul(fp_u_all[s:e], fp_u_all.T).float()
            tan = inter / (pop_all[s:e, None] + pop_all[None, :] - inter).clamp(min=1.0)
            tan[torch.arange(e - s, device=dev), torch.arange(s, e, device=dev)] = -1.0
            tan = torch.where(tan > 0.95, torch.full_like(tan, -1.0), tan)
            vals, inds = tan.max(dim=-1)
            hard_nbr[s:e] = torch.where(vals >= 0.45, inds, torch.full_like(inds, -1)).cpu().numpy()
    del t_fp_gpu, fp_u_all, pop_all
    torch.cuda.empty_cache()

    # Load MS2 spectra for keep_rows
    pick_map = {ridx: local_i for local_i, ridx in enumerate(keep_rows)}
    peaks_arr = np.zeros((N, N_PEAKS, 6), dtype=np.float16)
    ppad_arr = np.ones((N, N_PEAKS), dtype=bool)
    add_arr = np.zeros(N, dtype=np.int64)
    inst_arr = np.zeros(N, dtype=np.int64)
    ce_arr = np.full(N, 25.0, dtype=np.float32)
    pmz_arr = np.zeros(N, dtype=np.float32)

    pf = pq.ParquetFile(args.train_parquet)
    cols = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev"]
    grow = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        loc_rows = [i - grow for i in range(grow, grow + n_rg) if i in pick_map]
        if loc_rows:
            df = pf.read_row_group(rg, columns=cols).to_pandas().iloc[loc_rows]
            for li, r in zip(loc_rows, df.itertuples(index=False)):
                mi = pick_map[grow + li]
                pmz = float(r.precursor_mz)
                pk, pd_m = _featurize_peaks(r.ms2_mzs, r.ms2_normalized_intensities, pmz)
                peaks_arr[mi] = pk; ppad_arr[mi] = pd_m
                add_arr[mi] = map_adduct_id(str(r.adduct))
                inst_arr[mi] = map_inst_id(str(r.instrument_type))
                ce = r.collision_energy_ev
                ce_v = 25.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
                ce_arr[mi] = ce_v if np.isfinite(ce_v) else 25.0
                pmz_arr[mi] = pmz
        grow += n_rg
    print(f"[s2tan] Loaded {N:,} spectra (hard_nbrs={(hard_nbr >= 0).sum():,}) in {time.time()-t0:.1f}s", flush=True)

    # Prepare the 37 MISSED pure de-novo C3 molecules + 275k train_structs evaluation gallery!
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    tr_st = pd.read_parquet("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet")
    tr_st = tr_st[~tr_st["inchikey14"].astype(str).str[:14].isin(ex_keys)].reset_index(drop=True)
    gal_smis = tr_st["smiles"].astype(str).tolist()
    g_ch = max(1, len(gal_smis) // 48)
    g_chunks = [gal_smis[i : i + g_ch] for i in range(0, len(gal_smis), g_ch)]
    gal_pk_l, gal_m_l = [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_mol_fp2215_chunk, g_chunks):
            for pk_fp, m in res:
                if pk_fp is not None:
                    gal_pk_l.append(pk_fp); gal_m_l.append(m)
    gal_packed = torch.from_numpy(np.stack(gal_pk_l))  # (275k, 277) uint8
    gal_masses = np.array(gal_m_l, dtype=np.float32)
    gal_masses_t = torch.from_numpy(gal_masses)

    # Precompute GT Morgan-2048 Tanimoto to 275k gallery for the 37 missed C3 mols (eval only!)
    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    spec_by_mid = {str(m): list(g.itertuples(index=False)) for m, g in test_df.groupby("molecule_id", sort=False)}
    c3_q_data = []
    gt_fp2048_l = []
    for r in missed:
        mid = str(r.molecule_id)
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        fp2 = AllChem.GetMorganFingerprintAsBitVect(m_gt, 2, nBits=2048)
        a2 = np.zeros(2048, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp2, a2)
        gt_fp2048_l.append(a2)
        rows_m = spec_by_mid.get(mid, [])
        row = rows_m[int(np.argmax([len(x.ms2_mzs) for x in rows_m]))]
        pk, pd_m = _featurize_peaks(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz))
        ce = getattr(row, "collision_energy_ev", 25.0)
        c3_q_data.append((pk, pd_m, map_adduct_id(str(row.adduct)), map_inst_id(str(getattr(row, "instrument_type", "timsTOF"))),
                          float(ce) if pd.notna(ce) else 25.0, float(row.precursor_mz), float(Descriptors.ExactMolWt(m_gt))))
    Q_gt_gpu = torch.from_numpy(np.stack(gt_fp2048_l)).to(dev, dtype=torch.float16)  # (37, 2048)
    Q_gt_pop = Q_gt_gpu.float().sum(dim=1)
    gt_tans_37 = np.zeros((len(missed), len(gal_masses)), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(gal_masses), 32768):
            e = min(len(gal_masses), s + 32768)
            g_b = unpack_fp_gpu(gal_packed[s:e].to(dev), 2048).half()
            inter = torch.matmul(Q_gt_gpu, g_b.T).float()
            gt_tans_37[:, s:e] = (inter / (Q_gt_pop[:, None] + g_b.float().sum(dim=1)[None, :] - inter).clamp(min=1.0)).cpu().numpy()
    del Q_gt_gpu, Q_gt_pop

    t_peaks = torch.from_numpy(peaks_arr)
    t_ppad = torch.from_numpy(ppad_arr)
    t_add = torch.from_numpy(add_arr)
    t_inst = torch.from_numpy(inst_arr)
    t_ce = torch.from_numpy(ce_arr)
    t_pmz = torch.from_numpy(pmz_arr)
    t_fp_pk = torch.from_numpy(fp_packed)
    t_mass = torch.from_numpy(masses)

    model_kwargs = dict(d_model=384, d_emb=512, n_layers=4, n_heads=8, dropout=0.12)
    net = Spec2TanimotoNet(**model_kwargs).to(dev)
    print(f"[s2tan] Spec2TanimotoNet params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, N // B)
    total_steps = args.epochs * steps_per_ep
    warmup = min(400, max(50, steps_per_ep // 2))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: float(st + 1) / float(warmup) if st < warmup else 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * float(st - warmup) / float(max(1, total_steps - warmup)))),
    )

    @torch.inference_mode()
    def eval_c3_retriever(model):
        model.eval()
        # Encode all 275k gallery molecules in ~1.5s!
        Z_gal = torch.empty((len(gal_masses), 512), dtype=torch.float16, device=dev)
        for s in range(0, len(gal_masses), 2048):
            e = min(len(gal_masses), s + 2048)
            bits = unpack_fp_gpu(gal_packed[s:e].to(dev), FP_DIM)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                Z_gal[s:e] = model.encode_mol(bits, gal_masses_t[s:e].to(dev)).half()
        # Encode 37 C3 queries
        pks = torch.from_numpy(np.stack([x[0] for x in c3_q_data])).to(dev)
        pps = torch.from_numpy(np.stack([x[1] for x in c3_q_data])).to(dev)
        ads = torch.tensor([x[2] for x in c3_q_data], dtype=torch.long, device=dev)
        ins = torch.tensor([x[3] for x in c3_q_data], dtype=torch.long, device=dev)
        ces = torch.tensor([x[4] for x in c3_q_data], dtype=torch.float32, device=dev)
        pmz = torch.tensor([x[5] for x in c3_q_data], dtype=torch.float32, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            Z_q = model.encode_spec(pks, pps, ads, ins, ces, pmz).half()
        sims = torch.matmul(Z_q, Z_gal.T).float().cpu().numpy()  # (37, 275k)
        # Apply physical cross-mass edit window |M_analog - M_target| <= 180 Da!
        res = {}
        for k in (5, 10, 20):
            mt = []
            for i in range(len(missed)):
                m_t = c3_q_data[i][6]
                sc = np.where(np.abs(gal_masses - m_t) <= 180.0, sims[i], -1e9)
                topk = np.argpartition(-sc, k - 1)[:k]
                mt.append(float(gt_tans_37[i, topk].max()))
            res[k] = (float(np.mean(mt)), int(sum(x >= 0.55 for x in mt)), int(sum(x >= 0.50 for x in mt)))
        del Z_gal
        return res

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    best_t10 = -1.0
    history = []

    for ep in range(1, args.epochs + 1):
        net.train()
        t_ep = time.time()
        perm = rng.permutation(N)
        losses = []
        for s_i in range(steps_per_ep):
            bi = perm[s_i * B : (s_i + 1) * B]
            # Append hard cross-mass analog for each item in batch!
            nb = hard_nbr[bi]
            nb = np.where(nb >= 0, nb, bi)
            mol_idx = np.concatenate([bi, nb])  # (2B,)

            it_q = torch.from_numpy(bi).long()
            it_m = torch.from_numpy(mol_idx).long()

            fp_m = unpack_fp_gpu(t_fp_pk[it_m].to(dev, non_blocking=True), FP_DIM)  # (2B, 2215)
            fp_q = fp_m[:B, :2048]   # Morgan-2048 of query GT
            fp_c = fp_m[:, :2048]    # Morgan-2048 of all 2B candidates (GT + hard cross-mass analogs!)

            # Exact B x 2B ground-truth Tanimoto matrix!
            inter = torch.matmul(fp_q, fp_c.T)
            t_gt = inter / (fp_q.sum(dim=1, keepdim=True) + fp_c.sum(dim=1, keepdim=True).T - inter).clamp(min=1.0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_s = net.encode_spec(
                    t_peaks[it_q].to(dev, non_blocking=True),
                    t_ppad[it_q].to(dev, non_blocking=True),
                    t_add[it_q].to(dev, non_blocking=True),
                    t_inst[it_q].to(dev, non_blocking=True),
                    t_ce[it_q].to(dev, non_blocking=True),
                    t_pmz[it_q].to(dev, non_blocking=True),
                )
                z_m = net.encode_mol(fp_m, t_mass[it_m].to(dev, non_blocking=True))
            sim = torch.matmul(z_s, z_m.T)  # (B, 2B) in [-1, 1]

            # PURE CROSS-MASS LOSS: MASK OUT exact self-matches (t_gt >= 0.98) so 100% gradient goes to cross-mass analogs!
            cm_mask = t_gt < 0.98
            w_mse = torch.where(cm_mask, torch.where(t_gt >= 0.45, 8.0, 1.0), 0.0)
            mse_l = (w_mse * (sim - t_gt) ** 2).sum() / w_mse.sum().clamp(min=1.0)
            t_masked = t_gt.masked_fill(~cm_mask, -1e4)
            s_masked = sim.masked_fill(~cm_mask, -1e4)
            p_tgt = F.softmax(t_masked / 0.08, dim=-1)
            log_p = F.log_softmax(s_masked / 0.08, dim=-1)
            kl_l = -(p_tgt * log_p).sum(dim=-1).mean()
            loss = 2.0 * mse_l + 0.30 * kl_l

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        r_c3 = eval_c3_retriever(net)
        dt = time.time() - t_ep
        eta_m = dt * (args.epochs - ep) / 60.0
        print(
            f"[s2tan] Ep {ep:2d}/{args.epochs} ({dt:.1f}s, ETA={eta_m:.1f}m) | loss={np.mean(losses):.4f} | "
            f"Top5={r_c3[5][0]:.3f} ({r_c3[5][1]}/37 >=0.55) | "
            f"Top10={r_c3[10][0]:.3f} ({r_c3[10][1]}/37 >=0.55) | "
            f"Top20={r_c3[20][0]:.3f} ({r_c3[20][1]}/37 >=0.55)",
            flush=True,
        )
        history.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "top10_tan": round(r_c3[10][0], 4), "top10_ge55": r_c3[10][1], "top20_ge55": r_c3[20][1]})
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if r_c3[10][0] >= best_t10:
            best_t10 = r_c3[10][0]
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "model_kwargs": model_kwargs, "epoch": ep, "top10_tan": best_t10}, out_dir / "spec2tanimoto_best.pt")

    print(f"[s2tan] DONE! Best Top10 mean max_Tan={best_t10:.4f} saved to {out_dir / 'spec2tanimoto_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
