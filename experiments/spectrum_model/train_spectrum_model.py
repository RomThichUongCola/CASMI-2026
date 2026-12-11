"""Vòng huấn luyện cho SpectrumCandidateModel (mô hình spectrum↔structure của sanpier).

Tác giả phát hành features.py / model.py / inference.py và config.json nhưng KHÔNG phát hành
vòng train. Script này dựng lại, dựa đúng công thức trong inference.py:

    score(candidate) = <emb(phổ), emb(cấu trúc)> / T  +  w_fp * (fp @ p) / fp_bits

với `p` là head fingerprint. Loss:
  - contrastive (InfoNCE) giữa embedding phổ (trung bình qua các phổ của phân tử) và embedding
    cấu trúc của ứng viên đúng, với hard negatives trong cùng danh sách;
  - BCE trên head fingerprint (aux_weight như config).

Điểm khác biệt duy nhất ta chủ động: `--enveda` để thêm phổ Enveda-180 (dữ liệu ngoài, CC-BY-4.0)
vào tập train. Config của tác giả ghi `external_paths: []`, tức mô hình chưa từng thấy dữ liệu này.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "spectrum_model"))
import features as F  # noqa: E402
import model as M  # noqa: E402

TRAIN_COLS = ["inchikey14", "normalized_smiles", "precursor_mz", "adduct", "ionization_mode",
              "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]


def build_molecules(train_path, n_rowgroups, seed, fp_bits, max_peaks, no_cache=False):
    """(molecules[key] = {smiles, fp, spectra[(peaks, len, meta, adduct_id)]})

    Nạp dữ liệu là nút thắt (RDKit tautomer + fingerprint cho từng cấu trúc mới). Cache thô sang
    `.npz` để lần chạy sau bỏ qua; corpus là tất định nên cache an toàn.
    """
    cache = Path("/kaggle/working") / f".molcache_{n_rowgroups}_{fp_bits}.npz" if no_cache else Path(train_path).parent / f".molcache_{Path(train_path).stem}_{n_rowgroups}_{fp_bits}_{max_peaks}.npz"
    if no_cache:
        cache = Path("/dev/null")
    if cache.exists() and not no_cache:
        z = np.load(cache, allow_pickle=True)
        keys = list(z["keys"])
        mols = {}
        offs = z["offs"]
        sp_p, sp_l, sp_m, sp_a = z["sp_p"], z["sp_l"], z["sp_m"], z["sp_a"]
        for i, k in enumerate(keys):
            lo, hi = int(offs[i]), int(offs[i + 1])
            mols[str(k)] = dict(smiles=str(z["smiles"][i]), fp=z["fp"][i].astype(np.float32),
                                spectra=[(sp_p[j], int(sp_l[j]), sp_m[j], int(sp_a[j]))
                                         for j in range(lo, hi)])
        print(f"[train] cache {cache.name}: {len(mols):,} phan tu / {len(sp_l):,} pho", flush=True)
        return mols

    pf = pq.ParquetFile(train_path)
    mols = {}
    nsp = 0
    for rg in range(min(n_rowgroups, pf.metadata.num_row_groups)):
        d = pf.read_row_group(rg, columns=TRAIN_COLS).to_pandas()
        for r in d.itertuples(index=False):
            key = str(r.inchikey14)[:14]
            try:
                p, ln = F.peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), max_peaks)
            except (ValueError, TypeError):
                continue
            if ln < 3:
                continue
            ce = getattr(r, "collision_energy_ev", None)
            mt, ai = F.metadata(float(r.precursor_mz), str(r.adduct), str(r.ionization_mode), ce)
            rec = mols.get(key)
            if rec is None:
                try:
                    _k, canon, _f, _m, fp = F.structure(str(r.normalized_smiles), fp_bits)
                except (ValueError, RuntimeError, TypeError):
                    continue
                rec = dict(smiles=canon, fp=fp.astype(np.float32), spectra=[])
                mols[key] = rec
            rec["spectra"].append((p, ln, mt, ai))
            nsp += 1
        print(f"[train] rg {rg}: {len(mols):,} phan tu / {nsp:,} pho", flush=True)

    keys = list(mols)
    if no_cache:
        print(f"[train] bo qua ghi cache (no-cache): {len(mols):,} phan tu / {nsp:,} pho", flush=True)
        return mols
    offs = np.zeros(len(keys) + 1, np.int64)
    for i, k in enumerate(keys):
        offs[i + 1] = offs[i] + len(mols[k]["spectra"])
    allsp = [s for k in keys for s in mols[k]["spectra"]]
    np.savez(cache, keys=np.array(keys, dtype=object),
             smiles=np.array([mols[k]["smiles"] for k in keys], dtype=object),
             fp=np.stack([mols[k]["fp"] for k in keys]).astype(np.float16), offs=offs,
             sp_p=np.stack([s[0] for s in allsp]).astype(np.float16), sp_l=np.array([s[1] for s in allsp]),
             sp_m=np.stack([s[2] for s in allsp]).astype(np.float16), sp_a=np.array([s[3] for s in allsp]))
    print(f"[train] ghi cache {cache}", flush=True)
    return mols


def add_enveda(mols, path, n_max, seed, fp_bits, max_peaks):
    """Thêm phổ Enveda cho các cấu trúc ĐÃ có trong mols, và cả cấu trúc mới."""
    rng = np.random.default_rng(seed)
    cols = ["inchikey", "smiles", "pepmass", "adduct", "ionmode", "mzs", "intensities"]
    added_new = added_to_existing = 0
    pf = pq.ParquetFile(path)
    seen = 0
    for rg in range(pf.metadata.num_row_groups):
        d = pf.read_row_group(rg, columns=cols).to_pandas()
        for r in d.itertuples(index=False):
            if n_max and seen >= n_max:
                return mols, added_new, added_to_existing
            key = str(r.inchikey)[:14]
            try:
                pm = float(str(r.pepmass))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(pm) or pm <= 0:
                continue
            try:
                p, ln = F.peaks(r.mzs, r.intensities, pm, max_peaks)
            except (ValueError, TypeError):
                continue
            if ln < 3:
                continue
            mode = "positive" if str(r.ionmode).lower().startswith(("esi pos", "positive", "pos")) else "negative"
            mt, ai = F.metadata(pm, str(r.adduct), mode, None)
            rec = mols.get(key)
            if rec is None:
                try:
                    _k, canon, _f, _m, fp = F.structure(str(r.smiles), fp_bits)
                except (ValueError, RuntimeError, TypeError):
                    continue
                rec = dict(smiles=canon, fp=fp.astype(np.float32), spectra=[])
                mols[key] = rec
                added_new += 1
            else:
                added_to_existing += 1
            rec["spectra"].append((p, ln, mt, ai))
            seen += 1
        print(f"[enveda] rg {rg}: +{seen:,} pho, {added_new:,} cau truc moi", flush=True)
    return mols, added_new, added_to_existing


def split_keys(keys, seed, frac):
    order = sorted(keys, key=lambda k: hashlib.sha256((str(seed) + k).encode()).hexdigest())
    nv = max(2, int(len(order) * frac))
    return set(order[:nv]), set(order[nv:])


def batches(keys, mols, nearest, bs, hard_neg, neg_pool, rng, fp_bits):
    """Sinh batch: (tensor phổ, len, meta, adduct, fp ứng viên, nhãn)."""
    keys = list(keys)
    rng.shuffle(keys)
    for s in range(0, len(keys) - bs + 1, bs):
        chunk = keys[s:s + bs]
        sp_recs, cand_fp, labels = [], [], []
        for i, k in enumerate(chunk):
            specs = mols[k]["spectra"]
            p, ln, mt, ai = specs[rng.integers(len(specs))]
            sp_recs.append((p, ln, mt, ai))
            cands = [mols[k]["fp"]]
            want = hard_neg + 1
            for kk in nearest.get(k, []):
                if len(cands) >= want:
                    break
                if kk != k and kk in mols:
                    cands.append(mols[kk]["fp"])
            while len(cands) < min(neg_pool, 1 + hard_neg):
                kk = chunk[rng.integers(len(chunk))]
                if kk != k:
                    cands.append(mols[kk]["fp"])
            lab = np.zeros(len(cands), np.float32)
            lab[0] = 1.0
            cand_fp.append(np.stack(cands))
            labels.append(lab)
        nmax = max(len(c) for c in cand_fp)
        fp_arr = np.zeros((len(chunk), nmax, fp_bits), np.float32)
        lab_arr = np.zeros((len(chunk), nmax), np.float32)
        for i, (c, l) in enumerate(zip(cand_fp, labels)):
            fp_arr[i, :len(c)] = c
            lab_arr[i, :len(c)] = l
        yield (np.stack([r[0] for r in sp_recs]), np.asarray([r[1] for r in sp_recs]),
               np.stack([r[2] for r in sp_recs]), np.asarray([r[3] for r in sp_recs]),
               fp_arr, lab_arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--enveda", default="")
    ap.add_argument("--rowgroups", type=int, default=4)
    ap.add_argument("--enveda-max", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--init", default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hard-neg", type=int, default=8)
    ap.add_argument("--neg-pool", type=int, default=32)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--embedding", type=int, default=192)
    ap.add_argument("--fp-bits", type=int, default=2048)
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="train/ckpt")
    a = ap.parse_args()

    import torch
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    t0 = time.time()
    mols = build_molecules(a.train, a.rowgroups, a.seed, a.fp_bits, a.max_peaks, no_cache=a.no_cache)
    if a.enveda:
        mols, new_k, add_sp = add_enveda(mols, a.enveda, a.enveda_max, a.seed, a.fp_bits, a.max_peaks)
        print(f"[enveda] {new_k:,} cau truc moi, {add_sp:,} pho them vao cau truc da co", flush=True)
    keys = list(mols)
    va, tr = split_keys(keys, a.seed, 0.1)
    print(f"[train] {len(tr):,} train / {len(va):,} validation | {sum(len(m['spectra']) for m in mols.values()):,} pho | {time.time()-t0:.0f}s", flush=True)

    # láng giềng theo fingerprint (hard negatives)
    fp_all = np.stack([mols[k]["fp"] for k in keys])
    print("[train] tinh ma tran tuong dong cho hard negatives…", flush=True)
    nearest = {}
    B = 512
    for s in range(0, len(keys), B):
        blk = fp_all[s:s + B].astype(np.float32)
        sim = blk @ fp_all.T / a.fp_bits
        for i, k in enumerate(keys[s:s + B]):
            idx = np.argsort(-sim[i])[1:a.hard_neg + 4]
            nearest[k] = [keys[j] for j in idx]
        if (s // B) % 20 == 0:
            print(f"  {s}/{len(keys)}", flush=True)

    cfg = dict(width=a.width, heads=a.heads, layers=a.layers, embedding=a.embedding,
               fp_bits=a.fp_bits, dropout=0.1, temperature=a.temperature,
               aux_weight=a.aux_weight, fp_score_weight=2.0)
    net = M.SpectrumCandidateModel(cfg)
    if a.init and os.path.exists(a.init):
        obj = torch.load(a.init, map_location="cpu", weights_only=False)
        sd = obj.get("state_dict", obj)
        net.load_state_dict(sd, strict=False)
        print("[train] khoi tao tu", a.init, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    net.train()

    def to_t(x, dt): return torch.as_tensor(x, dtype=dt)

    step = 0
    t1 = time.time()
    for ep in range(a.epochs):
        for sp, ln, mt, ai, fp, lab in batches(tr, mols, nearest, a.bs, a.hard_neg, a.neg_pool, rng, a.fp_bits):
            z, phead = net.encode_spectra(to_t(sp, torch.float32), to_t(ln, torch.long),
                                          to_t(mt, torch.float32), to_t(ai, torch.long))
            mem = net.encode_molecules(to_t(fp, torch.float32))           # (B, Nc, E)
            logits = (mem @ z.unsqueeze(-1)).squeeze(-1) / cfg["temperature"]
            loss_c = torch.nn.functional.cross_entropy(logits, to_t(lab.argmax(1), torch.long))
            bce = torch.nn.functional.binary_cross_entropy_with_logits(phead, to_t(fp[:, 0], torch.float32))
            loss = loss_c + cfg["aux_weight"] * bce
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % 20 == 0:
                acc = (logits.argmax(1) == to_t(lab.argmax(1), torch.long)).float().mean().item()
                print(f"[train] ep{ep} step {step} loss {loss.item():.4f} (c {loss_c.item():.4f}) "
                      f"acc {acc:.3f} | {time.time()-t1:.0f}s", flush=True)
            if a.steps and step >= a.steps * (ep + 1):
                break
        os.makedirs(a.out, exist_ok=True)
        ck = os.path.join(a.out, f"ep{ep+1}.pt")
        torch.save(dict(state_dict=net.state_dict(), cfg=cfg, step=step), ck)
        print(f"[train] luu {ck}", flush=True)

    json.dump(dict(cfg=cfg, steps=step, train=len(tr), val=len(va),
                   seconds=round(time.time() - t0, 1)), open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
