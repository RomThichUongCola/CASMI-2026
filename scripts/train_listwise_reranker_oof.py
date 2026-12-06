"""Hướng 4: Listwise Isomer Reranker — 5-fold OOF (x3 seeds) on the 400 clean-val molecules.

Deployment-faithful protocol:
  - Library lock identical to Phase H13: mol_lib_max >= 0.85 OR extlib_promo -> base list kept untouched.
  - Only features reproducible on Kaggle (no GLACIER/ICEBERG gl/ice: their pip install fails on Kaggle Py3.13).
  - Pre-registered variants (no tuning on OOF): linear, mlp, attn (2-layer self-attention over the 25 candidates),
    each with rank-lock k in {0, 1, 3}.
  - Paired bootstrap (2000x) of delta MRR@25 vs base over all 400 molecules.
  - Fidelity check: the H15-style fixed rule (inv_rk + 0.20*z(PosGLACIER), margin gate 0.10) which LOST 0.008 on LB.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

K = 25
FEATS = [
    "inv_rk", "log_rk", "bvt_rr", "library_max_f", "nf_missing",
    "neural_cos_z", "neural_fp_z", "neural_score_z", "neural_std_z",
    "inv_main", "inv_prefusion", "inv_engine2", "inv_pubchem",
    "scr_v7_cos_z", "scr_v7_pair_z", "m2s_frag_z", "m2s_nl_z", "m2s_comb_z",
    "pg_z", "ng_z", "pg_raw", "ng_raw", "has_pg", "has_ng",
    "tan_c5", "tan_call", "q_lib_max", "q_ncand",
]


def _z(g: pd.Series) -> pd.Series:
    v = g.astype(float)
    sd = v.std()
    if not np.isfinite(sd) or sd < 1e-9:
        return pd.Series(0.0, index=g.index)
    return ((v - v.mean()) / sd).fillna(0.0)


def build_tensors(df: pd.DataFrame):
    df = df.copy()
    df["molecule_id"] = df["molecule_id"].astype(str)
    df = df.sort_values(["molecule_id", "sub_rk"]).reset_index(drop=True)
    g = df.groupby("molecule_id", sort=False)
    df["inv_rk"] = 1.0 / df["sub_rk"].clip(lower=1)
    df["log_rk"] = np.log(df["sub_rk"].clip(lower=1)) / math.log(25.0)
    df["bvt_rr"] = df["bvt_rr"].fillna(0.0)
    df["nf_missing"] = df["baseline_rank"].isna().astype(float)
    df["library_max_f"] = df["library_max"].fillna(0.0)
    for c in ("neural_cos_z", "neural_fp_z", "neural_score_z"):
        df[c] = df[c].fillna(0.0)
    df["neural_std_z"] = g["neural_std"].transform(_z)
    for c, nm in (("main_rank", "inv_main"), ("prefusion_rank", "inv_prefusion"), ("engine2_rank", "inv_engine2"), ("pubchem_rank", "inv_pubchem")):
        df[nm] = (1.0 / df[c].clip(lower=1)).fillna(0.0)
    for c in ("scr_v7_cos", "scr_v7_pair", "m2s_frag", "m2s_nl", "m2s_comb"):
        df[f"{c}_z"] = g[c].transform(_z)
    df["has_pg"] = df["pg_ens"].notna().astype(float)
    df["has_ng"] = df["ng_ens"].notna().astype(float)
    df["pg_raw"] = df["pg_ens"].fillna(0.0)
    df["ng_raw"] = df["ng_ens"].fillna(0.0)
    df["pg_z"] = g["pg_ens"].transform(_z)
    df["ng_z"] = g["ng_ens"].transform(_z)
    df["q_lib_max"] = g["mol_lib_max"].transform("max").fillna(0.0)
    df["q_ncand"] = g["sub_rk"].transform("count") / 25.0

    mids = list(dict.fromkeys(df["molecule_id"]))
    Q = len(mids)
    X = np.zeros((Q, K, len(FEATS)), dtype=np.float32)
    pad = np.ones((Q, K), dtype=bool)
    is_gt = np.zeros((Q, K), dtype=np.float32)
    rk = np.full((Q, K), 99, dtype=np.int64)
    pg = np.full((Q, K), np.nan, dtype=np.float32)
    meta = []
    for qi, (mid, grp) in enumerate(df.groupby("molecule_id", sort=False)):
        grp = grp.head(K)
        n = len(grp)
        X[qi, :n] = grp[FEATS].to_numpy(dtype=np.float32)
        pad[qi, :n] = False
        is_gt[qi, :n] = grp["is_gt"].to_numpy(dtype=np.float32)
        rk[qi, :n] = grp["sub_rk"].to_numpy()
        pg[qi, :n] = grp["pg_ens"].to_numpy(dtype=np.float32)
        locked = bool((grp["mol_lib_max"].max() >= 0.85) or (grp["extlib_promo"].max() > 0))
        meta.append({"mid": mid, "subclass": str(grp["subclass"].iloc[0]), "locked": locked})
    assert mids == [m["mid"] for m in meta]
    bad = ~np.isfinite(X)
    if bad.any():
        cols = [FEATS[i] for i in np.where(bad.any(axis=(0, 1)))[0]]
        print(f"[lw] WARNING non-finite features zeroed: {cols}", flush=True)
        X[bad] = 0.0
    return X, pad, is_gt, rk, pg, meta


class Reranker(nn.Module):
    def __init__(self, in_dim: int, kind: str, d: int = 64, dropout: float = 0.2):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.body = nn.Identity()
            self.head = nn.Linear(in_dim, 1)
        else:
            self.body = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
            self.layers = nn.ModuleList()
            if kind == "attn":
                self.layers = nn.ModuleList([
                    nn.TransformerEncoderLayer(d, 4, d * 2, dropout, activation="gelu", batch_first=True, norm_first=True)
                    for _ in range(2)
                ])
            self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, prior, pad):
        h = self.body(x)
        if self.kind == "attn":
            for layer in self.layers:
                h = layer(h, src_key_padding_mask=pad)
        delta = self.head(h).squeeze(-1)
        return (prior + delta).masked_fill(pad, -1e4)


def listnet_margin_loss(scores, is_gt, pad):
    has = is_gt.sum(-1) > 0
    if not has.any():
        return scores.sum() * 0.0
    s, y, p = scores[has], is_gt[has], pad[has]
    logp = F.log_softmax(s, dim=-1)
    ce = -((y / y.sum(-1, keepdim=True)) * logp).sum(-1).mean()
    gt_s = (s * y).sum(-1) / y.sum(-1)
    neg = s.masked_fill(p | (y > 0.5), -1e4).max(-1).values
    return ce + 0.5 * F.relu(0.5 - (gt_s - neg)).mean()


def prior_of(rk_t, pad_t):
    return (-2.0 * torch.log(rk_t.clamp(min=1).float())).masked_fill(pad_t, 0.0)


def train_predict(kind, Xtr, padtr, ytr, rktr, Xte, padte, rkte, seed, epochs=150):
    torch.manual_seed(seed)
    net = Reranker(Xtr.shape[-1], kind)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    Xtr_t, padtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(padtr), torch.from_numpy(ytr)
    ptr = prior_of(torch.from_numpy(rktr), padtr_t)
    for _ in range(epochs):
        net.train()
        loss = listnet_margin_loss(net(Xtr_t, ptr, padtr_t), ytr_t, padtr_t)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        padte_t = torch.from_numpy(padte)
        return net(torch.from_numpy(Xte), prior_of(torch.from_numpy(rkte), padte_t), padte_t).numpy()


def rr_from_scores(scores, is_gt, pad, lock_k: int) -> np.ndarray:
    out = np.zeros(len(scores))
    for q in range(len(scores)):
        n = int((~pad[q]).sum())
        order = list(np.argsort(-scores[q][:n], kind="mergesort"))
        if lock_k > 0:
            head = list(range(min(lock_k, n)))
            order = head + [i for i in order if i not in head]
        gt_pos = [r for r, i in enumerate(order) if is_gt[q, i] > 0.5]
        out[q] = 1.0 / (gt_pos[0] + 1) if gt_pos else 0.0
    return out


def boot(delta: np.ndarray, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    bs = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs <= 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/workspace/c2c3_dev/listwise_feats_clean400.parquet")
    ap.add_argument("--out", default="/workspace/c2c3_dev/listwise_oof_report.json")
    args = ap.parse_args()

    df = pd.read_parquet(args.feats)
    X, pad, is_gt, rk, pg, meta = build_tensors(df)
    Q = len(meta)
    locked = np.array([m["locked"] for m in meta])
    subcls = np.array([m["subclass"] for m in meta])
    unl = np.where(~locked)[0]
    print(f"[lw] Q={Q} | locked={locked.sum()} | unlocked={len(unl)} | GT-in-list unlocked={int((is_gt[unl].sum(-1)>0).sum())}", flush=True)

    base_scores = -rk.astype(np.float32)
    base_rr = rr_from_scores(base_scores, is_gt, pad, 0)
    print(f"[lw] BASE MRR@25 (all 400) = {base_rr.mean():.5f}", flush=True)

    report = {"base_mrr": float(base_rr.mean()), "n_locked": int(locked.sum()), "n_unlocked": int(len(unl)), "variants": {}}

    def summarize(name, rr):
        d = rr - base_rr
        lo, hi, p = boot(d)
        per = {s: float(d[subcls == s].mean()) for s in sorted(set(subcls))}
        n_up = int((d > 1e-9).sum()); n_dn = int((d < -1e-9).sum())
        print(f"  {name:28s} MRR={rr.mean():.5f} dMRR={d.mean():+.5f} [95%CI {lo:+.5f},{hi:+.5f}] p(d<=0)={p:.3f} | up/down={n_up}/{n_dn}", flush=True)
        print(f"  {'':28s} per-subclass d: " + ", ".join(f"{k}={v:+.4f}" for k, v in per.items()), flush=True)
        report["variants"][name] = {"mrr": float(rr.mean()), "dmrr": float(d.mean()), "ci": [lo, hi], "p_le0": p, "up": n_up, "down": n_dn, "per_subclass": per}

    # Fidelity check: H15-style fixed rule (applied to ALL queries as H15 effectively did, and to unlocked only)
    print("\n[lw] FIDELITY CHECK — H15-style rule inv_rk + 0.20*z(PosGLACIER), Rank-1 margin gate 0.10:", flush=True)
    for scope in ("all", "unlocked"):
        sc = base_scores.copy()
        for q in range(Q):
            if scope == "unlocked" and locked[q]:
                continue
            n = int((~pad[q]).sum())
            v = pg[q, :n]
            if not np.isfinite(v).any():
                continue
            v = np.nan_to_num(v, nan=np.nanmean(v))
            sd = v.std()
            if sd < 1e-6:
                continue
            comb = 1.0 / rk[q, :n] + 0.20 * (v - v.mean()) / sd
            order = np.argsort(-comb, kind="mergesort")
            if order[0] != 0 and (v[order[0]] - v[0]) < 0.10:
                order = np.array([0] + [i for i in order if i != 0])
            new = np.zeros(n, dtype=np.float32)
            new[order] = -np.arange(n, dtype=np.float32)
            sc[q, :n] = new
        summarize(f"H15rule[{scope}]", rr_from_scores(sc, is_gt, pad, 0))

    # Learned listwise variants (5-fold OOF x 3 seeds, trained & applied on UNLOCKED queries only)
    print("\n[lw] LEARNED VARIANTS (5-fold OOF x 3 seeds, unlocked only; locked keep base):", flush=True)
    for kind in ("linear", "mlp", "attn"):
        oof = np.zeros((Q, K), dtype=np.float32)
        for seed in (0, 1, 2):
            rng = np.random.default_rng(100 + seed)
            # stratified fold assignment by subclass
            folds = np.zeros(Q, dtype=int)
            for s in sorted(set(subcls[unl])):
                idx = unl[subcls[unl] == s].copy()
                rng.shuffle(idx)
                folds[idx] = np.arange(len(idx)) % 5
            for f in range(5):
                te = unl[folds[unl] == f]
                tr = unl[folds[unl] != f]
                pred = train_predict(kind, X[tr], pad[tr], is_gt[tr], rk[tr], X[te], pad[te], rk[te], seed=seed * 10 + f)
                oof[te] += pred / 3.0
        for lock_k in (0, 1, 3):
            sc = base_scores.copy()
            sc[unl] = oof[unl]
            summarize(f"{kind}[lock{lock_k}]", rr_from_scores(sc, is_gt, pad, lock_k))

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\n[lw] report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
