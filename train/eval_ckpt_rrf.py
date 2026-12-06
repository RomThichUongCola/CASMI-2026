"""Chấm một checkpoint spectrum-model bằng RRF trên bộ đánh giá Class 3 có nhãn.

Vì sao RRF chứ không phải accuracy: mô hình này không dùng một mình — nó được trộn với
hạng của pipeline theo `1/(3+b_i) + w/(3+n_i)`. Nên câu hỏi đúng là "hạng neural có
cải thiện thứ tự cuối không", không phải "neural có đoán đúng không".

Đầu vào: checkpoint (.pt do train/train_spectrum_model.py sinh), bộ eval (/tmp/rr_c3.pkl),
và một thứ hạng nền cho mỗi ca (nếu không có, dùng thứ tự xuất hiện làm nền trung tính).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "spectrum_model"))
import features as F  # noqa: E402
import model as M  # noqa: E402


def load_net(ckpt, device="cpu"):
    obj = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = obj.get("cfg") or {}
    net = M.SpectrumCandidateModel(cfg).to(device)
    net.load_state_dict(obj["state_dict"])
    net.eval()
    return net, cfg


@torch.inference_mode()
def neural_ranks(net, cfg, case, device="cpu"):
    """Trả về mảng điểm neural cho từng ứng viên (larger = better)."""
    recs = []
    for s in case["spectra"]:
        try:
            p, n = F.peaks(s["mz"], s["it"], s["prec"], cfg.get("max_peaks", 96))
        except (ValueError, TypeError):
            continue
        mode = "positive" if s.get("mode", 1) > 0 else "negative"
        mt, ai = F.metadata(s["prec"], s.get("adduct", ""), mode, None)
        recs.append((p, n, mt, ai))
    if not recs:
        return None
    sp = torch.as_tensor(np.stack([r[0] for r in recs]), dtype=torch.float32, device=device)
    ln = torch.as_tensor([r[1] for r in recs], dtype=torch.long, device=device)
    mt = torch.as_tensor(np.stack([r[2] for r in recs]), dtype=torch.float32, device=device)
    ai = torch.as_tensor([r[3] for r in recs], dtype=torch.long, device=device)
    z, phead = net.encode_spectra(sp, ln, mt, ai)
    z = z.mean(0)
    phead = phead.mean(0)
    fps, valid = [], []
    for i, (_smi, _k, _n) in enumerate(case["cands"]):
        try:
            fp = F.structure(_smi, cfg.get("fp_bits", 2048))[-1].astype(np.float32)
        except (ValueError, RuntimeError, TypeError):
            continue
        fps.append(fp); valid.append(i)
    if not valid:
        return None
    fp_t = torch.as_tensor(np.stack(fps), dtype=torch.float32, device=device)
    sc = (net.encode_molecules(fp_t) @ z) / cfg.get("temperature", 0.1)
    sc = sc + cfg.get("fp_score_weight", 2.0) * (fp_t @ phead) / cfg.get("fp_bits", 2048)
    out = np.full(len(case["cands"]), -1e9, np.float32)
    out[valid] = sc.cpu().numpy()
    return out


def mrr_with_weights(cases, neural_fn, base_fn, w, k=3.0):
    mrr = 0.0; n = 0; top1 = 0
    for case in cases:
        truth = case["key"]
        keys = [c[1] for c in case["cands"]]
        if truth not in keys:
            continue
        t = keys.index(truth)
        nb = base_fn(case)
        nn = neural_fn(case)
        if nn is None:
            continue
        # RRF: 1/(k+b) + w/(k+n)
        order_b = np.argsort(-nb, kind="stable") if nb is not None else np.arange(len(keys))
        r_b = np.empty(len(keys)); r_b[order_b] = np.arange(1, len(keys) + 1)
        order_n = np.argsort(-nn, kind="stable")
        r_n = np.empty(len(keys)); r_n[order_n] = np.arange(1, len(keys) + 1)
        fused = 1.0 / (k + r_b) + w / (k + r_n)
        rank = int(np.flatnonzero(np.argsort(-fused, kind="stable") == t)[0]) + 1
        n += 1
        mrr += 1.0 / rank
        top1 += rank == 1
    return dict(n=n, mrr=round(mrr / max(1, n), 4), top1=round(top1 / max(1, n), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval", default="/tmp/rr_c3.pkl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    net, cfg = load_net(a.ckpt)
    cases = pickle.load(open(a.eval, "rb"))
    if a.limit:
        cases = cases[:a.limit]

    cache = {}
    def neural_fn(case):
        k = id(case)
        if k not in cache:
            cache[k] = neural_ranks(net, cfg, case)
        return cache[k]

    # nền THẬT: luật mảnh cấu trúc (rr_features_runtime) — cùng thước đo đã dùng cho reranker
    sys.path.insert(0, "kaggle/rrpack")
    import rr_features_runtime as RR
    _bcache = {}

    def base_fn(case):
        k = id(case)
        if k in _bcache:
            return _bcache[k]
        sc = np.full(len(case["cands"]), -1.0, np.float32)
        for i, (smi, _key, _n) in enumerate(case["cands"]):
            inf = RR.frag_info(smi)
            if inf is None:
                continue
            masses, _m, _nf, _nr, pairs = inf
            fe = RR.features_for(masses, pairs, case["spectra"], ppm=10.0)
            sc[i] = fe["f_comb_max"]
        _bcache[k] = sc
        return sc

    rows = []
    for w in [float(x) for x in (os.environ.get('WS') or '0,0.25,0.5,0.75,1.0,1.5').split(',')]:
        r = mrr_with_weights(cases, neural_fn, base_fn, w)
        rows.append(dict(w=w, **r))
        print(f"  w={w:.2f}  n={r['n']:4d}  MRR {r['mrr']:.4f}  top1 {r['top1']:.4f}", flush=True)
    if a.out:
        json.dump(dict(ckpt=a.ckpt, rows=rows), open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
