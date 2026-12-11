"""Chất lượng RIÊNG của mô hình phổ→cấu trúc: nó xếp đáp án lên hạng mấy.

Vì sao không dùng MRR sau trộn RRF như `eval_ckpt_rrf.py`: tầng trộn nhận hạng neural
làm đầu vào, nên thứ quyết định là **phân bố hạng neural của đáp án**, không phải điểm
cuối. Mô hình đồ chơi trong notebook 0.472 nói đúng điều này: lợi ích của trộn chỉ đến
khi mô hình neural xếp đáp án lên đầu đủ thường xuyên (μ đủ lớn).

Nên ở đây đo trực tiếp, cho từng bộ đánh giá:
  - top1  : tỉ lệ đáp án đứng hạng 1 theo thứ hạng neural
  - mrr   : trung bình 1/hạng neural của đáp án
  - base_top1 / base_mrr : cùng hai số nhưng theo luật nền (f_comb_max) — để biết
    mô hình neural có hơn luật nền hay không.

Không tính base_fn trừ khi được yêu cầu (nó là phần chậm nhất), nên chạy nhanh hơn
nhiều so với eval_ckpt_rrf.
"""
from __future__ import annotations

import argparse
import json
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
def neural_scores(net, cfg, case, device="cpu"):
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
        fps.append(fp)
        valid.append(i)
    if not valid:
        return None
    fp_t = torch.as_tensor(np.stack(fps), dtype=torch.float32, device=device)
    sc = (net.encode_molecules(fp_t) @ z) / cfg.get("temperature", 0.1)
    sc = sc + cfg.get("fp_score_weight", 2.0) * (fp_t @ phead) / cfg.get("fp_bits", 2048)
    out = np.full(len(case["cands"]), -1e9, np.float32)
    out[valid] = sc.cpu().numpy()
    return out


def rank_of_truth(scores, truth_idx):
    order = np.argsort(-scores, kind="stable")
    return int(np.flatnonzero(order == truth_idx)[0]) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval", default="/tmp/rr_c3.pkl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--with-base", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    net, cfg = load_net(a.ckpt)
    cases = pickle.load(open(a.eval, "rb"))
    if a.limit:
        cases = cases[:a.limit]

    base_fn = None
    if a.with_base:
        sys.path.insert(0, "kaggle/rrpack")
        import rr_features_runtime as RR

        def base_fn(case):
            sc = np.full(len(case["cands"]), -1.0, np.float32)
            for i, (smi, _k, _n) in enumerate(case["cands"]):
                inf = RR.frag_info(smi)
                if inf is None:
                    continue
                masses, _m, _nf, _nr, pairs = inf
                sc[i] = RR.features_for(masses, pairs, case["spectra"], ppm=10.0)["f_comb_max"]
            return sc

    ranks, branks, sec = [], [], []
    import time
    t0 = time.time()
    for j, case in enumerate(cases):
        truth = case["key"]
        keys = [c[1] for c in case["cands"]]
        if truth not in keys:
            continue
        t = keys.index(truth)
        sc = neural_scores(net, cfg, case)
        if sc is None:
            continue
        ranks.append(rank_of_truth(sc, t))
        if base_fn is not None:
            branks.append(rank_of_truth(base_fn(case), t))
        if (j + 1) % 50 == 0:
            print(f"  {j+1}/{len(cases)} | {time.time()-t0:.0f}s", flush=True)

    r = np.asarray(ranks)
    res = dict(ckpt=a.ckpt, eval=a.eval, n=int(len(r)),
               top1=round(float((r == 1).mean()), 4),
               top3=round(float((r <= 3).mean()), 4),
               mrr=round(float((1.0 / r).mean()), 4),
               median_rank=float(np.median(r)), seconds=round(time.time() - t0, 1))
    if branks:
        b = np.asarray(branks)
        res.update(base_top1=round(float((b == 1).mean()), 4),
                   base_mrr=round(float((1.0 / b).mean()), 4),
                   base_median_rank=float(np.median(b)))
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
