"""Quét tham số cơ chế N-1c (mạng phân tử transductive) trên holdout 400 phân tử.

Vì sao có script này
--------------------
Notebook công khai 0,492 chỉ quét MỘT tham số (LAM) trên LB; các hằng số còn lại
(TAU biên, số đỉnh khớp tối thiểu, số mũ w^4, độ sâu top-5 của hàng xóm, tập adduct)
là mặc định chưa ai đo. Mỗi điểm trên LB giá 1/5 lượt nộp mỗi ngày, nên trước khi
tiêu lượt phải biết tham số nào làm cơ chế tốt lên và tham số nào chỉ thêm nhiễu.

Khác ``eval_n1c_holdout.py`` ở ba điểm:
  1. tách (s, n) của từng cặp phân tử ra khỏi ngưỡng, nên một lần dựng cặp cho mọi TAU;
  2. quét được số mũ, độ sâu hàng xóm, tập adduct, và chế độ bảo vệ hạng 1;
  3. in bảng so sánh mọi biến thể trên cùng một phổ và cùng một danh sách ứng viên.

CẢNH BÁO PHẠM VI: holdout là 400 phân tử lấy từ train. Mật độ mạng ở tập ẩn có thể
khác, và baseline ở đây (MRR ~0,805) cao hơn LB thật (0,492) rất nhiều, nên hiệu ứng
tuyệt đối không chuyển thẳng sang LB. Dùng để loại biến thể có hại, không để ước lượng điểm.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_n1c_holdout import load_query_spectra, rr_of  # noqa: E402
from score_holdout import metric_key  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_ADDUCTS_PROTON = ("[M+H]+", "[M-H]-")


def build_sp(spectra, adducts, top_peaks=120, prec_cut=1.5):
    """Đúng ô N-1c: cắt đỉnh dưới precursor, làm tròn 0,01 Da, giữ ``top_peaks`` đỉnh mạnh nhất."""
    SP = {}
    keep_ad = set(adducts)
    for m, items in spectra.items():
        for s in items:
            ad = s["adduct"]
            if ad not in keep_ad:
                continue
            mz, it, pr = s["mz"], s["it"], s["prec"]
            if not len(mz) or not len(it):
                continue
            it = it / max(float(np.max(it)), 1e-9)
            k = mz < pr - prec_cut
            mz, it = mz[k], it[k]
            if not len(mz):
                continue
            kb = np.round(mz, 2)
            u, inv = np.unique(kb, return_inverse=True)
            w = np.zeros(len(u))
            np.maximum.at(w, inv, it)
            o = np.argsort(-w)[:top_peaks]
            u, w = u[o], np.sqrt(w[o])
            oo = np.argsort(u)
            SP.setdefault(m, {})[ad] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
    return SP


def pair_scores(SP, cross_adduct_shift=False):
    """Trả về {(a,b): (s, n, same_adduct)} cho mọi cặp phân tử, KHÔNG phụ thuộc ngưỡng."""
    def mcos(A, B, shifts):
        ma, ia, pa = A
        mb, ib, pb = B
        cand = []
        for i in range(len(ma)):
            for off in shifts:
                lo = np.searchsorted(mb, ma[i] - off - 0.0101)
                hi = np.searchsorted(mb, ma[i] - off + 0.0101, "right")
                for j in range(lo, hi):
                    cand.append((ia[i] * ib[j], i, j))
        cand.sort(reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj:
                continue
            ui.add(i)
            uj.add(j)
            s += v
            n += 1
        return s, n

    K = sorted(SP)
    out = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            a, b = K[x], K[y]
            best = (0.0, 0, False)
            for ad_a in SP[a]:
                for ad_b in SP[b]:
                    same = ad_a == ad_b
                    sh = SP[a][ad_a][2] - SP[b][ad_b][2]
                    shifts = (0.0, sh) if (same or cross_adduct_shift) else (0.0,)
                    s, n = mcos(SP[a][ad_a], SP[b][ad_b], shifts)
                    if (s, n) > (best[0], best[1]):
                        best = (s, n, same)
            out[(a, b)] = best
    return out


def edges_from(pairs, tau, min_peaks):
    E = {}
    for (a, b), (s, n, _same) in pairs.items():
        if n >= min_peaks and s >= tau:
            E.setdefault(a, []).append((b, s))
            E.setdefault(b, []).append((a, s))
    return E


def rerank(lists, E, lam, exponent=4.0, depth=5, protect_top1=False):
    cache = {}

    def fp(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            cache[s] = _FP.GetFingerprint(m) if m is not None else None
        return cache[s]

    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    changed = top1 = 0
    out = {}
    for m, lst in lists.items():
        lst = lst[:25]
        nb = E.get(m, [])
        if not nb or len(lst) <= 1:
            out[m] = lst
            continue
        base = -np.log(np.arange(1, len(lst) + 1))
        N = np.zeros(len(lst))
        my_fp = [fp(c) for c in lst]
        for b, w in nb:
            lb = lists.get(b, [])[:depth]
            if not lb:
                continue
            p = 1 / np.arange(1, len(lb) + 1)
            p = p / p.sum()
            jf = [(fp(j), pp) for j, pp in zip(lb, p)]
            coef = w ** exponent
            for i, fi in enumerate(my_fp):
                if fi is None:
                    continue
                N[i] += coef * sum(
                    pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None
                )
        score = z(base) + lam * z(N)
        if protect_top1:
            order = [0] + list(1 + np.argsort(-score[1:], kind="stable"))
        else:
            order = list(np.argsort(-score, kind="stable"))
        nl = [lst[i] for i in order]
        if nl != lst:
            changed += 1
            top1 += nl[0] != lst[0]
        out[m] = nl
    return out, changed, top1


def evaluate(lists, want, E, **kw):
    before = np.array([rr_of(lists.get(m, []), want.get(m)) for m in lists])
    new, changed, top1 = rerank(lists, E, **kw)
    after = np.array([rr_of(new.get(m, []), want.get(m)) for m in lists])
    d = after - before
    return dict(mrr=round(float(after.mean()), 6), delta=round(float(d.mean()), 6),
                changed=changed, top1=top1, better=int((d > 0).sum()), worse=int((d < 0).sum())), d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="artifacts/holdout_runs/apexfull-ds-pub/submission.csv")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--keys", default="holdout/query_keys.csv")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--out", default="artifacts/n1c_sweep")
    ap.add_argument("--taus", default="0.5,0.6,0.7,0.8")
    ap.add_argument("--min-peaks", default="4,6,8")
    ap.add_argument("--lams", default="0.25,0.35,0.45,0.55")
    ap.add_argument("--exponents", default="2,4,6")
    ap.add_argument("--depths", default="3,5,10")
    ap.add_argument("--n-boot", type=int, default=8000)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = pd.read_csv(args.keys)
    spectra = load_query_spectra(Path(args.train), keys)
    print(f"phân tử dựng được phổ: {len(spectra)}", flush=True)

    sub = pd.read_csv(args.sub, dtype=str, keep_default_na=False)
    lists = {m: [s for s in str(v).split(";") if s] for m, v in zip(sub.molecule_id, sub.smiles)}
    truth = pd.read_csv(args.truth)
    want = {r.molecule_id: metric_key(r.smiles) for r in truth.itertuples()}
    before = np.array([rr_of(lists.get(m, []), want.get(m)) for m in lists])
    print(f"MRR nền (không mạng): {before.mean():.6f}", flush=True)

    results = []
    for adducts, label in [(_ADDUCTS_PROTON, "proton"), (None, "all")]:
        sp = build_sp(spectra, adducts) if adducts else build_sp(spectra, {
            a for items in spectra.values() for a in {s["adduct"] for s in items}
        })
        for cross in ([False, True] if label == "all" else [False]):
            pairs = pair_scores(sp, cross_adduct_shift=cross)
            for tau, mp in itertools.product([float(x) for x in args.taus.split(",")],
                                             [int(x) for x in args.min_peaks.split(",")]):
                E = edges_from(pairs, tau, mp)
                n_edges = sum(len(v) for v in E.values()) // 2
                for lam, ex, dp in itertools.product(
                        [float(x) for x in args.lams.split(",")],
                        [float(x) for x in args.exponents.split(",")],
                        [int(x) for x in args.depths.split(",")]):
                    for pt1 in (False, True):
                        stats, d = evaluate(lists, want, E, lam=lam, exponent=ex,
                                            depth=dp, protect_top1=pt1)
                        r = dict(adducts=label, cross_shift=cross, tau=tau, min_peaks=mp,
                                 edges=n_edges, with_neighbors=len(E), lam=lam, exponent=ex,
                                 depth=dp, protect_top1=pt1, **stats)
                        results.append(r)
                print(f"[{label} cross={cross} tau={tau} mp={mp}] "
                      f"cạnh={n_edges} có-hàng-xóm={len(E)}", flush=True)

    df = pd.DataFrame(results)
    df.to_csv(out_dir / "grid.csv", index=False)
    print("\n=== TOP 25 theo delta (loại cấu hình bảo vệ hạng 1) ===")
    a = df[~df.protect_top1].sort_values("delta", ascending=False).head(25)
    print(a[["adducts", "tau", "min_peaks", "lam", "exponent", "depth", "edges",
             "changed", "top1", "delta", "better", "worse"]].to_string(index=False))
    print("\n=== TOP 15 có bảo vệ hạng 1 ===")
    b = df[df.protect_top1].sort_values("delta", ascending=False).head(15)
    print(b[["adducts", "tau", "min_peaks", "lam", "exponent", "depth", "edges",
             "changed", "delta", "better", "worse"]].to_string(index=False))
    print("\n=== baseline của tác giả (tau 0.6, mp 6, exp 4, depth 5) ===")
    c = df[(df.adducts == "proton") & (df.tau == 0.6) & (df.min_peaks == 6)
           & (df.exponent == 4) & (df.depth == 5)]
    print(c[["lam", "protect_top1", "changed", "top1", "delta", "better", "worse"]].to_string(index=False))
    (out_dir / "report.json").write_text(json.dumps(dict(
        mrr_before=round(float(before.mean()), 6), rows=len(df)), indent=2))


if __name__ == "__main__":
    main()
