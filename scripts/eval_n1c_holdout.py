"""Đo offline cơ chế N-1c (mạng phân tử transductive) trên holdout 400 phân tử.

Vì sao có script này
--------------------
``analyticaobscura/casmi-2026`` (LB 0,488) = v589 (0,484) + đúng một ô: N-1c dựng mạng
tương đồng phổ GIỮA CÁC TRUY VẤN TEST, rồi cộng điểm lân cận vào thứ hạng ứng viên.
+0,004 đó là so sánh chéo hai notebook, dưới bước lượng tử LB (0,008). Trước khi tiêu
một lượt nộp, đo bắt cặp trên holdout 400 phân tử bằng chính danh sách ứng viên thật.

Đầu vào
-------
- ``artifacts/holdout_runs/apexfull-ds-pub/submission.csv``: 400 danh sách ứng viên THẬT.
- ``holdout/query_keys.csv``: 1.341 phổ truy vấn (định nghĩa holdout).
- ``data/raw/train.parquet``: phổ gốc; đọc theo row group để không OOM (2,5 triệu hàng).

Đầu ra
------
``artifacts/n1c_holdout/report.json`` — MRR trước/sau, bootstrap bắt cặp, số phân tử
đổi hạng, số đổi hạng 1, và số liệu mạng (molecules/with-neighbours/edges).

CẢNH BÁO PHẠM VI: holdout là 400 phân tử lấy từ train, cùng miền với tập ẩn nhưng KHÔNG
phải tập ẩn. Mật độ mạng ở đây có thể khác. Đây là phép đo bắt cặp, không phải LB.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_holdout import metric_key  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_query_spectra(train_path: Path, keys: pd.DataFrame) -> dict[str, list[dict]]:
    """Trả về {molecule_id: [ {adduct, prec, mz, it}, ... ]} cho các phổ truy vấn."""
    want = set(keys.key.str.split("|").str[0])
    pf = pq.ParquetFile(train_path)
    meta_cols = ["inchikey14", "adduct", "num_peaks", "base_peak_intensity", "precursor_mz"]
    rows: list[dict] = []
    for g in range(pf.metadata.num_row_groups):
        part = pf.read_row_group(g, columns=meta_cols).to_pandas()
        if not len(part):
            continue
        sel = part[part.inchikey14.isin(want)]
        if not len(sel):
            continue
        sel = sel.copy()
        sel["grp_id"] = g
        sel["row_id"] = sel.index - part.index[0]
        rows.append(sel)
    if not rows:
        raise SystemExit("không tìm được hàng nào của holdout trong train.parquet")
    meta = pd.concat(rows, ignore_index=True)
    print(f"  hàng train thuộc holdout: {len(meta)} ({meta.inchikey14.nunique()} phân tử)")

    keyed = keys.copy()
    keyed["inchikey14"] = keyed.key.str.split("|").str[0]
    keyed["adduct"] = keyed.key.str.split("|").str[2]
    keyed["num_peaks"] = pd.to_numeric(keyed.key.str.split("|").str[4], errors="coerce")
    merged = keyed.merge(
        meta, on=["inchikey14", "adduct", "num_peaks"], how="left", suffixes=("", "_tr")
    )
    print(f"  phổ truy vấn khớp được: {merged.precursor_mz.notna().sum()}/{len(keyed)}")

    # đọc ms2 chỉ cho những row group thật sự cần
    by_group: dict[int, list[int]] = {}
    for r in merged[merged.precursor_mz.notna()].itertuples():
        by_group.setdefault(int(r.grp_id), []).append(int(r.row_id))
    peak_of: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for rg, local_rows in by_group.items():
        tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
        mz_col = tbl.column("ms2_mzs").to_pylist()
        it_col = tbl.column("ms2_normalized_intensities").to_pylist()
        for row in local_rows:
            if row < len(mz_col):
                peak_of[(rg, row)] = (
                    np.asarray(mz_col[row], dtype=float),
                    np.asarray(it_col[row], dtype=float),
                )
    out: dict[str, list[dict]] = {}
    for r in merged[merged.precursor_mz.notna()].itertuples():
        peaks = peak_of.get((int(r.grp_id), int(r.row_id)))
        if peaks is None or not len(peaks[0]):
            continue
        out.setdefault(r.molecule_id, []).append(
            dict(adduct=str(r.adduct), prec=float(r.precursor_mz), mz=peaks[0], it=peaks[1])
        )
    return out


def build_network(spectra: dict[str, list[dict]], tau: float = 0.6, min_peaks: int = 6):
    """Dựng SP + cạnh, đúng như ô N-1c."""
    SP: dict[str, dict[str, tuple]] = {}
    for m, items in spectra.items():
        for s in items:
            if s["adduct"] not in ("[M+H]+", "[M-H]-"):
                continue
            pr = s["prec"]
            mz, it = s["mz"], s["it"]
            if not len(mz) or not len(it):
                continue
            it = it / max(float(np.max(it)), 1e-9)
            keep = mz < pr - 1.5
            mz, it = mz[keep], it[keep]
            if not len(mz):
                continue
            kb = np.round(mz, 2)
            u, inv = np.unique(kb, return_inverse=True)
            w = np.zeros(len(u))
            np.maximum.at(w, inv, it)
            o = np.argsort(-w)[:120]
            u, w = u[o], np.sqrt(w[o])
            oo = np.argsort(u)
            SP.setdefault(m, {})[s["adduct"]] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)

    def mcos(a, b):
        (ma, ia, pa), (mb, ib, pb) = a, b
        sh = pa - pb
        cand = []
        for i in range(len(ma)):
            for off in (0.0, sh):
                lo = np.searchsorted(mb, ma[i] - off - 0.0101)
                hi = np.searchsorted(mb, ma[i] - off + 0.0101, "right")
                for j in range(lo, hi):
                    cand.append((ia[i] * ib[j], i, j))
        cand.sort(reverse=True)
        ui, uj, s, n = set(), set(), 0.0, 0
        for v, i, j in cand:
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j); s += v; n += 1
        return s, n

    K = sorted(SP)
    E: dict[str, list[tuple[str, float]]] = {}
    for x in range(len(K)):
        for y in range(x + 1, len(K)):
            best = None
            for ad in set(SP[K[x]]) & set(SP[K[y]]):
                s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
                if n >= min_peaks and s >= tau and (best is None or s > best):
                    best = s
            if best is not None:
                E.setdefault(K[x], []).append((K[y], best))
                E.setdefault(K[y], []).append((K[x], best))
    return SP, E


def rerank(lists: dict[str, list[str]], E, lam=0.25):
    fp_cache: dict[str, object] = {}

    def fp(s):
        if s not in fp_cache:
            m = Chem.MolFromSmiles(s)
            fp_cache[s] = _FP.GetFingerprint(m) if m is not None else None
        return fp_cache[s]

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
        for b, w in nb:
            lb = lists.get(b, [])[:5]
            if not lb:
                continue
            p = 1 / np.arange(1, len(lb) + 1)
            p = p / p.sum()
            jf = [(fp(j), pp) for j, pp in zip(lb, p)]
            for i, c in enumerate(lst):
                fi = fp(c)
                if fi is None:
                    continue
                N[i] += w ** 4 * sum(
                    pp * DataStructs.TanimotoSimilarity(fi, fj) for fj, pp in jf if fj is not None
                )
        order = np.argsort(-(z(base) + lam * z(N)), kind="stable")
        nl = [lst[i] for i in order]
        if nl != lst:
            changed += 1
            top1 += nl[0] != lst[0]
        out[m] = nl
    return out, changed, top1


def rr_of(lst: list[str], want: str | None, max_rank: int = 25) -> float:
    if not want:
        return 0.0
    for i, s in enumerate(lst[:max_rank], start=1):
        if metric_key(s) == want:
            return 1.0 / i
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="artifacts/holdout_runs/apexfull-ds-pub/submission.csv")
    ap.add_argument("--truth", default="holdout/truth.csv")
    ap.add_argument("--keys", default="holdout/query_keys.csv")
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--lams", default="0.25,0.5,1.0")
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--out", default="artifacts/n1c_holdout")
    ap.add_argument("--n-boot", type=int, default=8000)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    keys = pd.read_csv(args.keys)
    print(f"phổ truy vấn holdout: {len(keys)}")
    spectra = load_query_spectra(Path(args.train), keys)
    print(f"  phân tử dựng được phổ: {len(spectra)}")

    SP, E = build_network(spectra, tau=args.tau)
    n_edges = sum(len(v) for v in E.values()) // 2
    print(f"mạng: {len(SP)} phân tử có phổ, {len(E)} có hàng xóm, {n_edges} cạnh")

    sub = pd.read_csv(args.sub, dtype=str, keep_default_na=False)
    lists = {
        m: [s for s in str(v).split(";") if s]
        for m, v in zip(sub.molecule_id, sub.smiles)
    }
    truth = pd.read_csv(args.truth)
    want = {r.molecule_id: metric_key(r.smiles) for r in truth.itertuples()}
    group = dict(zip(truth.molecule_id, truth.group))

    before = np.array([rr_of(lists.get(m, []), want.get(m)) for m in lists])
    sweep = {}
    chosen = None
    for lam in [float(x) for x in str(args.lams).split(",")]:
        new_l, changed_l, top1_l = rerank(lists, E, lam=lam)
        after_l = np.array([rr_of(new_l.get(m, []), want.get(m)) for m in lists])
        d_l = after_l - before
        sweep[lam] = dict(mrr_after=round(float(after_l.mean()), 6),
                          delta=round(float(d_l.mean()), 6),
                          lists_changed=changed_l, top1_changed=top1_l,
                          better=int((d_l > 0).sum()), worse=int((d_l < 0).sum()))
        print(f"  lam={lam}: after={after_l.mean():.6f} delta={d_l.mean():+.6f} "
              f"lists_changed={changed_l} top1_changed={top1_l}")
        if chosen is None:
            chosen, new, changed, top1, after, delta = lam, new_l, changed_l, top1_l, after_l, d_l

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(delta), size=(args.n_boot, len(delta)))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])

    rows = []
    for m in lists:
        rows.append(dict(molecule_id=m, group=group.get(m), rr_before=rr_of(lists[m], want.get(m)),
                         rr_after=rr_of(new.get(m, []), want.get(m)),
                         has_neighbor=m in E, n_neighbors=len(E.get(m, []))))
    pd.DataFrame(rows).to_csv(out_dir / "per_molecule.csv", index=False)

    report = {
        "lam": chosen, "sweep": sweep, "tau": args.tau,
        "molecules": len(lists), "with_spectra": len(SP),
        "with_neighbors": len(E), "edges": n_edges,
        "mrr_before": round(float(before.mean()), 6),
        "mrr_after": round(float(after.mean()), 6),
        "delta": round(float(delta.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "p_better": round(float((boot > 0).mean()), 4),
        "lists_changed": changed, "top1_changed": top1,
        "better": int((delta > 0).sum()), "worse": int((delta < 0).sum()),
        "subset_with_neighbors": {
            "n": len(E),
            "mrr_before": round(float(before[[m in E for m in lists]].mean()), 6) if E else None,
            "mrr_after": round(float(after[[m in E for m in lists]].mean()), 6) if E else None,
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
