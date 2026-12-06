"""Quet ham GOP qua cac hang xom — mien phi, chay offline tren ma tran da luu.

Phat hien dan den script nay: voi 97,7% phan tu Class 2, dap an LA ung vien gan nhat voi
it nhat mot hang xom pho (trung vi 30/200 hang xom). Tuc la TON TAI cach dan trong so dua
dap an len dau — ham gop hien tai (`max_j T_ij * sim_j^3`) chi khong phai cach do.

Nen day la bai toan toi uu hoa mien phi: thu nhieu ham gop khac nhau tren cung ma tran
Tanimoto da luu, khong ton mot giay GPU nao.
"""
from __future__ import annotations
import argparse, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from casmi.analog import pairwise_tanimoto, popcount
from casmi.harness import CLASS1, CLASS2
from casmi.validation import bootstrap, paired

ARTIFACTS = __import__("pathlib").Path("artifacts")
MAX_RANK = 25


def _T(rec):
    nb = rec.get("nb_fp")
    if nb is None or nb.shape[0] == 0 or not rec["cand_ok"].any():
        return np.zeros((len(rec["cand_keys"]), 0), dtype=np.float32)
    return pairwise_tanimoto(rec["cand_fp"], popcount(rec["cand_fp"]), nb, rec["nb_count"])


def _ranks(a):
    o = np.argsort(-a, kind="stable"); r = np.empty(len(a)); r[o] = np.arange(1, len(a) + 1)
    return r


def aggregations(T, w):
    """Tra ve dict ten -> mang diem theo ung vien."""
    out = {}
    if T.shape[1] == 0:
        z = np.zeros(T.shape[0], dtype=np.float32)
        return {k: z for k in ("max_sim3", "max_trần", "sum_sim3", "sum_sim1",
                               "vote_argmax", "vote_top3", "rrf_hang_xom", "near_tie")}
    out["max_sim3"] = (T * (w ** 3)[None, :]).max(1)
    out["max_trần"] = T.max(1)
    out["sum_sim3"] = T @ (w ** 3) / ((w ** 3).sum() + 1e-9)
    out["sum_sim1"] = T @ w / (w.sum() + 1e-9)
    # BAU CHON: dem so hang xom ma ung vien nay la gan nhat
    am = np.argmax(T, axis=0)
    v = np.zeros(T.shape[0], dtype=np.float32)
    np.add.at(v, am, 1.0)
    out["vote_argmax"] = v
    # dem top-3
    v3 = np.zeros(T.shape[0], dtype=np.float32)
    top3 = np.argsort(-T, axis=0)[:3]
    np.add.at(v3, top3.ravel(), 1.0)
    out["vote_top3"] = v3
    # RRF tren cac hang xom: 1/(K + hang cua ung vien theo Tanimoto voi tung hang xom)
    rrf = np.zeros(T.shape[0], dtype=np.float64)
    for j in range(T.shape[1]):
        rrf += 1.0 / (3.0 + _ranks(T[:, j]))
    out["rrf_hang_xom"] = rrf.astype(np.float32)
    # dem gan bang: so hang xom ma ung vien nam trong 0,05 cua dinh
    mx = T.max(axis=0)
    out["near_tie"] = ((T >= (mx[None, :] - 0.05)) & (T > 0)).sum(1).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="seed0")
    ap.add_argument("--n-boot", type=int, default=6000)
    a = ap.parse_args()
    with (ARTIFACTS / f"channel_scores_{a.tag}.pkl").open("rb") as f:
        recs = pickle.load(f)["records"]
    n = len(recs); cls = np.array([r["cls"] for r in recs])
    print(f"{n} phan tu | tag {a.tag}")
    per = {}
    for i, r in enumerate(recs):
        T = _T(r)
        w = np.clip(r["nb_sim"].astype(np.float64), 0, None) if T.shape[1] else np.zeros(0)
        per[i] = aggregations(T, w)
    names = list(per[0])
    res = {}
    for name in names:
        rr = np.zeros(n); cov = np.zeros(n, bool)
        for i, r in enumerate(recs):
            s = per[i][name]; ck = r["cand_keys"]
            order = np.argsort(-s, kind="stable")
            pos = np.flatnonzero(ck[order] == r["true_key"])
            if pos.size:
                cov[i] = True; rk = int(pos[0]) + 1
                rr[i] = 1.0 / rk if rk <= MAX_RANK else 0.0
        res[name] = {"rr": rr, "cls": cls, "covered": cov, "n": n}
    base = res["max_sim3"]
    print(f"\n=== MRR theo ham GOP (so voi 'max_sim3' = cau hinh notebook) ===")
    rows = []
    for name in names:
        st = bootstrap(res[name], n_boot=a.n_boot)
        d = paired(res[name], base, n_boot=a.n_boot)
        rows.append(dict(ham=name, mrr=st["mrr"], c1=st.get("mrr_class1", np.nan),
                         c2=st.get("mrr_class2", np.nan), hieu=d["diff"],
                         lo=d["lo"], hi=d["hi"], p=d["p_a_better"]))
    df = pd.DataFrame(rows).sort_values("mrr", ascending=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    df.to_csv(ARTIFACTS / f"aggregation_{a.tag}.csv", index=False)
    print(f"\n-> {ARTIFACTS}/aggregation_{a.tag}.csv")


if __name__ == "__main__":
    main()
