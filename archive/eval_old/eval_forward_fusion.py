"""Tron THAT thu hang cua mo hinh pho du doan (GLACIER) voi bai nop — mien phi.

Vi sao script nay quan trong: "huong moi" la dau tu vao mo hinh pho DU DOAN cho Class 2.
Truoc khi tieu 2,8 gio GPU cho mot bien the bat ICEBERG/GLACIER, hay do xem tin hieu do
CO gia tri khong — bang cach tron thu hang da co san trong artifact cua luot chay cu.

`gl_out.json` chua {molecule_id: {smiles: diem}} do GLACIER sinh ra. Tron voi thu hang
cua bai nop bang reciprocal rank fusion dung dang (khong phai oracle lay max hai RR —
cach do chi cho tran tren, khong dat duoc).

Gioi han phai nho: GLACIER chi phu 367/400 phan tu, va day la mo phong TREN giay chu
khong chay lai mo hinh. Nen ket qua la UOC LUONG, dung de quyet dinh co dang dau tu
khong, khong phai so do cuoi cung.
"""
from __future__ import annotations
import json, sys
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize
sys.path.insert(0, "src")
from casmi.validation import paired

RDLogger.DisableLog("rdApp.*")
_te = rdMolStandardize.TautomerEnumerator(); _c: dict = {}


def key(s):
    if not isinstance(s, str) or not s:
        return None
    if s in _c:
        return _c[s] or None
    k = None
    try:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            kk = inchi.MolToInchiKey(_te.Canonicalize(m))
            if kk:
                k = kk[:14]
    except Exception:
        k = None
    _c[s] = k or ""
    return k


def rr_of(ranks):
    return np.array([1.0 / r if (r is not None and r <= 25) else 0.0 for r in ranks])


def main():
    gl = json.load(open("/tmp/kout_aud/gl_work/gl_out.json"))
    truth = pd.read_csv("holdout/truth.csv")
    tkey = {r.molecule_id: key(r.smiles) for r in truth.itertuples()}
    tgrp = {r.molecule_id: r.group for r in truth.itertuples()}
    sub = pd.read_csv("/tmp/kout_ho2/submission.csv", dtype=str,
                      keep_default_na=False).set_index("molecule_id")

    KRR = 3.0
    rows = []
    for mid, d in gl.items():
        want = tkey.get(mid)
        if want is None or mid not in sub.index:
            continue
        gl_list = [s for s, _ in sorted(d.items(), key=lambda kv: -kv[1])]
        fu_list = [s for s in str(sub.loc[mid, "smiles"]).split(";") if s]

        def rank_in(lst):
            out = {}
            for i, s in enumerate(lst, 1):
                k = key(s)
                if k and k not in out:
                    out[k] = i
            return out

        rg, rf = rank_in(gl_list), rank_in(fu_list)
        cands = set(rg) | set(rf)
        res = {}
        # `w` la trong so cua BAI NOP; bai nop mot minh la w -> rat lon.
        for w in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e6):
            sc = {}
            for k in cands:
                sc[k] = w * (1.0 / (KRR + rg[k]) if k in rg else 0.0) \
                    + (1.0 / (KRR + rf[k]) if k in rf else 0.0)
            order = sorted(sc, key=lambda k: -sc[k])
            res[w] = order.index(want) + 1 if want in order[:25] else None
        rows.append(dict(molecule_id=mid, group=tgrp.get(mid),
                         **{f"w{w}": res[w] for w in res}))

    d = pd.DataFrame(rows).set_index("molecule_id")
    print(f"{len(d)} phan tu co ca GLACIER lan bai nop (GLACIER phu {len(gl)}/400)")
    print(f"\n{'W_glacier':>10s} {'MRR':>8s} {'Class 1':>9s} {'Class 2':>9s} "
          f"{'top1':>7s} {'so lan trung':>13s}")
    # MOC SO SANH dung: bai nop MOT MINH (w rat lon)
    # MOC SO SANH dung: w = 0 nghia la trong so GLACIER bang 0 -> BAI NOP MOT MINH
    base = np.array([1.0 / r if (r is not None and r <= 25) else 0.0
                     for r in d["w0.0"]])
    for w in ("0.0", "0.25", "0.5", "1.0", "2.0", "4.0", "1000000.0"):
        rr = rr_of(d[f"w{w}"].tolist())
        c1 = rr[(d.group == "PART").to_numpy()]; c2 = rr[(d.group == "FULL").to_numpy()]
        top1 = np.mean([r == 1 for r in d[f"w{w}"]])
        print(f"{w:>10s} {rr.mean():>8.4f} {c1.mean():>9.4f} {c2.mean():>9.4f} "
              f"{top1:>7.3f} {int((rr > 0).sum()):>13d}")

    print(f"\n=== So bat cap voi BAI NOP MOT MINH (hieu duong = tron TOT HON) ===")
    for w in ("0.0", "0.25", "0.5", "1.0", "2.0", "4.0"):
        a = {"rr": rr_of(d[f"w{w}"].tolist()), "cls": (d.group == "FULL").to_numpy().astype(int) + 1,
             "covered": np.ones(len(d), bool), "n": len(d)}
        b = {"rr": base, "cls": a["cls"], "covered": a["covered"], "n": len(d)}
        p = paired(a, b, n_boot=6000)
        print(f"  W={w:<5s} hieu {p['diff']:+.4f} [{p['lo']:+.4f}; {p['hi']:+.4f}] "
              f"p={p['p_a_better']:.3f}")
    d.to_csv("artifacts/forward_fusion.csv")


if __name__ == "__main__":
    main()
