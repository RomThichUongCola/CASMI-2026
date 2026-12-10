"""Tìm tín hiệu KHÔNG cần GPU để sửa 55 ca "đáp án ở hạng 2 nhưng bị bỏ sót".

Bối cảnh: phá hòa bằng GLACIER sửa 37, phá 4 trên holdout 400 phân tử. 55 ca còn
lại có đáp án ở hạng 2 nhưng không được đổi vì GLACIER không ủng hộ hạng 2
(d_gl trung vị −0,063). Câu hỏi: có tín hiệu NÀO KHÁC, đã có sẵn trong artifact,
tách được đáp án khỏi ứng viên hạng 1 ở nhóm đó không?

Tín hiệu đem thử (đều từ output kernel đã tải, không tốn GPU/lượt nộp):
  * ứng viên đó có nằm trong danh sách engine-2 của ta không, ở hạng mấy;
  * có nằm trong danh sách PubChem của notebook không, ở hạng mấy;
  * các đặc trưng PubChem của nó: fz (điểm phổ), S, top_pop;
  * thứ hạng của nó trong danh sách TRƯỚC trộn (prefusion).

Nguyên tắc chống tự lừa: mỗi tín hiệu phải được đo bằng MRR THẬT trên 400 phân tử
và kèm khoảng tin cậy bootstrap. Chênh < 0,005 coi là nhiễu (xem
casmi-ladder-steps-are-noise).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
RUN = REPO / "artifacts/holdout_runs/apexfull-ds-pub-tb"
RNG = np.random.default_rng(0)


def rank_in(lst, s):
    for i, x in enumerate(lst):
        if x == s:
            return i + 1
    return 0


def mrr(ranks):
    r = np.asarray(ranks, float)
    return float(np.mean(np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)))


def boot_ci(ranks_a, ranks_b, n=4000):
    a, b = np.asarray(ranks_a, float), np.asarray(ranks_b, float)
    idx = RNG.integers(0, len(a), (n, len(a)))
    def sc(x):
        return np.where(x > 0, 1.0 / np.maximum(x, 1), 0.0)
    d = sc(b[idx]).mean(1) - sc(a[idx]).mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def main() -> None:
    table = pd.read_csv(RUN / "tiebreak_table.csv", dtype={"molecule_id": str})
    truth = pd.read_csv(REPO / "holdout/truth.csv", dtype={"molecule_id": str})
    tmap = dict(zip(truth.molecule_id, truth.smiles))
    groups = {str(k): str(v) for k, v in json.load(open(RUN / "holdout_groups.json")).items()}

    sub = pd.read_csv(RUN / "baseline_submission.csv", dtype=str, keep_default_na=False)
    cand = {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    eng = json.load(open(RUN / "eng_lists.json"))
    pc = json.load(open(RUN / "pc_lists.json"))

    rows = []
    for _, r in table.iterrows():
        mid = r.molecule_id
        smi = tmap.get(mid)
        cl = cand.get(mid, [])
        if smi is None or len(cl) < 2:
            continue
        top1, top2 = cl[0], cl[1]
        e = eng.get(mid) or {}
        p = pc.get(mid) or {}
        e_smi = e.get("smiles") or []
        p_smi = p.get("pc") or []
        p_fz = p.get("pc_fz") or []
        try:
            fz_top2 = float(p_fz[p_smi.index(top2)]) if top2 in p_smi else None
            fz_top1 = float(p_fz[p_smi.index(top1)]) if top1 in p_smi else None
        except Exception:
            fz_top1 = fz_top2 = None
        rows.append(dict(
            molecule_id=mid, group=groups.get(mid, "?"),
            rank_base=r.rank_base, rank_post=r.rank_post, outcome=r.outcome,
            d_rrf=r.d_rrf, d_gl=r.d_gl,
            # tín hiệu ứng viên
            truth_is_top1=bool(smi == top1), truth_is_top2=bool(smi == top2),
            truth_in_eng=bool(smi in e_smi),
            eng_rank_truth=(e_smi.index(smi) + 1) if smi in e_smi else 0,
            eng_rank_top1=(e_smi.index(top1) + 1) if top1 in e_smi else 0,
            truth_in_pc=bool(smi in p_smi),
            pc_rank_truth=(p_smi.index(smi) + 1) if smi in p_smi else 0,
            pc_rank_top1=(p_smi.index(top1) + 1) if top1 in p_smi else 0,
            fz_top1=fz_top1, fz_top2=fz_top2,
            fz_gap=(fz_top1 - fz_top2) if (fz_top1 is not None and fz_top2 is not None) else None,
            S=p.get("S"), top_pop=p.get("top_pop"), fz_all=p.get("fz_top"),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(RUN / "signal_table.csv", index=False)
    print(f"bảng tín hiệu: {df.shape} -> {(RUN/'signal_table.csv').relative_to(REPO)}")

    # Nhóm quan tâm: đáp án ở hạng 2, KHÔNG được sửa
    pool = df[(df.rank_base == 2) & (df.outcome == "bo_sot")].copy()
    print(f"\nnhóm bỏ sót (đáp án hạng 2, không sửa): {len(pool)}")
    print("  đáp án CÓ trong danh sách engine-2 :", int(pool.truth_in_eng.sum()))
    print("  đáp án CÓ trong danh sách PubChem  :", int(pool.truth_in_pc.sum()))
    print("  có fz cho cả hạng1 và hạng2        :", int(pool.fz_gap.notna().sum()))
    if pool.truth_in_eng.any():
        print("  hạng trong engine-2 của đáp án: "
              f"median={pool.loc[pool.truth_in_eng,'eng_rank_truth'].median()}")
    if pool.truth_in_pc.any():
        print("  hạng trong PubChem của đáp án : "
              f"median={pool.loc[pool.truth_in_pc,'pc_rank_truth'].median()}")

    # Thử vài luật đơn giản: chỉ đổi hạng 1<->2 khi luật đúng
    base_ranks = df.rank_base.tolist()
    base_mrr = mrr(base_ranks)
    print(f"\nMRR gốc (baseline_submission): {base_mrr:.4f}")

    def evaluate(name, fire_mask):
        new = df.rank_base.copy()
        fired = fire_mask.fillna(False) & (df.rank_base == 2)
        # nếu bắn và đáp án là hạng 2 -> lên 1; nếu bắn và đáp án là hạng 1 -> tụt 2
        new = np.where(fire_mask.fillna(False).values & (df.rank_base == 2).values, 1, new)
        new = np.where(fire_mask.fillna(False).values & (df.rank_base == 1).values, 2, new)
        m = mrr(new)
        lo, hi, p = boot_ci(df.rank_base.values, new)
        nfix = int((fire_mask.fillna(False) & (df.rank_base == 2)).sum())
        nbrk = int((fire_mask.fillna(False) & (df.rank_base == 1)).sum())
        print(f"  {name:46s} MRR {m:.4f} ({m-base_mrr:+.4f}) "
              f"CI[{lo:+.4f},{hi:+.4f}] P(>0)={p:.3f} sửa={nfix} phá={nbrk}")

    print("\n--- luật ứng viên (bắn khi tín hiệu ủng hộ hạng 2) ---")
    evaluate("engine-2: đáp án có, hạng1 KHÔNG có", (df.truth_in_eng & (df.eng_rank_top1 == 0)))
    evaluate("engine-2: hạng đáp án < hạng hạng1", (
        df.truth_in_eng & (df.eng_rank_top1 > 0) & (df.eng_rank_truth < df.eng_rank_top1)))
    evaluate("PubChem: đáp án có, hạng1 KHÔNG có", (df.truth_in_pc & (df.pc_rank_top1 == 0)))
    evaluate("PubChem: hạng đáp án < hạng hạng1", (
        df.truth_in_pc & (df.pc_rank_top1 > 0) & (df.pc_rank_truth < df.pc_rank_top1)))
    evaluate("PubChem: hạng đáp án = 1", (df.pc_rank_truth == 1))
    evaluate("fz(hạng2) > fz(hạng1)", (df.fz_gap.fillna(0) < 0))
    evaluate("GLACIER: d_gl > 0", (df.d_gl.fillna(0) > 0))
    evaluate("GLACIER: d_gl > 0 và d_rrf < 2", (df.d_gl.fillna(0) > 0) & (df.d_rrf.fillna(9) < 2))

    print("\n--- đối chiếu: cơ chế đang chờ nộp (D=2.0, G=0.25) ---")
    evaluate("d_rrf < 2 và d_gl > 0.25", (df.d_rrf.fillna(9) < 2) & (df.d_gl.fillna(-9) > 0.25))


if __name__ == "__main__":
    main()
