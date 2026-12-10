"""Tự kiểm thước đo: rò rỉ, đối chứng hoán vị nhãn, và tính nhất quán của lớp.

Mọi con số của đêm nay đứng trên giả định rằng harness không để lộ đáp án. Giả
định đó phải được KIỂM, không phải được tin. Ba phép kiểm:

  K1. **Rò rỉ trực tiếp.** Không dòng truy vấn nào được nằm trong tập tham chiếu.
      Với Class 2 và Class 3, không dòng nào CỦA PHÂN TỬ ĐÓ được nằm trong tham
      chiếu (định nghĩa: phân tử không có phổ tham chiếu).
  K2. **Đối chứng hoán vị nhãn.** Hoán vị ngẫu nhiên đáp án giữa các phân tử rồi
      chấm lại. Nếu harness rò rỉ, MRR sẽ vẫn cao; nếu sạch, MRR phải sụp về mức
      ngẫu nhiên. Đây là phép kiểm mạnh nhất và rẻ nhất.
  K3. **Nhất quán của lớp.** Class 3 phải vắng khỏi CSDL ứng viên; Class 2 phải
      có cấu trúc trong CSDL nhưng không có phổ tham chiếu.

Chạy: uv run python scripts/validate_harness.py
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from casmi.harness import CLASS1, CLASS2, CLASS3
from casmi.index import ReferenceIndex, SpectrumStore, StructureIndex
from casmi.validation import build_test_shaped

N_MOL = 200
SEED = 0
FAIL = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"  [{'ĐẠT ' if ok else 'HỎNG'}] {name}: {detail}")
    if not ok:
        FAIL.append(name)


def main() -> None:
    store = SpectrumStore.load()
    meta = store.meta
    d = build_test_shaped(meta, n_molecules=N_MOL, mix=(0.34, 0.33, 0.33), seed=SEED)
    h = d.harness
    keys = meta["inchikey14"].to_numpy()
    print(d.describe())

    # ---- K1: rò rỉ ----
    ref_set = set(h.ref_rows.tolist())
    q_in_ref = sum(1 for r in h.query_rows.tolist() if r in ref_set)
    check("K1a dòng truy vấn nằm trong tham chiếu", q_in_ref == 0, f"{q_in_ref} dòng")

    for c, name in ((CLASS2, "Class 2"), (CLASS3, "Class 3")):
        bad = 0
        for m in np.flatnonzero(h.query_class == c):
            k = h.answer_key[m]
            rows_of_mol = np.flatnonzero(keys == k)
            bad += sum(1 for r in rows_of_mol.tolist() if r in ref_set)
        check(f"K1b {name} có phổ trong tham chiếu", bad == 0, f"{bad} dòng")

    # Class 1 phải CÓ phổ tham chiếu, nếu không thì nhãn lớp vô nghĩa.
    no_ref = 0
    for m in np.flatnonzero(h.query_class == CLASS1):
        k = h.answer_key[m]
        if not any(r in ref_set for r in np.flatnonzero(keys == k).tolist()):
            no_ref += 1
    check("K1c Class 1 thiếu phổ tham chiếu", no_ref == 0,
          f"{no_ref}/{int((h.query_class == CLASS1).sum())} phân tử")

    # ---- K3: nhất quán của lớp ----
    db = StructureIndex.from_meta(meta)
    db_keys = set(db.keys.tolist())
    c3 = [h.answer_key[m] for m in np.flatnonzero(h.query_class == CLASS3)]
    # CSDL thô CÓ chứa cấu trúc Class 3 — đó là chủ ý. Hợp đồng là bên chấm điểm
    # phải trừ `hidden_keys`; kiểm đúng hợp đồng đó, không kiểm CSDL thô.
    leaked = sum(1 for k in c3 if k in (db_keys - h.hidden_keys))
    check("K3a Class 3 lọt qua sau khi trừ hidden_keys", leaked == 0, f"{leaked}/{len(c3)}")
    check("K3a' hidden_keys đúng bằng tập Class 3",
          set(c3) == set(h.hidden_keys), f"{len(h.hidden_keys)} khóa")
    c2 = [h.answer_key[m] for m in np.flatnonzero(h.query_class == CLASS2)]
    miss = sum(1 for k in c2 if k not in db_keys)
    check("K3b Class 2 thiếu cấu trúc trong CSDL", miss == 0, f"{miss}/{len(c2)}")

    # ---- K2: đối chứng hoán vị nhãn ----
    # Chấm bằng một kênh đơn giản: cosine tốt nhất theo khối lượng trong cửa sổ.
    # Nếu harness sạch thì hoán vị nhãn phải kéo MRR về gần 0.
    from casmi.retrieval import cosine, prep_spectrum
    ref_index = ReferenceIndex(meta.iloc[h.ref_rows], row_ids=h.ref_rows)
    q_mass = meta["neutral_mass"].to_numpy()[h.query_rows]
    q_peaks = [prep_spectrum(*store.peaks(int(r))) for r in h.query_rows]
    cache: dict[int, tuple] = {}

    def rank_of(rows, true_key):
        cand: set[str] = set()
        for i in rows:
            if np.isfinite(q_mass[i]):
                cand.update(db.keys[db.window(float(q_mass[i]), 5.0)].tolist())
        cand -= h.hidden_keys
        if not cand or true_key not in cand:
            return None
        ck = np.array(sorted(cand))
        sc = np.full(len(ck), -np.inf)
        for ci in np.flatnonzero(ref_index.has(ck)):
            best = 0.0
            for r in ref_index.rows(ck[ci])[:25]:
                if r not in cache:
                    cache[int(r)] = prep_spectrum(*store.peaks(int(r)))
                bm, bi = cache[int(r)]
                for i in rows:
                    am, ai = q_peaks[i]
                    c = cosine(am, ai, bm, bi, tol_da=0.01)
                    if c > best:
                        best = c
            sc[ci] = best
        order = np.argsort(-sc, kind="stable")
        pos = np.flatnonzero(ck[order] == true_key)
        if pos.size == 0 or not np.isfinite(sc[ck == true_key][0]):
            return None
        return int(pos[0]) + 1

    n_mol = len(d.mol_keys)
    real_keys = [h.answer_key[np.flatnonzero(d.mol_index == m)[0]] for m in range(n_mol)]
    ranks = np.full(n_mol, np.nan)
    for m in range(n_mol):
        rows = np.flatnonzero(d.mol_index == m)
        r = rank_of(rows, real_keys[m])
        ranks[m] = np.nan if r is None else r
    rr_real = np.where(np.isnan(ranks) | (ranks > 25), 0.0, 1.0 / np.clip(ranks, 1, 25))
    print(f"\n  MRR thật (kênh cosine)      : {rr_real.mean():.4f}")

    rng = np.random.default_rng(1)
    shuf = []
    for _ in range(3):
        perm = rng.permutation(n_mol)
        rr = np.zeros(n_mol)
        for m in range(n_mol):
            rows = np.flatnonzero(d.mol_index == m)
            r = rank_of(rows, real_keys[perm[m]])
            rr[m] = 0.0 if r is None or r > 25 else 1.0 / r
        shuf.append(rr.mean())
    sh = float(np.mean(shuf))
    print(f"  MRR sau khi hoán vị nhãn (3 lần): {sh:.4f}")
    check("K2 hoán vị nhãn kéo MRR về ngẫu nhiên", sh < 0.15 * max(rr_real.mean(), 1e-9) + 0.02,
          f"{sh:.4f} so với {rr_real.mean():.4f}")

    print()
    if FAIL:
        print(f"KẾT LUẬN: {len(FAIL)} phép kiểm HỎNG -> {FAIL}. "
              f"Mọi con số từ harness này không dùng được cho tới khi sửa.")
        sys.exit(1)
    print("KẾT LUẬN: mọi phép kiểm đều đạt. Harness không rò rỉ đáp án.")


if __name__ == "__main__":
    main()
