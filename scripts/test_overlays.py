"""Kiểm thử cục bộ overlay phá hòa bằng bộ giả lập tối thiểu.

Chạy overlay như notebook chạy nó (exec trong một scope có sẵn biến), với dữ liệu
giả, để bắt lỗi cú pháp và lỗi "im lặng không làm gì" TRƯỚC khi tốn 3 giờ GPU.

Bài học đã trả giá: bản overlay đầu tiên giải nén `metric_fusion` thành 2 giá trị
trong khi nó trả 3, lỗi bị `try/except` nuốt, và overlay thành vô hiệu mà không
ai biết. Vì vậy test này KHẲNG ĐỊNH overlay có đổi hạng thật, không chỉ "chạy xong".
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent


def metric_identity(s):
    return s


def metric_fusion(first, e2, ident, alpha=0.6, offset=3.0):
    """Bắt chước hợp đồng thật: trả BA giá trị (cands, scores, collapsed)."""
    sc = {s: 1.0 / (offset + i) for i, s in enumerate(first)}
    for j, s in enumerate(e2):
        sc[s] = max(sc.get(s, -9.0), alpha / (offset + j))
    ks = list(sc)
    return ks, [sc[k] for k in ks], {"collapsed": 0}


def run(overlay: Path, extra_scope: dict, canary: bool = True) -> dict:
    """Chạy overlay trong thư mục tạm, trả về báo cáo + submission sau khi chạy."""
    d = Path(tempfile.mkdtemp())
    mids = [f"h{i:03d}" for i in range(8)]
    toks = {m: [f"C{i}A", f"C{i}B", f"C{i}C", f"C{i}D"] for i, m in enumerate(mids)}
    pd.DataFrame({"molecule_id": mids,
                  "smiles": [";".join(toks[m]) for m in mids]}).to_csv(d / "submission.csv", index=False)

    scope = dict(
        PREFUSION_LISTS={m: toks[m] for m in mids},
        ENG={m: {"smiles": toks[m]} for m in mids},
        metric_identity=metric_identity, metric_fusion=metric_fusion,
        ALPHA=0.6, KRR=3.0, GRE_DUMP=True,
        # BASE: (smiles, keys, lib_max, scores, forms) — chỉ để thử nhánh ghi lib_max
        BASE={m: (toks[m], toks[m], 0.42, {}, {}) for m in mids},
    )
    scope.update(extra_scope)
    code = overlay.read_text()
    cwd = Path.cwd()
    import os
    os.chdir(d)
    try:
        exec(compile(code, overlay.name, "exec"), scope)
    finally:
        os.chdir(cwd)
    sub = pd.read_csv(d / "submission.csv", dtype=str, keep_default_na=False)
    rep = None
    for k, v in scope.items():
        if k.endswith("_REPORT") and isinstance(v, dict):
            rep = v
    out = dict(report=rep, smiles=dict(zip(sub.molecule_id, sub.smiles)), dir=str(d))
    if (d / "fwd_scores.json").exists():
        out["dump"] = json.loads((d / "fwd_scores.json").read_text())
    if canary:
        # Hợp đồng: phải đổi được hạng, nếu không thì overlay vô hiệu.
        assert rep is not None, f"{overlay.name}: không có báo cáo — overlay chết âm thầm"
        assert rep.get("fired_molecules", 0) > 0, f"{overlay.name}: không kích hoạt lần nào"
    return out


def main() -> int:
    # Bộ dữ liệu canary: GLACIER ủng hộ hạng 2 MẠNH, tín hiệu gốc yếu -> phải kích hoạt.
    mids = [f"h{i:03d}" for i in range(8)]
    toks = {m: [f"C{i}A", f"C{i}B", f"C{i}C", f"C{i}D"] for i, m in enumerate(mids)}
    gl = {m: {toks[m][0]: 0.1, toks[m][1]: 0.9, toks[m][2]: 0.2, toks[m][3]: 0.2} for m in mids}
    ice = {m: {toks[m][0]: 0.1, toks[m][1]: 0.9, toks[m][2]: 0.2, toks[m][3]: 0.2} for m in mids}

    ok = True
    for name in ["fwd_tiebreak_12.py", "fwd_tiebreak_ice.py"]:
        p = REPO / "kaggle/overlays" / name
        try:
            r = run(p, dict(GL_SCORES=gl, ICE_SCORES=ice))
            rep = r["report"]
            print(f"✓ {name}: {rep}")
            print(f"  hạng 1 sau overlay: {r['smiles'][mids[0]].split(';')[0]} "
                  f"(kỳ vọng C0B)")
            if r["smiles"][mids[0]].split(";")[0] != "C0B":
                print("  ✗ KHÔNG đổi hạng — overlay vô hiệu"); ok = False
            if "dump" in r:
                e = r["dump"][mids[0]]
                print(f"  dump: {sorted(e)}  lib_max={e.get('lib_max')}")
                assert e.get("lib_max") == 0.42, "lib_max không được ghi"
        except AssertionError as ex:
            print(f"✗ {name}: {ex}"); ok = False
        except Exception as ex:
            print(f"✗ {name}: {type(ex).__name__}: {ex}"); ok = False

    # Thiếu ICE_SCORES: overlay ICE phải LÙI VỀ đúng hành vi của bản chỉ-GLACIER.
    try:
        r = run(REPO / "kaggle/overlays/fwd_tiebreak_ice.py", dict(GL_SCORES=gl, ICE_SCORES={}))
        print(f"✓ lùi khi thiếu ICE: {r['report']}")
    except Exception as ex:
        print(f"✗ lùi khi thiếu ICE: {type(ex).__name__}: {ex}"); ok = False

    print("\nKẾT QUẢ:", "ĐẠT" if ok else "HỎNG")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
