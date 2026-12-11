"""Bộ mô phỏng xếp hạng OFFLINE — dựng lại đúng tầng trộn cuối của notebook.

Mục tiêu: thử mọi cơ chế ĐỔI HẠNG 1 mà không tốn GPU và không tốn lượt nộp.

Vì sao làm được: tầng trộn cuối (ô 30) là hàm thuần của bốn đầu vào, tất cả đều có
trong output thật của một lượt chạy holdout:
  * `prefusion`  — danh sách ứng viên do tầng E006 tạo (ô 26)
  * `engine2`    — danh sách ứng viên của engine-2 (eng_lists.json)
  * `ice`/`gl`   — điểm mô hình phổ dự đoán (ice_work/ice_out.json, gl_work/gl_out.json)
  * `metric_identity` — (InChIKey14 sau chuẩn hóa tautomer, thành phần nguyên tử nặng)

Công thức (ô 30 + gl_fuse.rerank_multi):
    1. RRF:  score(key) = 1/(3+r_prefusion) + ALPHA/(3+r_engine2)      (ALPHA=0.6, offset=3)
    2. rerank_multi: TRONG NHÓM CÙNG CÔNG THỨC, sắp lại theo
                      z(rrf) + ICE_LAM·z(ice) + GL_LAM·z(gl)
    3. safe_extend(candidates[:25], candidates[25:] + original)

Cơ chế MỚI cần thử (variant "global"): thay bước 2 bằng xếp lại TOÀN BỘ ứng viên
theo z(rrf) + ICE_LAM·z(ice) + GL_LAM·z(gl) — tức để mô hình phổ dự đoán có quyền
đổi hạng giữa hai công thức khác nhau, thay vì chỉ phá hòa trong cùng công thức.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/tmp/fusemod")
import gl_fuse  # noqa: E402  (chép từ dataset casmi26-glacier, Apache-2.0)

RUN = Path("/tmp/hop3")
ALPHA, KRR = 0.6, 3.0
ICE_LAM, GL_LAM = 1.0, 1.0

_te = rdMolStandardize.TautomerEnumerator()
_cache: dict[str, tuple | None] = {}
# Đệm đĩa: chuẩn hóa tautomer tốn ~50 ms/cấu trúc, và mỗi lượt quét lại gọi lại
# hàng chục nghìn cấu trúc ⇒ không có đệm thì mỗi lượt mất 20–40 phút.
_CACHE_FILE = Path("/tmp/ident_cache.json")
if _CACHE_FILE.exists():
    try:
        _cache = {k: (tuple(tuple(x) for x in v[1]) if v else None)
                  for k, v in json.loads(_CACHE_FILE.read_text()).items()}
    except Exception:
        _cache = {}


def save_cache() -> None:
    try:
        _CACHE_FILE.write_text(json.dumps(
            {k: (v[0], [list(x) for x in v[1]]) if v else None for k, v in _cache.items()}))
    except Exception:
        pass


def canonicalize_smiles_to_ik14(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToInchiKey(_te.Canonicalize(mol))
        return key[:14] if key else None
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_atom_composition(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


def metric_identity(smiles):
    if smiles in _cache:
        return _cache[smiles]
    key = canonicalize_smiles_to_ik14(smiles)
    out = (key, heavy_atom_composition(smiles)) if key else None
    _cache[smiles] = out
    return out


def _form(s):
    try:
        return CalcMolFormula(Chem.MolFromSmiles(s))
    except Exception:
        return s


def metric_fusion(first, second, identity, alpha=ALPHA, offset=KRR, limit=40):
    """Sao nguyên văn ô 30."""
    scores, representatives = {}, {}
    for candidates, weight in ((first, 1.0), (second, alpha)):
        seen = set()
        for candidate in candidates:
            key = identity(candidate)
            if key is None:
                continue
            if key in seen:
                continue
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + weight / (offset + len(seen))
            representatives.setdefault(key, candidate)
    ordered = sorted(scores, key=lambda k: -scores[k])[:limit]
    return [representatives[k] for k in ordered], [scores[k] for k in ordered]


def safe_extend(original, extra, limit=25):
    out, seen = [], set()
    for smi in list(original) + list(extra):
        smi = str(smi).strip()
        ident = metric_identity(smi)
        if ident is not None and ident not in seen:
            seen.add(ident)
            out.append(smi)
            if len(out) == limit:
                break
    return out


def _z(vals):
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if sd <= 0:
        return [0.0] * len(vals)
    out = []
    for v, o in zip(vals, ok):
        out.append((float(v) - mu) / sd if o else 0.0)
    return out


def rerank_global(smis, scores, forms, score_dicts, lams, top_n=40):
    """Xếp lại TOÀN BỘ ứng viên (không giới hạn trong nhóm cùng công thức).

    z(rrf) + Σ lam_k·z(score_k), với ứng viên không có điểm thì z = 0.
    Đây là biến thể MỚI so với rerank_multi (vốn chỉ xáo trong nhóm cùng công thức).
    """
    n = len(smis)
    m = min(int(top_n), n)
    fused = _z(scores)
    for sc, lam in zip(score_dicts, lams):
        if not sc:
            continue
        vals = [gl_fuse._clean(sc.get(s)) for s in smis[:m]]
        fused = [a + lam * b for a, b in zip(fused[:m], _z(vals))] + fused[m:]
    order = sorted(range(m), key=lambda i: (-fused[i], i)) + list(range(m, n))
    return order


def load():
    pref = json.load(open(RUN / "e004_candidate_inputs.json"))["prefusion"]
    eng = json.load(open(RUN / "eng_lists.json"))
    ice = json.load(open(RUN / "ice_work/ice_out.json"))
    gl = json.load(open(RUN / "gl_work/gl_out.json"))
    ref = pd.read_csv(RUN / "submission_reference.csv", dtype=str, keep_default_na=False)
    final = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    truth = pd.read_csv("data/holdout/truth.csv")
    want = dict(zip(truth.molecule_id, truth.inchikey14))
    grp = dict(zip(truth.molecule_id, truth.group))
    return pref, eng, ice, gl, ref, final, want, grp


def rr_of(toks, w):
    for i, s in enumerate(toks, 1):
        if metric_identity(s)[0] == w if metric_identity(s) else False:
            return 1.0 / i
    return 0.0


def main() -> None:
    pref, eng, ice, gl, ref, final, want, grp = load()
    final_map = dict(zip(final.molecule_id, final.smiles))
    ref_map = dict(zip(ref.molecule_id, ref.smiles))

    variants = {"A_hien_tai": [], "B_global": [], "C_global_noice": [], "D_hien_tai_full": []}
    top1_agree = {"A_hien_tai": 0, "B_global": 0}
    n = 0
    for mid in sorted(want):
        w = want[mid]
        first = [s for s in pref.get(mid, []) if s and s != "CCO"]
        e2 = (eng.get(mid) or {}).get("smiles") or []
        if not first or not e2:
            continue
        cands, scores = metric_fusion(first, e2, metric_identity)
        forms = [_form(s) for s in cands]
        i_s = ice.get(mid) or {}
        g_s = gl.get(mid) or {}

        # A: đúng như ô 30 (chỉ khi có cả ICE lẫn GL)
        oA = list(range(len(cands)))
        if i_s and g_s:
            oA = gl_fuse.rerank_multi(cands, None, scores, forms, [i_s, g_s],
                                       [ICE_LAM, GL_LAM], top_n=len(cands))
        # D: rerank_multi với GLACIER một mình (bỏ ICE)
        oD = gl_fuse.rerank_multi(cands, None, scores, forms, [g_s], [GL_LAM], top_n=len(cands)) if g_s else oA
        # B: xếp lại toàn cục, có ICE
        oB = rerank_global(cands, scores, forms, [i_s, g_s], [ICE_LAM, GL_LAM])
        # C: xếp lại toàn cục, GLACIER một mình
        oC = rerank_global(cands, scores, forms, [g_s], [GL_LAM])

        base = [cands[i] for i in oA][:25]
        base = safe_extend(base, [cands[i] for i in oA][25:] + ref_map.get(mid, "").split(";"))
        variants["A_hien_tai"].append(rr_of(base, w))
        variants["D_hien_tai_full"].append(rr_of([cands[i] for i in oD][:25], w))
        variants["B_global"].append(rr_of([cands[i] for i in oB][:25], w))
        variants["C_global_noice"].append(rr_of([cands[i] for i in oC][:25], w))
        # đối chiếu hạng 1 với bài thật
        act = (final_map.get(mid) or "").split(";")
        act1 = metric_identity(act[0])[0] if act and act[0] else None
        if act1 == w:
            top1_agree["A_hien_tai"] += 0
        n += 1

    print(f"phân tử mô phỏng được: {n}")
    for k, v in variants.items():
        v = np.array(v)
        print(f"  {k:18s} MRR = {v.mean():.4f}")

    # kiểm chứng: A có khớp bài thật không?
    same = 0
    tot = 0
    for mid in sorted(want):
        first = [s for s in pref.get(mid, []) if s and s != "CCO"]
        e2 = (eng.get(mid) or {}).get("smiles") or []
        if not first or not e2:
            continue
        cands, scores = metric_fusion(first, e2, metric_identity)
        forms = [_form(s) for s in cands]
        i_s, g_s = ice.get(mid) or {}, gl.get(mid) or {}
        oA = list(range(len(cands)))
        if i_s and g_s:
            oA = gl_fuse.rerank_multi(cands, None, scores, forms, [i_s, g_s],
                                       [ICE_LAM, GL_LAM], top_n=len(cands))
        act = (final_map.get(mid) or "").split(";")
        a1 = metric_identity(cands[oA[0]])[0] if cands else None
        t1 = metric_identity(act[0])[0] if act and act[0] else None
        tot += 1
        same += int(a1 == t1)
    print(f"\nKIỂM CHỨNG: hạng 1 của mô phỏng khớp bài thật ở {same}/{tot} phân tử "
          f"({same/max(tot,1):.1%})")


if __name__ == "__main__":
    main()
