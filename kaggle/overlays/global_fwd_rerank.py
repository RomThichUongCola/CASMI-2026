"""Overlay: xếp lại hạng-1 bằng mô hình phổ dự đoán, TOÀN CỤC (không giới hạn
trong nhóm ứng viên cùng công thức).

Bối cảnh: `gl_fuse.rerank_multi` — hàm dùng trong notebook — chỉ xáo lại ứng viên
TRONG NHÓM CÙNG CÔNG THỨC, đặt lại đúng vào các vị trí cũ. Nhưng lỗi hạng 1 của
pipeline là một cấu trúc KHÁC (Tanimoto trung vị 0,44–0,49 với đáp án) — gần như
chắc chắn khác công thức — nên mô hình phổ dự đoán về nguyên tắc không thể sửa
loại lỗi đó.

Overlay này tính lại điểm RRF đúng bằng công thức của ô trộn
(1/(3+r_prefusion) + ALPHA/(3+r_engine2), gộp theo metric identity), rồi xếp lại
TOÀN BỘ danh sách cuối theo z(RRF) + LAM·z(GLACIER).

Mọi thứ nó dùng đều đã có trong scope của notebook: PREFUSION_LISTS, ENG,
GL_SCORES, ICE_SCORES, metric_identity, metric_fusion, ALPHA, KRR, gl_fuse.
Nếu bất kỳ thứ gì thiếu thì giữ nguyên danh sách cũ (không làm hỏng bài).
"""

import json
import os
import math

# Tham số có thể ghi đè từ ô trước (GRE_LAM / GRE_USE_ICE) để dựng nhiều biến thể
# mà không phải sao chép tệp. Quét trên rig cho thấy đường cong đỉnh ở λ ≈ 2.
LAM = float(globals().get("GRE_LAM", 2.0))
USE_ICE = bool(globals().get("GRE_USE_ICE", False))
LAM_ICE = 1.0

import numpy as np
import pandas as pd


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
    return [(float(v) - mu) / sd if o else 0.0 for v, o in zip(vals, ok)]


def _clean(v):
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def _apply_global_rerank():
    ref_path = 'submission.csv'
    if not os.path.exists(ref_path):
        print('GLOBAL_RERANK: không có submission.csv — bỏ qua')
        return None
    sub = pd.read_csv(ref_path, dtype=str, keep_default_na=False)
    try:
        gl_all = GL_SCORES if isinstance(GL_SCORES, dict) else {}
        ice_all = ICE_SCORES if isinstance(ICE_SCORES, dict) else {}
    except NameError:
        print('GLOBAL_RERANK: không có GL_SCORES/ICE_SCORES — bỏ qua')
        return None

    rows, audit = [], []
    n_changed = n_top1 = 0
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        toks = [t for t in str(r.smiles).split(';') if t and t != 'CCO']
        if not toks:
            rows.append((mid, r.smiles))
            continue
        # điểm RRF chính xác: dựng lại từ prefusion + engine-2, gộp theo metric identity
        first = [s for s in PREFUSION_LISTS.get(mid, []) if s and s != 'CCO']
        e2 = (ENG.get(mid) or {}).get('smiles') or []
        sc_by_ident = {}
        if first and e2:
            try:
                # metric_fusion của notebook trả 3 giá trị (candidates, scores, collapsed)
                _res = metric_fusion(first, e2, metric_identity, alpha=ALPHA, offset=KRR)
                cands, scores = _res[0], _res[1]
                for s, sc in zip(cands, scores):
                    ident = metric_identity(s)
                    if ident is not None:
                        sc_by_ident[ident] = max(sc_by_ident.get(ident, -1e18), sc)
            except Exception as e:
                print('GLOBAL_RERANK: metric_fusion lỗi', repr(e))
        if not sc_by_ident:
            rows.append((mid, r.smiles))
            continue

        idents = [metric_identity(t) for t in toks]
        rrf = [sc_by_ident.get(i, 0.0) if i is not None else 0.0 for i in idents]
        g = gl_all.get(mid) or {}
        i_sc = ice_all.get(mid) or {}
        gv = [_clean(g.get(t)) for t in toks]
        iv = [_clean(i_sc.get(t)) for t in toks]

        zr = _z(rrf)
        zg = _z(gv)
        fused = [a + LAM * b for a, b in zip(zr, zg)]
        if USE_ICE:
            zi = _z(iv)
            fused = [a + LAM_ICE * b for a, b in zip(fused, zi)]

        order = sorted(range(len(toks)), key=lambda i: (-fused[i], i))
        new = [toks[i] for i in order]
        # an toàn: không mất ứng viên nào, không đổi định danh
        if len(new) != len(toks) or sorted(map(str, new)) != sorted(map(str, toks)):
            rows.append((mid, r.smiles))
            continue
        changed = new != toks
        if changed:
            n_changed += 1
            n_top1 += int(new[0] != toks[0])
        rows.append((mid, ';'.join(new)))
        audit.append(dict(molecule_id=mid, changed=changed,
                          changed_top1=new[0] != toks[0]))

    out = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    assert list(out.molecule_id) == list(sub.molecule_id)
    assert out.molecule_id.is_unique and out.smiles.notna().all()
    assert out.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()
    out.to_csv(ref_path, index=False)
    report = dict(experiment='global_forward_rerank', lam=LAM, use_ice=USE_ICE,
                  changed_molecules=n_changed, changed_top1=n_top1,
                  n_molecules=len(out))
    print('GLOBAL_RERANK', json.dumps(report))
    with open('global_rerank_audit.json', 'w') as fh:
        json.dump(dict(report=report, rows=audit), fh, indent=1)
    return report


try:
    GLOBAL_RERANK_REPORT = _apply_global_rerank()
except Exception as _gre:
    print('GLOBAL_RERANK lỗi, giữ nguyên submission.csv:', repr(_gre))
    GLOBAL_RERANK_REPORT = None
