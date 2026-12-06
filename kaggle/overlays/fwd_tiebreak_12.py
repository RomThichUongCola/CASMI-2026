"""Overlay: phá hòa HẠNG 1 và HẠNG 2 bằng mô hình phổ dự đoán.

Bối cảnh (đo trên holdout, xem nhật ký §53–54):
* Đáp án có trong danh sách ứng viên ~99% số lần; khi hạng 1 sai thì đáp án nằm ở
  hạng 2. ⇒ Lỗi nằm gọn ở phép so sánh hạng 1 với hạng 2.
* `gl_fuse.rerank_multi` của notebook chỉ xáo lại ứng viên TRONG NHÓM CÙNG CÔNG
  THỨC ⇒ mô hình phổ dự đoán không bao giờ được phá hòa giữa hai công thức khác
  nhau — tức không bao giờ chạm đúng lỗi này.
* Mô hình phổ dự đoán tự nó đặt đáp án hạng 1 chỉ 51% (kém hơn ranker 66%), nên nó
  KHÔNG được thay ranker; nó chỉ được phá hòa khi tín hiệu gốc không chắc.

Cơ chế: với mỗi phân tử, xét ứng viên hạng 1 và hạng 2 của danh sách cuối.
  điều kiện 1: z(RRF) hạng1 − z(RRF) hạng2  <  D   (tín hiệu gốc không chắc)
  điều kiện 2: z(GL)  hạng2 − z(GL)  hạng1  >  G   (mô hình phổ dự đoán ủng hộ hạng 2)
Cả hai đúng ⇒ đổi chỗ hai ứng viên. Mọi ứng viên khác giữ nguyên.

Điểm RRF tính đúng như ô trộn: 1/(3+r_prefusion) + ALPHA/(3+r_engine2), gộp theo
`metric identity`, rồi chuẩn hóa z trong phạm vi danh sách của phân tử.

Mọi thứ nó dùng đều có sẵn trong scope của notebook: PREFUSION_LISTS, ENG,
GL_SCORES, metric_identity, metric_fusion, ALPHA, KRR. Thiếu dữ liệu thì giữ nguyên
danh sách cũ — không bao giờ làm hỏng bài.
"""

import json
import math
import os

D = float(globals().get("GRE_D", 2.0))       # ngưỡng "tín hiệu gốc không chắc"
G = float(globals().get("GRE_G", 0.0))       # ngưỡng "GLACIER ủng hộ hạng 2"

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


def _apply_tiebreak():
    if not os.path.exists('submission.csv'):
        print('FWD_TIEBREAK: không có submission.csv — bỏ qua')
        return None
    sub = pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    try:
        gl_all = GL_SCORES if isinstance(GL_SCORES, dict) else {}
    except NameError:
        print('FWD_TIEBREAK: không có GL_SCORES — bỏ qua')
        return None

    rows, audit = [], []
    n_fired = n_top1 = 0
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        toks = [t for t in str(r.smiles).split(';') if t and t != 'CCO']
        if len(toks) < 2:
            rows.append((mid, r.smiles))
            continue
        first = [s for s in PREFUSION_LISTS.get(mid, []) if s and s != 'CCO']
        e2 = (ENG.get(mid) or {}).get('smiles') or []
        sc_by_ident = {}
        if first and e2:
            try:
                res = metric_fusion(first, e2, metric_identity, alpha=ALPHA, offset=KRR)
                for s, sc in zip(res[0], res[1]):
                    ident = metric_identity(s)
                    if ident is not None:
                        sc_by_ident[ident] = max(sc_by_ident.get(ident, -1e18), sc)
            except Exception as e:
                print('FWD_TIEBREAK: metric_fusion lỗi', repr(e))
        if not sc_by_ident:
            rows.append((mid, r.smiles))
            continue

        idents = [metric_identity(t) for t in toks]
        rrf = [sc_by_ident.get(i, 0.0) if i is not None else 0.0 for i in idents]
        g = gl_all.get(mid) or {}
        gv = [_clean(g.get(t)) for t in toks]
        zr, zg = _z(rrf), _z(gv)
        d_rrf = zr[0] - zr[1]
        d_gl = zg[1] - zg[0]

        new = list(toks)
        fired = bool(d_rrf < D and d_gl > G)
        if fired:
            new[0], new[1] = toks[1], toks[0]
            n_fired += 1
            n_top1 += int(new[0] != toks[0])
        rows.append((mid, ';'.join(new)))
        audit.append(dict(molecule_id=mid, fired=fired, d_rrf=float(d_rrf), d_gl=float(d_gl)))

    out = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    assert list(out.molecule_id) == list(sub.molecule_id)
    assert out.molecule_id.is_unique and out.smiles.notna().all()
    assert out.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()
    out.to_csv('submission.csv', index=False)
    report = dict(experiment='forward_tiebreak_rank1_rank2', D=D, G=G,
                  fired_molecules=n_fired, changed_top1=n_top1, n_molecules=len(out))
    print('FWD_TIEBREAK', json.dumps(report))
    with open('fwd_tiebreak_audit.json', 'w') as fh:
        json.dump(dict(report=report, rows=audit), fh, indent=1)
    return report


try:
    FWD_TIEBREAK_REPORT = _apply_tiebreak()
except Exception as _fte:
    print('FWD_TIEBREAK lỗi, giữ nguyên submission.csv:', repr(_fte))
    FWD_TIEBREAK_REPORT = None
