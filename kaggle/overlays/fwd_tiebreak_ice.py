"""Overlay: phá hòa HẠNG 1 và HẠNG 2 bằng HAI mô hình phổ dự đoán (GLACIER + ICEBERG).

Vì sao thêm ICEBERG:
  * Đo trên holdout (400 phân tử): trong 92 phân tử mà đáp án nằm ở hạng 2, cơ chế
    phá hòa bằng GLACIER sửa được 37, phá 4. Trong 55 phân tử còn lại, **56/57 bị
    chặn vì GLACIER không ủng hộ hạng 2** (d_gl trung vị −0,06), tức nút thắt là
    CHẤT LƯỢNG PHÂN BIỆT của mô hình phổ dự đoán, không phải phủ hay đường ống.
  * ICEBERG đã được chấm sẵn trong notebook (ice=371/400 phân tử) nhưng ô trộn
    truyền `[{}, _gl]` — tức **bỏ phí hoàn toàn**. Ghép z(GL) + w·z(ICE) là MIỄN PHÍ
    về GPU: không tốn thêm một giây tính toán nào trên Kaggle.
  * Hai mô hình độc lập ⇒ hiệu ứng ensemble, không chỉ lặp lại tín hiệu của GL.

Cơ chế (giống fwd_tiebreak_12.py, thêm nhánh ICE):
  điều kiện 1: z(RRF) hạng1 − z(RRF) hạng2  <  D     (tín hiệu gốc không chắc)
  điều kiện 2: [z(GL)+w·z(ICE)] hạng2 − [z(GL)+w·z(ICE)] hạng1  >  G
Cả hai đúng ⇒ đổi chỗ hai ứng viên. Mọi ứng viên khác giữ nguyên.

Tham số (đặt trước overlay bằng prelude trong notebook):
  GRE_D  = 2.0   ngưỡng "tín hiệu gốc không chắc"
  GRE_G  = 0.25  ngưỡng "mô hình phổ dự đoán ủng hộ hạng 2"
  GRE_IW = 1.0   trọng số ICEBERG trong tổng z
  GRE_DUMP = 1   ghi điểm GL/ICE ra file để mô phỏng offline sau này

Mọi thứ nó dùng đều có sẵn trong scope của notebook: PREFUSION_LISTS, ENG,
GL_SCORES, ICE_SCORES, metric_identity, metric_fusion, ALPHA, KRR. Thiếu dữ liệu
thì giữ nguyên danh sách cũ — không bao giờ làm hỏng bài.
"""

import json
import math
import os

D = float(globals().get("GRE_D", 2.0))
G = float(globals().get("GRE_G", 0.25))
IW = float(globals().get("GRE_IW", 1.0))
DUMP = bool(globals().get("GRE_DUMP", True))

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


def _apply_tiebreak_ice():
    if not os.path.exists('submission.csv'):
        print('FWD_TB_ICE: không có submission.csv — bỏ qua')
        return None
    sub = pd.read_csv('submission.csv', dtype=str, keep_default_na=False)
    try:
        gl_all = GL_SCORES if isinstance(GL_SCORES, dict) else {}
    except NameError:
        print('FWD_TB_ICE: không có GL_SCORES — bỏ qua')
        return None
    try:
        ice_all = ICE_SCORES if isinstance(ICE_SCORES, dict) else {}
    except NameError:
        ice_all = {}

    rows, audit, dump = [], [], {}
    n_fired = n_top1 = n_ice_mols = 0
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
                print('FWD_TB_ICE: metric_fusion lỗi', repr(e))
        if not sc_by_ident:
            rows.append((mid, r.smiles))
            continue

        idents = [metric_identity(t) for t in toks]
        rrf = [sc_by_ident.get(i, 0.0) if i is not None else 0.0 for i in idents]
        g = gl_all.get(mid) or {}
        ic = ice_all.get(mid) or {}
        gv = [_clean(g.get(t)) for t in toks]
        iv = [_clean(ic.get(t)) for t in toks]
        zr, zg, zi = _z(rrf), _z(gv), _z(iv)
        d_rrf = zr[0] - zr[1]
        d_gl = zg[1] - zg[0]
        d_ice = zi[1] - zi[0]
        comb = [zg[i] + IW * zi[i] for i in range(len(toks))]
        d_comb = comb[1] - comb[0]
        has_ice = any(v is not None for v in iv)
        n_ice_mols += int(has_ice)

        new = list(toks)
        fired = bool(d_rrf < D and d_comb > G)
        if fired:
            new[0], new[1] = toks[1], toks[0]
            n_fired += 1
            n_top1 += int(new[0] != toks[0])
        rows.append((mid, ';'.join(new)))
        audit.append(dict(molecule_id=mid, fired=fired, d_rrf=float(d_rrf),
                          d_gl=float(d_gl), d_ice=float(d_ice), d_comb=float(d_comb),
                          has_ice=bool(has_ice)))
        if DUMP:
            # Ghi TOÀN BỘ 25 ứng viên + lib_max + nhóm. Một lượt GPU phải trả lời
            # được nhiều câu hỏi, vì mỗi lượt là 3 giờ và hạn mức tuần chỉ có 30 giờ:
            #   1. ICEBERG có thêm sức phân biệt ngoài GLACIER không?
            #   2. Cổng theo lib_max có tách được ca "sửa" khỏi ca "phá" không?
            #      (trên holdout: FULL sửa 23 phá 0, PART sửa 14 phá 4 — nếu lib_max
            #       tách được hai nhóm này thì cổng đó dùng được lúc test.)
            #   3. Đáp án ở hạng 3+ có kéo lên được bằng chính tín hiệu này không?
            try:
                _base = BASE.get(mid) if isinstance(BASE, dict) else None
                _libmax = float(_base[2]) if _base and len(_base) > 2 else None
            except Exception:
                _libmax = None
            dump[mid] = dict(cands=toks, gl=gv, ice=iv,
                             rrf=[float(x) for x in rrf], lib_max=_libmax)

    out = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    assert list(out.molecule_id) == list(sub.molecule_id)
    assert out.molecule_id.is_unique and out.smiles.notna().all()
    assert out.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()
    out.to_csv('submission.csv', index=False)
    report = dict(experiment='forward_tiebreak_rank1_rank2_ice', D=D, G=G, IW=IW,
                  fired_molecules=n_fired, changed_top1=n_top1, n_molecules=len(out),
                  mols_with_ice=n_ice_mols)
    print('FWD_TB_ICE', json.dumps(report))
    with open('fwd_tiebreak_audit.json', 'w') as fh:
        json.dump(dict(report=report, rows=audit), fh, indent=1)
    if DUMP:
        try:
            with open('fwd_scores.json', 'w') as fh:
                json.dump(dump, fh)
            print('FWD_TB_ICE: đã ghi fwd_scores.json', len(dump), 'phân tử')
        except Exception as e:
            print('FWD_TB_ICE: không ghi được fwd_scores.json', repr(e))
    return report


try:
    FWD_TIEBREAK_ICE_REPORT = _apply_tiebreak_ice()
except Exception as _fte:
    print('FWD_TB_ICE lỗi, giữ nguyên submission.csv:', repr(_fte))
    FWD_TIEBREAK_ICE_REPORT = None
