# ---- Formula diversification on ranks 8-25 (overlay sau E006/E2R2) ----
# Ý tưởng: `lavinwins/enveda-casmi-gold-medal` ("_diversify"). Ở hạng 8-25, hạm tối đa CAP
# cấu trúc có CÙNG công thức phân tử khi GLACIER không phân biệt được chúng (z-gap < ZGAP).
# Lý do: nếu 8 slot đầu của phần đuôi bị chiếm bởi 5+ đồng phân cùng công thức, câu trả lời
# thật có thể bị chôn sau đó và chỉ còn đóng góp 1/rank nhỏ. Hạng 1-7 và công thức mà
# GLACIER chắc không bao giờ bị đụng.
#
# Ghi công: ý tưởng từ `lavinwins/enveda-casmi-gold-medal` (Apache-2.0). Phần code dưới đây
# viết lại theo bối cảnh notebook của ta (engine của ta dùng metric_identity, không dùng
# chem.score_key), không chép nguyên văn.
DIV_START, DIV_CAP, DIV_ZGAP = 7, 5, 0.5


def _div_forms(smis):
    from rdkit import Chem as _ChD
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMFD
    out = []
    for s in smis:
        f = ''
        try:
            m = _ChD.MolFromSmiles(s)
            if m is not None:
                f = _CMFD(m)
        except Exception:
            f = ''
        out.append(f)
    return out


def _div_row(toks, gl, key, start=DIV_START, cap=DIV_CAP, zgap=DIV_ZGAP):
    """Trả về (danh sách mới, nhãn). Hàm thuần, không đụng trạng thái ngoài."""
    n = len(toks)
    if n <= start or not isinstance(gl, dict) or not gl:
        return toks, 'skipped'
    forms = _div_forms(toks)
    byf = {}
    for i, f in enumerate(forms):
        byf.setdefault(f, []).append(i)
    uncertain = set()
    for f, idx in byf.items():
        vals = []
        for i in idx:
            v = gl.get(toks[i])
            if v is None:
                v = gl.get(key(toks[i]))
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv:
                vals.append(fv)
        if len(vals) < 2:
            continue
        a = np.asarray(vals, np.float64)
        sd = float(a.std(ddof=1))
        if sd < 1e-12:
            continue
        z = np.sort((a - a.mean()) / sd)
        if float(z[-1] - z[-2]) < zgap:
            uncertain.add(f)
    if not uncertain:
        return toks, 'no_uncertain'
    cnt, kept, rest = {}, [], []
    for i in range(n):
        f = forms[i]
        if i >= start and f in uncertain and cnt.get(f, 0) >= cap:
            rest.append(i)
        else:
            kept.append(i)
            cnt[f] = cnt.get(f, 0) + 1
    order = kept + rest
    return [toks[i] for i in order], ('moved' if order != list(range(n)) else 'kept')


def _div_apply(scope, base_bytes, workdir='.'):
    import hashlib, json, os
    from pathlib import Path
    import pandas as pd
    root = Path(workdir)
    path = root / 'submission.csv'
    control = path.read_bytes()
    report = dict(rows=0, moved=0, kept=0, skipped=0, no_uncertain=0, status='fallback')
    try:
        identity = scope['metric_identity']
        _ph = identity('CCO')

        def key(smiles):
            if not isinstance(smiles, str) or not smiles.strip() or smiles.strip() == 'CCO':
                return None
            k = identity(smiles)
            return None if k is None or k == _ph else k

        gl_of = scope['gl_of']
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows = []
        for mid, s in zip(frame.molecule_id, frame.smiles):
            toks = [t for t in str(s).split(';') if t]
            if not toks or toks[0].strip() in ('', 'CCO'):
                report['skipped'] += 1
                rows.append((mid, s))
                continue
            new, tag = _div_row(toks, gl_of(mid), key)
            report[tag] = report.get(tag, 0) + 1
            report['rows'] += 1
            if new != toks:
                report['moved'] += 1
            rows.append((mid, ';'.join(new)))
        out = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
        assert list(out.molecule_id) == list(frame.molecule_id)
        assert out.smiles.map(lambda v: 1 <= len(v.split(';')) <= 25).all()
        out.to_csv(path, index=False)
        report['status'] = 'ok'
    except Exception as exc:
        path.write_bytes(control)
        report.update(status='fallback', error=f'{type(exc).__name__}: {exc}'[:300])
    report['submission_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    print('DIV_APPLIED', json.dumps(report), flush=True)
    return report


DIV_REPORT = _div_apply(globals())
