"""Rig Class-3: đo recall của generator theo số parent và độ mới lạ.

Câu hỏi: với cấu trúc đáp án bị loại khỏi bể, engine-1 sinh lại được nó bao nhiêu lần,
và con số đó phụ thuộc thế nào vào (a) số parent, (b) việc các analog gần nhất bị ẩn.

Thiết kế:
  - Lấy phân tử từ train (timsTOF, khối lượng 200-500, >=3 phổ, cấu trúc có trong bể).
  - Ẩn toàn bộ phổ của chính đáp án khỏi thư viện tham chiếu.
  - M = 0/5/20: ẩn thêm phổ của M analog gần nhất (mô phỏng "không có họ hàng gần").
  - Sinh với K parent và trần gen_max_total; kiểm tra khoá scorer của đáp án có trong
    danh sách sinh ra không.

Chạy trên Kaggle (CPU, không tốn hạn mức GPU). Không cần ranker, không cần FPNet.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd


def locate(name: str, roots) -> str:
    for root in roots:
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return sorted(hits, key=len)[0]
    raise FileNotFoundError(name)


def prepare_workdir(workdir: str, pool_dir: str, code_dir: str) -> str:
    os.makedirs(workdir, exist_ok=True)
    for name in ("pool_meta.parquet", "pool_fp.npy", "fp_bits.npy",
                 "train_structs.parquet", "train_fp_sel.npy"):
        src = os.path.join(pool_dir, name)
        dst = os.path.join(workdir, name)
        if os.path.exists(dst):
            continue
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        os.symlink(src, dst)
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return workdir


def build_cache(train_parquet: str, workdir: str) -> None:
    if os.path.exists(os.path.join(workdir, "spec_off.npy")):
        print("[rig] spec cache da co, bo qua build", flush=True)
        return
    from casmi.build import build_spec_cache
    t0 = time.time()
    build_spec_cache(train_parquet, workdir)
    print(f"[rig] build cache {time.time() - t0:.0f}s", flush=True)


def select_molecules(L, pool, n_mol: int, mass_lo: float, mass_hi: float, min_spectra: int,
                     query_libs=None):
    """Chọn phân tử theo kiểu vector hoá.

    Bản cũ quét lại toàn bộ mảng phổ cho TỪNG cấu trúc (O(n²)): 275k cấu trúc × 2,5M phổ
    ≈ 7e11 phép so, mất ~98 phút. Ở đây gom nhóm một lần bằng bincount.
    """
    nm = L.meta["nm"].values.astype(np.float64)
    instr = L.meta["instr"].values
    sid = L.sid
    valid = ~np.isnan(nm)
    if query_libs is not None:
        valid &= np.isin(L.lib, query_libs)
    valid &= (instr == 0)                       # timsTOF
    u, inv = np.unique(sid, return_inverse=True)
    cnt = np.bincount(inv[valid], minlength=len(u)).astype(np.int64)
    mass = np.asarray(L.struct_mass, np.float64)[u]
    key_ok = np.fromiter((k in pool.key2pid for k in L.struct_key[u]), bool, len(u))
    ok = (cnt >= min_spectra) & (mass >= mass_lo) & (mass <= mass_hi) & key_ok
    cand = np.column_stack([mass[ok], u[ok]])
    if not len(cand):
        return []
    cand = cand[np.argsort(cand[:, 0], kind="mergesort")]
    idx = np.linspace(0, len(cand) - 1, min(n_mol, len(cand))).round().astype(int)
    return [int(cand[i, 1]) for i in sorted(set(idx.tolist()))]


def spectra_for(L, sid: int, max_spectra: int = 16, query_libs=None):
    rows = np.flatnonzero(L.sid == sid)
    if query_libs is not None:
        rows = rows[np.isin(L.lib[rows], query_libs)]
    rows = rows[:max_spectra]
    out = []
    for r in rows:
        a, b = L.off[r], L.off[r + 1]
        ce = L.meta.ce_mean.values[r] if "ce_mean" in L.meta.columns else None
        out.append(dict(mz=np.asarray(L.mz[a:b], np.float32),
                        it=np.asarray(L.it[a:b], np.float32),
                        mode=int(L.mode[r]),
                        prec=float(L.prec[r]),
                        adduct=str(L.meta.adduct.values[r]) if "adduct" in L.meta.columns else "[M+H]+",
                        ce=None if ce is None or not np.isfinite(ce) else float(ce),
                        ce_n=int(L.meta.ce_n.values[r]) if "ce_n" in L.meta.columns else 1))
    return out, rows


def _parent_rank(gen, aid, truth_key):
    """Bộ chọn rẻ nhất: xếp ứng viên sinh theo hạng của PARENT trong danh sách analog.

    Không cần mô hình nào, nên nó là mốc so sánh: nếu bộ chọn mảnh phổ không hơn được
    cách xếp theo parent thì đừng đưa nó vào pipeline.
    """
    if not gen:
        return None, None
    pos = {s: i for i, s in enumerate(aid)}
    order = sorted(range(len(gen)),
                   key=lambda i: (pos.get(gen[i].get("parent"), 10 ** 6), i))
    keys = [gen[i]["key"] for i in order]
    hit = bool(keys[0] == truth_key)
    rank = next((j for j, k in enumerate(keys, start=1) if k == truth_key), None)
    return hit, rank


def _frag_rank(spectra, gen, truth_key, ppm=10.0):
    """Xếp hạng ứng viên SINH bằng mức giải thích mảnh phổ (`f_comb_max`).

    Vì sao đây là bộ chọn đáng thử: ứng viên sinh ra cùng công thức với đáp án theo
    cấu trúc, nên đúng chỗ mà reranker cùng-công-thức từng cho +0,09..0,15 MRR.
    Recall của generator ở K=40 là 78%, nhưng chọn ngẫu nhiên trong ~94 ứng viên chỉ
    trúng ~1% — toàn bộ vấn đề nằm ở bước chọn này.

    Trả (hit, rank, n_scored). None nếu thiếu module đặc trưng.
    """
    try:
        import rr_features_runtime as RR
    except Exception:
        return None, None, 0
    scored = []
    for g in gen:
        inf = RR.frag_info(str(g.get("smiles", "")))
        if inf is None:
            continue
        masses, _m, _nf, _nr, pairs = inf
        try:
            fe = RR.features_for(masses, pairs, spectra, ppm=ppm)
        except Exception:
            continue
        scored.append((float(fe.get("f_comb_max", 0.0)), g["key"]))
    if not scored:
        return None, None, 0
    scored.sort(key=lambda t: -t[0])
    hit = bool(scored[0][1] == truth_key)
    rank = next((i for i, (_s, k) in enumerate(scored, start=1) if k == truth_key), None)
    return hit, rank, len(scored)


def _z_from_bank(spectra):
    """Vector z (logits) từ mô hình phổ→fingerprint, đúng cách engine dựng item."""
    bank = _W.get("bank")
    if bank is None:
        return None
    from casmi import fpnet as _fpnet, chem as _chem
    from casmi.spectra import merge_spectra as _merge
    items_s = []
    for s in spectra:
        pm, pi = _fpnet.prep_peaks(s['mz'], s['it'], s['prec'])
        ok = s['ce'] is not None and np.isfinite(s['ce'])
        items_s.append(dict(mz=pm, it=pi, prec=s['prec'], adduct_ix=_chem.adduct_index(s['adduct']),
                            ce=float(s['ce']) if ok else 0.0, ce_known=1.0 if ok else 0.0,
                            n_merged=min(int(s.get('ce_n', 1)), 8), mode=float(s['mode'])))
    items_m = []
    for md in (1, -1):
        grp = [x for x in spectra if x['mode'] == md]
        if not grp:
            continue
        mm, ii = _merge([(x['mz'], x['it']) for x in grp])
        prec = float(np.median([x['prec'] for x in grp]))
        pm, pi = _fpnet.prep_peaks(mm, ii, prec)
        ces = [x['ce'] for x in grp if x['ce'] is not None and np.isfinite(x['ce'])]
        ads = [x['adduct'] for x in grp]
        ad = max(set(ads), key=ads.count)
        items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=_chem.adduct_index(ad),
                            ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                            n_merged=min(len(grp), 8), mode=float(md)))
    zs, _ = bank.logits_el(items_s)
    zm, _ = bank.logits_el(items_m)
    return 0.5 * (zs.mean(0) + zm.mean(0))


_W = {}


def _one(sid):
    """Một phân tử: đo recall cho toàn bộ lưới (M, K, cap). Chạy trong worker fork."""
    L = _W["L"]; pool = _W["pool"]; eng = _W["eng"]
    m_list = _W["m_list"]; k_list = _W["k_list"]; cap_list = _W["cap_list"]
    ppm_win = _W["ppm_win"]; query_libs = _W["query_libs"]
    out = []
    truth_key = L.struct_key[sid]
    truth_pid = pool.key2pid.get(truth_key, -1)
    spectra, srows = spectra_for(L, sid, query_libs=query_libs)
    nms = np.asarray(L.meta["nm"].values[srows], np.float64)
    nms = nms[np.isfinite(nms)]
    if not len(nms) or not spectra:
        return out
    target = float(np.median(nms))

    base_mask = np.zeros(len(L.sid), bool)
    base_mask[srows] = True                       # ẩn phổ của chính đáp án
    for M in m_list:
        mask = base_mask.copy()
        absent_pids = set()                        # cấu trúc VẮNG khỏi bể, không chỉ vắng phổ
        if M > 0:
            a0 = eng.analogs(spectra, target, exclude=base_mask)
            top = [s for s, _, _, _ in a0[:M]]
            mask |= np.isin(L.sid, top)
            # Đây là điểm khác biệt so với rig cũ: M láng giềng gần nhất bị coi là KHÔNG
            # TỒN TẠI trong bể, nên chúng cũng không được nằm trong `seen` (tập cấu trúc mà
            # generator bị cấm sinh lại). Nếu vẫn để trong `seen`, generator bị chặn sinh
            # đúng những cấu trúc mà ở bài Class-3 thật nó PHẢI sinh ra được.
            absent_pids = {pool.key2pid.get(L.struct_key[s], -1) for s in top}
        analogs = eng.analogs(spectra, target, exclude=mask)
        win = pool.window(target, ppm_win)
        if not len(win):
            win = pool.window(target, 30.0)
        seen = {pool.key[c] for c in win if c != truth_pid and c not in absent_pids}
        aid = [s for s, _, _, _ in analogs]
        _zq = None
        if _W.get("bank") is not None:
            try:
                _zq = _z_from_bank(spectra)
            except Exception:
                _zq = None
        for K, cap in zip(k_list, cap_list):
            eng.cfg.gen_n_analog = K
            eng.cfg.gen_max_total = cap
            t1 = time.time()
            gen = eng.generate(analogs, target, seen)
            keys = [g["key"] for g in gen]
            hit = truth_key in keys
            hit_frag = rank_frag = n_frag = None
            if gen and K == max(k_list):
                # bộ chọn chỉ cần đo một lần, ở cấu hình K lớn nhất (nhiều ứng viên nhất)
                hit_frag, rank_frag, n_frag = _frag_rank(spectra, gen, truth_key, ppm_win)
            hit_par, rank_par = _parent_rank(gen, aid, truth_key)
            hit_fz = None; rank_fz = None
            if _W.get("bank") is not None and gen:
                try:
                    from casmi import chem as _chem2
                    _z = _zq
                    _bits = _W.get("bits")
                    if _z is None:
                        raise ValueError("no z")
                    _sc = []
                    for _g in gen:
                        _fp = _chem2.raw_fingerprint(str(_g.get("smiles", "")))
                        if _fp is None:
                            continue
                        _v = np.unpackbits(np.packbits(_fp))[:_chem2.FP_RAW_BITS][_bits].astype(np.float32)
                        _sc.append((float(_v @ _z), _g["key"]))
                    if _sc:
                        _sc.sort(key=lambda t: -t[0])
                        hit_fz = bool(_sc[0][1] == truth_key)
                        for _r0, (_s0, _k0) in enumerate(_sc):
                            if _k0 == truth_key:
                                rank_fz = _r0 + 1
                                break
                except Exception:
                    hit_fz = None
            rank_of_parent = None
            if hit:
                p = next(g for g in gen if g["key"] == truth_key)["parent"]
                rank_of_parent = aid.index(p) if p in aid else None
            out.append(dict(molecule=truth_key, sid=int(sid), M=M, K=K, cap=cap,
                            n_analogs=len(analogs), n_gen=len(gen), hit=bool(hit),
                            hit_fz=hit_fz, rank_fz=rank_fz,
                            hit_frag=hit_frag, rank_frag=rank_frag, n_frag=n_frag,
                            hit_par=hit_par, rank_par=rank_par,
                            parent_rank=rank_of_parent, secs=round(time.time() - t1, 3)))
    return out


def run(cfg, workdir, outdir, n_mol, m_list, k_list, cap_list, ppm_win=10.0,
        mass_lo=200.0, mass_hi=500.0, min_spectra=3, query_libs=None, workers=4,
        max_seconds=0, bank_path=None, bits_path=None):
    if len(k_list) != len(cap_list):
        raise ValueError("k_list va cap_list phai bang nhau")
    os.makedirs(outdir, exist_ok=True)
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi.engine import Engine, EngineCfg

    L = Library(workdir)
    pool = Pool(workdir, load_frag=False)
    train_fp = np.load(os.path.join(workdir, "train_fp_sel.npy"))
    eng = Engine(L, pool, train_fp, EngineCfg(generate=True), bank=None, verbose=True)

    sids = select_molecules(L, pool, n_mol, mass_lo, mass_hi, min_spectra, query_libs)
    print(f"[rig] chon {len(sids)} phan tu, workers={workers}", flush=True)
    if not sids:
        raise SystemExit("khong chon duoc phan tu nao")

    _bank = None; _bits = None
    if bank_path:
        from casmi import fpnet as _fpnet
        _bank = _fpnet.ModelBank([bank_path], device="cpu")
        _bits = np.load(bits_path)
        print(f"[rig] bank {bank_path} | bits {len(_bits)}", flush=True)
    _W.update(L=L, pool=pool, eng=eng, m_list=list(m_list), k_list=list(k_list),
              cap_list=list(cap_list), ppm_win=ppm_win, query_libs=query_libs,
              bank=_bank, bits=_bits)
    rows_out = []
    t0 = time.time()
    if workers and workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as wpool:
            for i, res in enumerate(wpool.imap_unordered(_one, sids, chunksize=1)):
                rows_out.extend(res)
                if i % 10 == 0:
                    print(f"[rig] {i + 1}/{len(sids)} {time.time() - t0:.0f}s", flush=True)
    else:
        for i, sid in enumerate(sids):
            rows_out.extend(_one(sid))
            print(f"[rig] {i + 1}/{len(sids)} {time.time() - t0:.0f}s", flush=True)
            if max_seconds and (time.time() - t0) > max_seconds:
                print(f"[rig] dung som: het {max_seconds}s o {i + 1}/{len(sids)}", flush=True)
                break

    df = pd.DataFrame(rows_out)
    if df.empty:
        print("[rig] khong co dong nao (het gio truoc phan tu dau?)", flush=True)
        return df
    df.to_csv(os.path.join(outdir, "rig_rows.csv"), index=False)
    summ = (df.groupby(["M", "K", "cap"])
              .agg(n=("hit", "size"), recall=("hit", "mean"),
                   top1_fz=("hit_fz", "mean"), top1_frag=("hit_frag", "mean"),
                   top1_par=("hit_par", "mean"),
                   mean_gen=("n_gen", "mean"),
                   mean_analogs=("n_analogs", "mean"))
              .reset_index())
    summ.to_csv(os.path.join(outdir, "rig_summary.csv"), index=False)
    print("\n=== TONG HOP ===")
    print(summ.to_string(index=False))
    with open(os.path.join(outdir, "rig_summary.json"), "w") as f:
        json.dump(dict(rows=int(len(df)), molecules=int(df.molecule.nunique()),
                       summary=summ.to_dict(orient="records")), f, indent=1)
    # phân bố hạng parent khi trúng
    hit = df[df.hit]
    if len(hit):
        print("\nparent_rank khi trung:", hit.parent_rank.describe().to_dict())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-mol", type=int, default=120)
    ap.add_argument("--m-list", type=int, nargs="+", default=[0, 5, 20])
    ap.add_argument("--k-list", type=int, nargs="+", default=[6, 20, 20, 40])
    ap.add_argument("--cap-list", type=int, nargs="+", default=[150, 150, 600, 600])
    a = ap.parse_args()
    cfg_ppm = 10.0
    run(a, a.workdir, a.outdir, a.n_mol, a.m_list, a.k_list, a.cap_list)
