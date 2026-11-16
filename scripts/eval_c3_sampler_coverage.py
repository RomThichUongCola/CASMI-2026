"""Đo ĐỘ PHỦ (support coverage) của bộ sinh, tách hẳn khỏi xếp hạng.

Vì sao có script này
--------------------
Phép thử tách biệt đồng phân (`scripts/eval_isomer_separability.py`) cho thấy: khi vũ trụ
ứng viên đã được lấp đầy, bộ chấm MetFrag-lite đưa cấu trúc đúng vào top-25 với **96,7%**
và hạng trung vị **2**. Nên nút thắt của Class 3 không phải xếp hạng, mà là **đưa được
cấu trúc đúng vào danh sách**.

`eval_gen_class3.py` đo MRR ở beam 25 và cắt danh sách ở 25 khóa — ở đó một bộ sinh yếu
trông giống hệt một bộ sinh không tồn tại. Script này đo đại lượng khác:

    coverage@N = tỉ lệ truy vấn mà cấu trúc ĐÚNG nằm trong N mẫu sinh ra
                 (không cắt về 25, không chấm hạng)

Vì sao SAMPLING chứ không phải beam search
------------------------------------------
Beam search tìm chuỗi có xác suất cao nhất — nó trả lời "mẫu mode ở đâu", không trả lời
"phân phối có chứa đáp án không". Với câu hỏi độ phủ, công cụ đúng là lấy mẫu đa thức từ
phân phối (nhiệt độ > 0). Script này lấy mẫu, và báo thêm độ tương đồng Tanimoto lớn nhất
tới đáp án để phân biệt "gần đúng" với "hoàn toàn trống".

Vì sao decode batch hoá
-----------------------
`beam_search` trong `eval_gen_class3.py` chạy một forward cho MỖI beam ở mỗi bước, nên
width=200 là 200 forward/bước (~hàng giờ cho 31 truy vấn). Ở đây N chuỗi được giải mã
song song trong một forward/bước, cùng chi phí với N=1.

Chỉ khi coverage@N > 0 mới đáng bàn tới việc xếp hạng.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_gen_class3 import adduct_id, instrument_id
from c3_formula_constraint import parse_formula as _parse_formula
from c3_formula_constraint import atoms_in_partial as _atoms_in_partial
from c3_formula_constraint import token_allowed as _token_allowed
from c3_formula_constraint import is_complete as _is_complete  # noqa: E402
from prepare_gen_train import normalize_adduct  # noqa: E402
from train_gen_bf16 import (  # noqa: E402
    DEFAULT_PEAK_TOKENS,
    N_BINS,
    PEAK_DIM,
    bin_spectrum,
    composition_features,
    make_model,
    metadata_vector,
    peak_features,
)

RDLogger.DisableLog("rdApp.*")
_MFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=1)
def _tautomer_enumerator():
    from rdkit.Chem.MolStandardize import rdMolStandardize

    return rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200_000)
def _key14(smiles: str) -> str | None:
    """InChIKey14 chuẩn hoá tautomer, có fallback khoá thô.

    Một số bản RDKit cũ (như bản trên instance Vast) có binding
    `TautomerEnumerator.Canonicalize` hỏng. Fallback sang InChIKey thô vẫn là khoá hợp lệ,
    và vì CẢ HAI phía (đáp án và ứng viên sinh ra) đi qua cùng hàm này nên phép so sánh
    nhất quán. Khoá thô là thước đo CHẶT hơn (không gộp cặp tautomer), nên coverage đo
    được là cận dưới.

    Không dùng cột `key14` của parquet proxy làm mốc so sánh: cột đó được tính cục bộ bằng
    tautomer chuẩn hoá, trộn hai cơ sở sẽ tạo dương tính giả.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) else None
    if molecule is None:
        return None
    try:
        Chem.RemoveStereochemistry(molecule)
        try:
            molecule = _tautomer_enumerator().Canonicalize(molecule)
        except Exception:
            pass
        key = Chem.MolToInchiKey(molecule)
    except Exception:
        return None
    return key[:14] if key else None


def _mol(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def _formula(mol) -> str | None:
    if mol is None:
        return None
    try:
        return rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return None


@torch.inference_mode()
def sample_candidates(
    model,
    spectrum,
    precursor,
    metadata,
    adduct,
    instrument,
    stoi,
    itos,
    n,
    maxlen,
    temperature,
    device,
    top_k=0,
    generator=None,
    peaks=None,
    peak_mask=None,
    cfg_weight=1.0,
    target_formula=None,
):
    """Lấy mẫu n chuỗi SMILES song song từ phân phối của decoder.

    `cfg_weight > 1` bật classifier-free guidance: mỗi bước tính thêm một lượt forward với
    điều kiện bị bỏ, rồi lấy `logits_uncond + w * (logits_cond - logits_uncond)`. Chỉ dùng
    được với checkpoint huấn luyện kèm `--condition-dropout`.
    """
    model.eval()
    bos, eos, pad = stoi["<bos>"], stoi["<eos>"], stoi["<pad>"]
    spec = torch.as_tensor(spectrum[None], dtype=torch.float32, device=device)
    prec = torch.as_tensor([precursor], dtype=torch.float32, device=device)
    meta = torch.as_tensor(metadata[None], dtype=torch.float32, device=device)
    add = torch.as_tensor([adduct_id(adduct)], dtype=torch.long, device=device)
    inst = torch.as_tensor([instrument_id(instrument)], dtype=torch.long, device=device)

    pk = (
        torch.as_tensor(peaks[None], dtype=torch.float32, device=device)
        if peaks is not None
        else None
    )
    pm = (
        torch.as_tensor(peak_mask[None], dtype=torch.float32, device=device)
        if peak_mask is not None
        else None
    )
    encoded, condition = model.encode_condition(
        spec,
        prec,
        metadata=meta,
        adduct_ids=add,
        instrument_ids=inst,
        peaks=pk,
        peak_mask=pm,
    )
    bias = model.decoder_bias(condition, encoded, pm)

    use_cfg = cfg_weight is not None and abs(float(cfg_weight) - 1.0) > 1e-9
    if use_cfg:
        drop = torch.ones(1, dtype=torch.bool, device=device)
        enc_u, cond_u = model.encode_condition(
            spec,
            prec,
            metadata=meta,
            adduct_ids=add,
            instrument_ids=inst,
            peaks=pk,
            peak_mask=pm,
            condition_drop=drop,
        )
        bias_u = model.decoder_bias(cond_u, enc_u, pm)

    vocab_items = list(stoi.items())
    eos_id = eos
    tf = _parse_formula(target_formula) if target_formula else None
    seqs = torch.full((n, 1), bos, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(maxlen):
        length = seqs.shape[1]
        hidden = model.tok(seqs) + model.pos(torch.arange(length, device=device))[None]
        if bias is not None:
            hidden = hidden + bias
        mask = torch.triu(
            torch.ones(length, length, device=device, dtype=torch.bool), 1
        )
        memory = (
            encoded.expand(n, length, model.d_model)
            if encoded.shape[1] == 1
            else encoded.expand(n, -1, -1)
        )
        logits = model.decode_logits(
            hidden,
            memory,
            condition.expand(n, -1),
            mask,
        )[:, -1]
        if use_cfg:
            hidden_u = (
                model.tok(seqs) + model.pos(torch.arange(length, device=device))[None]
            )
            if bias_u is not None:
                hidden_u = hidden_u + bias_u
            memory_u = (
                enc_u.expand(n, length, model.d_model)
                if enc_u.shape[1] == 1
                else enc_u.expand(n, -1, -1)
            )
            logits_u = model.decode_logits(
                hidden_u,
                memory_u,
                cond_u.expand(n, -1),
                mask,
            )[:, -1]
            logits = logits_u + float(cfg_weight) * (logits - logits_u)

        logits[:, bos] = float("-inf")
        logits[:, pad] = float("-inf")
        if tf is not None:
            cur = seqs.tolist()
            blocked = torch.zeros_like(logits, dtype=torch.bool)
            for r, row_toks in enumerate(cur):
                toks = [itos.get(t, "") for t in row_toks[1:]]
                used = _atoms_in_partial(toks)
                done_now = _is_complete(used, tf)
                for tok, idx in vocab_items:
                    if not _token_allowed(tok, used, tf):
                        blocked[r, idx] = True
                if not done_now:      # chua du cong thuc thi khong duoc ket thuc
                    for cand in (eos_id, stoi.get("</s>")):
                        if cand is not None:
                            blocked[r, cand] = True
            logits = logits.masked_fill(blocked, float("-inf"))
        scaled = logits / max(temperature, 1e-6)
        if top_k and top_k < scaled.shape[-1]:
            cutoff = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = torch.softmax(scaled, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
        seqs = torch.cat([seqs, nxt[:, None]], dim=1)
        done |= nxt == eos
        if bool(done.all()):
            break

    out = []
    for row in seqs.tolist():
        tokens = []
        for token in row[1:]:
            if token == eos:
                break
            tokens.append(itos.get(token, ""))
        out.append("".join(tokens))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument(
        "--proxy", type=Path, default=ROOT / "artifacts/class3_proxy.parquet"
    )
    ap.add_argument("--samples", type=int, default=200, help="N mẫu cho mỗi truy vấn")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument(
        "--constrain-formula",
        action="store_true",
        help="chan token lam vuot qua cong thuc cua truy van",
    )
    ap.add_argument(
        "--cfg-weight",
        type=float,
        default=1.0,
        help="he so classifier-free guidance; 1.0 la tat",
    )
    ap.add_argument("--maxlen", type=int, default=72)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--force-adduct",
        default=None,
        help="ép adduct về giá trị này (dùng khi train không có cột adduct, "
        "tránh bơm embedding adduct CHƯA TRAIN vào conditioning)",
    )
    ap.add_argument(
        "--force-instrument",
        default=None,
        help="ép instrument về giá trị này (cùng lý do)",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/c3_sampler_coverage")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = obj["config"]
    stoi = config["vocab"]
    itos = {index: token for token, index in stoi.items()}
    model = make_model(
        vocab_size=len(stoi),
        n_bins=N_BINS,
        d_model=config["d_model"],
        layers=config["layers"],
        maxlen=config["maxlen"],
        n_adducts=len(config["adducts"]),
        n_instruments=len(config["instruments"]),
        embedding_dim=config.get("embedding_dim", 0),
        decoder_conditioning=config.get("decoder_conditioning", False),
        decoder_film=config.get("decoder_film", False),
        use_binned_spectrum=config.get("use_binned_spectrum", True),
        encoder=config.get("encoder", "linear"),
        conv_channels=config.get("conv_channels", 128),
        peak_dim=config.get("peak_dim", PEAK_DIM),
        peak_tokens=config.get("peak_tokens", DEFAULT_PEAK_TOKENS),
        fp_bits=config.get("fp_bits", 0),
        decoder_skip=config.get("decoder_skip", False),
        encoder_condition=config.get("encoder_condition", True),
        n_structures=config.get("n_structures", 0),
        struct_dim=config.get("struct_dim", 256),
        meta_dim=config.get("meta_dim", 4),
    ).to(device)
    model.load_state_dict(obj["model"])
    model.eval()
    print(
        f"[cov] ckpt={args.checkpoint.name} step={obj.get('step', '?')} "
        f"N={args.samples} T={args.temperature} maxlen={args.maxlen} device={device}",
        flush=True,
    )

    frame = pd.read_parquet(args.proxy)
    if args.limit:
        frame = frame.iloc[: args.limit]
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    rows = []
    for i, row in enumerate(frame.itertuples(index=False)):
        mz = np.asarray(row.ms2_mzs, float)
        it = np.asarray(row.ms2_it, float)
        if len(it):
            it = it / max(float(it.max()), 1e-9)
        precursor = float(row.precursor_mz)
        spectrum, prec_cond = bin_spectrum(mz, it, precursor)
        neutral = float(getattr(row, "neutral_mass", 0.0))
        adduct_text = (
            args.force_adduct if args.force_adduct is not None else str(row.adduct)
        )
        instrument_text = (
            args.force_instrument
            if args.force_instrument is not None
            else str(getattr(row, "instrument", "QTOF"))
        )
        meta = metadata_vector(precursor, neutral, 0.0, normalize_adduct(adduct_text))
        if config.get("formula_conditioning"):
            # checkpoint duoc huan luyen voi vector thanh phan noi vao metadata; thieu no thi
            # tang Linear(18 -> d) nhan vao vector 4 chieu va chet ngay.
            meta = np.concatenate([meta, composition_features(str(row.smiles))])

        pk = pm = None
        if model.peak_in is not None:
            pk, pm = peak_features(
                mz, it, n_tokens=config.get("peak_tokens", DEFAULT_PEAK_TOKENS)
            )
        generated = sample_candidates(
            model,
            spectrum,
            prec_cond,
            meta,
            adduct_text,
            instrument_text,
            stoi,
            itos,
            n=args.samples,
            maxlen=args.maxlen,
            temperature=args.temperature,
            device=device,
            top_k=args.top_k,
            generator=gen,
            peaks=pk,
            peak_mask=pm,
            cfg_weight=args.cfg_weight,
            target_formula=(str(row.formula) if args.constrain_formula else None),
        )

        truth_smiles = str(row.smiles)
        truth_key = _key14(truth_smiles)
        truth_formula = str(row.formula)
        truth_mol = _mol(truth_smiles)
        truth_fp = _MFP.GetFingerprint(truth_mol) if truth_mol is not None else None

        keys, formulas = [], []
        best_tan = 0.0
        best_fm_tan = 0.0
        n_mol = 0
        for cand in generated:
            mol = _mol(cand)
            if mol is None:
                continue
            n_mol += 1
            k = _key14(cand)
            if k:
                keys.append(k)
            f = _formula(mol)
            formulas.append(f)
            if truth_fp is not None:
                tan = DataStructs.TanimotoSimilarity(truth_fp, _MFP.GetFingerprint(mol))
                best_tan = max(best_tan, tan)
                if f == truth_formula:
                    best_fm_tan = max(best_fm_tan, tan)

        rank = keys.index(truth_key) + 1 if truth_key in keys else None
        rows.append(
            dict(
                key14=truth_key,
                n_generated=len(generated),
                n_mol=n_mol,
                n_unique_keys=len(set(keys)),
                n_formula_match=sum(1 for f in formulas if f == truth_formula),
                covered=int(rank is not None),
                rank=rank,
                best_tanimoto=round(best_tan, 4),
                best_formula_match_tanimoto=round(best_fm_tan, 4),
            )
        )
        if (i + 1) % 5 == 0:
            print(
                f"  {i + 1}/{len(frame)} phủ={sum(r['covered'] for r in rows)} "
                f"formula_match={sum(r['n_formula_match'] > 0 for r in rows)}",
                flush=True,
            )

    d = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out / "per_query.csv", index=False)
    report = {
        "checkpoint": str(args.checkpoint),
        "samples": args.samples,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "maxlen": args.maxlen,
        "force_adduct": args.force_adduct,
        "force_instrument": args.force_instrument,
        "queries": int(len(d)),
        "coverage_at_N": round(float(d.covered.mean()), 4),
        "covered": int(d.covered.sum()),
        "median_unique_keys": float(d.n_unique_keys.median()),
        "median_formula_match": float(d.n_formula_match.median()),
        "queries_with_any_formula_match": int((d.n_formula_match > 0).sum()),
        "median_best_tanimoto": round(float(d.best_tanimoto.median()), 4),
        "median_best_formula_match_tanimoto": round(
            float(d.best_formula_match_tanimoto.median()), 4
        ),
        "queries_best_tanimoto_ge_0_5": int((d.best_tanimoto >= 0.5).sum()),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    for k, v in report.items():
        print(f"  {k}: {v}")
    print(f"-> {args.out / 'report.json'}")


if __name__ == "__main__":
    main()
