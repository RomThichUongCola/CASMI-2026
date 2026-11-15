"""Cổng đăng ký trước cho bộ sinh: mô hình có THẬT SỰ dùng phổ không.

Vì sao có script này
--------------------
Một bộ sinh spectrum→SMILES có thể đạt token-loss thấp mà vẫn phớt lờ phổ: nó học phân phối
biên của SMILES, còn teacher forcing che mất điều đó vì luôn được cho tiền tố đúng. Đo được
trên `gen_run_cov150k`: thay toàn bộ phổ bằng số 0 chỉ đổi loss −0,00005 nats, và phân phối
token đầu của bốn phân tử khác nhau chỉ cách nhau L1 = 0,0017.

Ba chỉ số dưới đây là điều kiện CẦN, phải đo TRƯỚC khi bàn tới coverage@N:

    delta_loss_xao_tron  >= 0,20 nats   mô hình dùng phổ
    L1_token_dau         >= 0,05        đầu ra phụ thuộc đầu vào
    ty_le_hop_le         >= 0,80        đã học ngữ pháp SMILES

Không đạt thì coverage@N = 0 không nói lên điều gì về dữ liệu — nó chỉ nói đường vào của
phổ vẫn hỏng.

Lưu ý: với kiến trúc `peaks`, phép xáo trộn tác động lên CHÍNH token đỉnh. Xáo trộn vector
2000 bin trên một mô hình không dùng vector đó sẽ luôn cho delta = 0 một cách vô nghĩa.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_c3_sampler_coverage import _mol, sample_candidates  # noqa: E402
from eval_gen_class3 import adduct_id, instrument_id  # noqa: E402
from prepare_gen_train import normalize_adduct  # noqa: E402
from train_gen_bf16 import (  # noqa: E402
    DEFAULT_PEAK_TOKENS,
    N_BINS,
    PEAK_DIM,
    bin_spectrum,
    encode_smiles,
    make_model,
    metadata_vector,
    peak_features,
)

GATE_DELTA_LOSS = 0.20
GATE_L1 = 0.05
GATE_VALID = 0.80


def _load_model(checkpoint: Path, device: torch.device):
    obj = torch.load(checkpoint, map_location=device, weights_only=False)
    config = obj["config"]
    model = make_model(
        vocab_size=len(config["vocab"]), n_bins=N_BINS, d_model=config["d_model"],
        layers=config["layers"], maxlen=config["maxlen"],
        n_adducts=len(config["adducts"]), n_instruments=len(config["instruments"]),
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
    ).to(device)
    model.load_state_dict(obj["model"])
    model.eval()
    return model, config, obj


def _prepare(frame: pd.DataFrame, peak_tokens: int):
    spec, prec, meta, add, inst, peaks, masks, seqs, rows = [], [], [], [], [], [], [], [], []
    for row in frame.itertuples(index=False):
        mz = np.asarray(row.ms2_mzs, float)
        it = np.asarray(row.ms2_it, float)
        if len(it):
            it = it / max(float(it.max()), 1e-9)
        vec, p = bin_spectrum(mz, it, float(row.precursor_mz))
        adduct = str(getattr(row, "adduct", "") or "")
        instrument = str(getattr(row, "instrument", "Other") or "Other")
        feats, pmask = peak_features(mz, it, peak_tokens)
        spec.append(vec)
        prec.append(p)
        peaks.append(feats)
        masks.append(pmask)
        meta.append(metadata_vector(
            float(row.precursor_mz), float(getattr(row, "neutral_mass", 0.0)), 0.0,
            normalize_adduct(adduct),
        ))
        add.append(adduct_id(adduct))
        inst.append(instrument_id(instrument))
        seqs.append(str(row.smiles))
        rows.append(row)
    return (
        np.stack(spec), np.asarray(prec, dtype=np.float32), np.stack(meta),
        np.asarray(add, dtype=np.int64), np.asarray(inst, dtype=np.int64),
        np.stack(peaks), np.stack(masks), seqs, rows,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--proxy", type=Path, default=ROOT / "artifacts/gen_val_proxy_cnn.parquet")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--queries", type=int, default=4)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument(
        "--shuffle-repeats", type=int, default=8,
        help="số hoán vị lấy trung bình cho delta loss; 1 hoán vị duy nhất có độ nhiễu "
             "cùng cỡ với hiệu ứng cần đo",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/c3_gate")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, obj = _load_model(args.checkpoint, device)
    stoi = config["vocab"]
    itos = {i: t for t, i in stoi.items()}
    pad = stoi["<pad>"]
    peak_tokens = config.get("peak_tokens", DEFAULT_PEAK_TOKENS)

    frame = pd.read_parquet(args.proxy).iloc[: args.rows]
    spec, prec, meta, add, inst, peaks, masks, seqs, rows = _prepare(frame, peak_tokens)
    lengths = [len(encode_smiles(s, stoi, config["maxlen"])) for s in seqs]
    width = max(lengths)
    target = torch.full((len(seqs), width), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        target[i, : lengths[i]] = torch.as_tensor(encode_smiles(s, stoi, config["maxlen"]))

    S = torch.as_tensor(spec, dtype=torch.float32, device=device)
    P = torch.as_tensor(prec, dtype=torch.float32, device=device)
    M = torch.as_tensor(meta, dtype=torch.float32, device=device)
    A = torch.as_tensor(add, dtype=torch.long, device=device)
    I = torch.as_tensor(inst, dtype=torch.long, device=device)
    PK = torch.as_tensor(peaks, dtype=torch.float32, device=device)
    PM = torch.as_tensor(masks, dtype=torch.float32, device=device)
    T = target.to(device)
    uses_peaks = model.peak_in is not None
    print(f"[gate] encoder={config.get('encoder')} uses_peaks={uses_peaks} rows={len(S)}",
          flush=True)

    def token_loss(sp=None, pk=None, pm=None):
        with torch.inference_mode():
            logits = model(
                sp if sp is not None else S, P, T, metadata=M, adduct_ids=A,
                instrument_ids=I, peaks=pk if pk is not None else PK,
                peak_mask=pm if pm is not None else PM,
            )
            return float(torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                T[:, 1:].reshape(-1), ignore_index=pad,
            ))

    base = token_loss()
    # Vì sao lấy trung bình nhiều hoán vị: chạy lại cổng trên CÙNG một checkpoint với các
    # hoán vị khác nhau cho delta 0,00048 / 0,00068 / 0,00139 — chênh nhau 3 lần. Một hoán
    # vị duy nhất có độ nhiễu cùng cỡ với hiệu ứng cần đo, nên không thể kết luận xu hướng
    # từ nó.
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    samples = []
    for _ in range(max(args.shuffle_repeats, 1)):
        perm = torch.randperm(len(S), device=device, generator=generator)
        if uses_peaks:
            samples.append(token_loss(pk=PK[perm], pm=PM[perm]))
        else:
            samples.append(token_loss(sp=S[perm]))
    shuf = float(np.mean(samples))
    shuffle_std = float(np.std(samples))
    if uses_peaks:
        zero = token_loss(pk=torch.zeros_like(PK))
        what = "token dinh"
    else:
        zero = token_loss(sp=torch.zeros_like(S))
        what = "vector bin"

    def first_probs(index):
        with torch.inference_mode():
            enc, cond = model.encode_condition(
                S[index:index + 1], P[index:index + 1], metadata=M[index:index + 1],
                adduct_ids=A[index:index + 1], instrument_ids=I[index:index + 1],
                peaks=PK[index:index + 1], peak_mask=PM[index:index + 1],
            )
            bias = model.decoder_bias(cond, enc, PM[index:index + 1])
            tok = torch.full((1, 1), stoi["<bos>"], dtype=torch.long, device=device)
            hidden = model.tok(tok) + model.pos(
                torch.zeros(1, dtype=torch.long, device=device)
            )[None]
            if bias is not None:
                hidden = hidden + bias
            logits = model.decode_logits(
                hidden, enc, cond, torch.zeros(1, 1, dtype=torch.bool, device=device)
            )[0, -1]
            return torch.softmax(logits, -1).float().cpu().numpy()

    n_q = min(args.queries, len(S))
    probs = [first_probs(i) for i in range(n_q)]
    l1 = [
        float(np.abs(probs[i] - probs[j]).sum()) / 2.0
        for i in range(n_q) for j in range(i + 1, n_q)
    ]
    mean_l1 = float(np.mean(l1)) if l1 else 0.0

    valid_rates = []
    for i in range(n_q):
        gen = sample_candidates(
            model, spec[i], float(prec[i]), meta[i],
            str(getattr(rows[i], "adduct", "") or ""),
            str(getattr(rows[i], "instrument", "Other") or "Other"),
            stoi, itos, n=args.samples, maxlen=min(config["maxlen"], 120),
            temperature=args.temperature, device=device,
            peaks=peaks[i] if uses_peaks else None,
            peak_mask=masks[i] if uses_peaks else None,
        )
        valid_rates.append(sum(1 for s in gen if _mol(s) is not None) / max(len(gen), 1))
    valid = float(np.mean(valid_rates))

    checks = {
        "delta_loss_xao_tron": round(shuf - base, 5),
        "delta_loss_std": round(shuffle_std, 5),
        "shuffle_repeats": int(max(args.shuffle_repeats, 1)),
        "L1_token_dau": round(mean_l1, 5),
        "ty_le_hop_le": round(valid, 4),
    }
    passed = {
        "delta_loss_xao_tron": checks["delta_loss_xao_tron"] >= GATE_DELTA_LOSS,
        "L1_token_dau": checks["L1_token_dau"] >= GATE_L1,
        "ty_le_hop_le": checks["ty_le_hop_le"] >= GATE_VALID,
    }
    report = {
        "checkpoint": str(args.checkpoint),
        "encoder": config.get("encoder", "linear"),
        "epoch": obj.get("epoch"),
        "rows": int(len(S)),
        "xao_tron_tac_dong_len": what,
        "loss_dung_pho": round(base, 5),
        "loss_pho_khong": round(zero, 5),
        "loss_pho_xao_tron": round(shuf, 5),
        **checks,
        "nguong": {
            "delta_loss_xao_tron": GATE_DELTA_LOSS,
            "L1_token_dau": GATE_L1,
            "ty_le_hop_le": GATE_VALID,
        },
        "dat": passed,
        "ket_luan": "DAT" if all(passed.values()) else "KHONG DAT",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gate.json").write_text(json.dumps(report, indent=2))
    for key, value in report.items():
        print(f"  {key}: {value}")
    print(f"-> {args.out / 'gate.json'}")


if __name__ == "__main__":
    main()
