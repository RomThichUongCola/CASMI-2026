"""Kiểm định model có THỰC SỰ dùng phổ đầu vào hay không.

Vì sao cần
----------
Một bộ sinh có thể đạt val_loss thấp mà vẫn phớt lờ đầu vào: nó chỉ học phân phối biên
của SMILES, và teacher forcing giấu điều đó vì luôn được cho tiền tố đúng. Dấu hiệu nhận
biết rẻ nhất là **phân phối token đầu giống hệt nhau giữa các truy vấn khác nhau**.

Phép thử ở đây là hoán đổi phổ: với hai truy vấn A, B ta tính phân phối token đầu khi dùng
phổ A, phổ B, rồi phổ A gắn với điều kiện của B. Nếu khoảng cách L1 giữa "phổ A" và
"phổ B" xấp xỉ khoảng cách giữa "phổ A" và "phổ hoán đổi", model không dùng phổ.

Đo trên tập VAL (cùng miền, cấu trúc chưa thấy) để không lẫn với vấn đề lệch miền.
"""

from __future__ import annotations

import argparse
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
from train_gen_bf16 import N_BINS, bin_spectrum, make_model, metadata_vector  # noqa: E402


def _first_token_probs(model, spectrum, precursor, meta, adduct, instrument, stoi, device):
    with torch.inference_mode():
        spec = torch.as_tensor(spectrum[None], dtype=torch.float32, device=device)
        prec = torch.as_tensor([precursor], dtype=torch.float32, device=device)
        m = torch.as_tensor(meta[None], dtype=torch.float32, device=device)
        add = torch.as_tensor([adduct_id(adduct)], dtype=torch.long, device=device)
        inst = torch.as_tensor([instrument_id(instrument)], dtype=torch.long, device=device)
        enc, cond = model.encode_condition(
            spec, prec, metadata=m, adduct_ids=add, instrument_ids=inst
        )
        bias = model.decoder_cond(cond) if model.decoder_cond is not None else None
        tok = torch.full((1, 1), stoi["<bos>"], dtype=torch.long, device=device)
        hidden = model.tok(tok) + model.pos(torch.zeros(1, dtype=torch.long, device=device))[None]
        if bias is not None:
            hidden = hidden + bias
        logits = model.decode_logits(
            hidden, enc, cond, torch.zeros(1, 1, dtype=torch.bool, device=device)
        )[0, -1]
        return torch.softmax(logits, -1).float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--proxy", type=Path, default=ROOT / "artifacts/gen_val_proxy.parquet")
    ap.add_argument("--queries", type=int, default=4)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--maxlen", type=int, default=72)
    ap.add_argument("--temperature", type=float, default=0.9)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = obj["config"]
    stoi = config["vocab"]
    itos = {i: t for t, i in stoi.items()}
    model = make_model(
        vocab_size=len(stoi), n_bins=N_BINS, d_model=config["d_model"],
        layers=config["layers"], maxlen=config["maxlen"],
        n_adducts=len(config["adducts"]), n_instruments=len(config["instruments"]),
        embedding_dim=config.get("embedding_dim", 0),
        decoder_conditioning=config.get("decoder_conditioning", False),
        decoder_film=config.get("decoder_film", False),
        use_binned_spectrum=config.get("use_binned_spectrum", True),
        encoder=config.get("encoder", "linear"),
        conv_channels=config.get("conv_channels", 128),
    ).to(device)
    model.load_state_dict(obj["model"])
    model.eval()

    frame = pd.read_parquet(args.proxy).iloc[: args.queries]
    prepared = []
    for row in frame.itertuples(index=False):
        mz = np.asarray(row.ms2_mzs, float)
        it = np.asarray(row.ms2_it, float)
        if len(it):
            it = it / max(float(it.max()), 1e-9)
        precursor = float(row.precursor_mz)
        spectrum, prec_cond = bin_spectrum(mz, it, precursor)
        adduct = str(row.adduct) if pd.notna(getattr(row, "adduct", "")) else ""
        instrument = str(getattr(row, "instrument", "Other"))
        meta = metadata_vector(
            precursor, float(getattr(row, "neutral_mass", 0.0)), 0.0,
            normalize_adduct(adduct),
        )
        prepared.append(dict(
            spectrum=spectrum, precursor=prec_cond, meta=meta,
            adduct=adduct, instrument=instrument, row=row,
        ))

    probs = [
        _first_token_probs(
            model, p["spectrum"], p["precursor"], p["meta"],
            p["adduct"], p["instrument"], stoi, device,
        )
        for p in prepared
    ]

    print("=== phân phối token đầu theo từng truy vấn ===")
    for i, p in enumerate(probs):
        top = np.argsort(-p)[:5]
        text = "  ".join(f"{itos[int(j)]!r}:{p[j]:.3f}" for j in top if int(j) in itos)
        print(f"  q{i} ({prepared[i]['row'].key14}) {text}")

    print("\n=== khoảng cách L1 giữa các phân phối ===")
    n = len(probs)
    off = []
    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.abs(probs[i] - probs[j]).sum()) / 2.0
            off.append(d)
            print(f"  q{i} vs q{j}: {d:.4f}")
    print(f"  trung binh: {np.mean(off):.4f}")

    print("\n=== hoán đổi phổ: dùng phổ i nhưng điều kiện (precursor/meta/adduct) của j ===")
    for i in range(min(n, 2)):
        j = (i + 1) % n
        mix = _first_token_probs(
            model, prepared[i]["spectrum"], prepared[j]["precursor"],
            prepared[j]["meta"], prepared[j]["adduct"], prepared[j]["instrument"],
            stoi, device,
        ) if prepared[i]["spectrum"].shape == prepared[j]["spectrum"].shape else None
        if mix is None:
            print("  bỏ qua (khác dạng phổ)")
            continue
        d_own = float(np.abs(probs[i] - probs[j]).sum()) / 2.0
        d_mix = float(np.abs(probs[i] - mix).sum()) / 2.0
        print(f"  phổ q{i}, điều kiện q{j}: L1 so với q{i} = {d_mix:.4f} "
              f"(gốc q{i} vs q{j} = {d_own:.4f})")

    print("\n=== chất lượng sinh tại T=%.2f ===" % args.temperature)
    for i, p in enumerate(prepared):
        gen = sample_candidates(
            model, p["spectrum"], p["precursor"], p["meta"], p["adduct"],
            p["instrument"], stoi, itos, n=args.samples, maxlen=args.maxlen,
            temperature=args.temperature, device=device,
        )
        valid = sum(1 for s in gen if _mol(s) is not None)
        print(f"  q{i}: hợp lệ {valid}/{len(gen)}  ví dụ: {gen[0][:60]!r}")
        print(f"       đáp án: {str(p['row'].smiles)[:60]!r}")


if __name__ == "__main__":
    main()
