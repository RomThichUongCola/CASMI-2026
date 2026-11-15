"""Chẩn đoán bộ sinh: phân phối token đầu và độ đa dạng mẫu theo nhiệt độ.

Câu hỏi: một bộ sinh "coverage@N = 0" hỏng vì (a) sập mode — mọi mẫu là một chuỗi, hay
(b) đa dạng nhưng sai? Hai nguyên nhân này cần hai cách chữa khác nhau, nên phải tách.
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

from eval_c3_sampler_coverage import _key14, _mol, sample_candidates  # noqa: E402
from eval_gen_class3 import adduct_id, instrument_id  # noqa: E402
from prepare_gen_train import normalize_adduct  # noqa: E402
from train_gen_bf16 import (  # noqa: E402
    DEFAULT_PEAK_TOKENS,
    N_BINS,
    PEAK_DIM,
    bin_spectrum,
    make_model,
    metadata_vector,
    peak_features,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--proxy", type=Path, default=ROOT / "artifacts/class3_proxy.parquet")
    ap.add_argument("--queries", type=int, default=3)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--maxlen", type=int, default=72)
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

    frame = pd.read_parquet(args.proxy).iloc[: args.queries]
    for i, row in enumerate(frame.itertuples(index=False)):
        mz = np.asarray(row.ms2_mzs, float)
        it = np.asarray(row.ms2_it, float)
        if len(it):
            it = it / max(float(it.max()), 1e-9)
        precursor = float(row.precursor_mz)
        spectrum, prec_cond = bin_spectrum(mz, it, precursor)
        meta = metadata_vector(
            precursor, float(getattr(row, "neutral_mass", 0.0)), 0.0,
            normalize_adduct(str(row.adduct)),
        )

        # phân phối token đầu tiên
        with torch.inference_mode():
            spec = torch.as_tensor(spectrum[None], dtype=torch.float32, device=device)
            prec = torch.as_tensor([prec_cond], dtype=torch.float32, device=device)
            m = torch.as_tensor(meta[None], dtype=torch.float32, device=device)
            add = torch.as_tensor([adduct_id(str(row.adduct))], dtype=torch.long, device=device)
            inst = torch.as_tensor(
                [instrument_id(str(getattr(row, "instrument", "QTOF")))],
                dtype=torch.long, device=device,
            )
            enc, cond = model.encode_condition(
                spec, prec, metadata=m, adduct_ids=add, instrument_ids=inst
            )
            bias = model.decoder_cond(cond) if model.decoder_cond is not None else None
            tok = torch.full((1, 1), stoi["<bos>"], dtype=torch.long, device=device)
            hidden = model.tok(tok) + model.pos(torch.zeros(1, dtype=torch.long, device=device))[None]
            if bias is not None:
                hidden = hidden + bias
            logits = model.decode_logits(
                hidden, enc, cond,
                torch.zeros(1, 1, dtype=torch.bool, device=device),
            )[0, -1]
            probs = torch.softmax(logits, -1)
            top = torch.topk(probs, 5)
        first = "  ".join(
            f"{itos[int(j)]!r}:{float(v):.2f}" for v, j in zip(top.values.tolist(), top.indices.tolist())
            if int(j) in itos
        )

        print(f"\n=== truy vấn {i} key={row.key14} công thức={row.formula} ===")
        print(f"  đáp án         : {str(row.smiles)[:70]}")
        print(f"  token đầu      : {first}")
        for temperature in (1.0, 1.5, 2.0):
            pk = pm = None
            if model.peak_in is not None:
                pk, pm = peak_features(
                    mz, it, n_tokens=config.get("peak_tokens", DEFAULT_PEAK_TOKENS)
                )
            gen = sample_candidates(
                model, spectrum, prec_cond, meta, str(row.adduct),
                str(getattr(row, "instrument", "QTOF")), stoi, itos,
                n=args.samples, maxlen=args.maxlen, temperature=temperature,
                device=device, peaks=pk, peak_mask=pm,
            )
            keys = {_key14(s) for s in gen if _key14(s)}
            mols = sum(1 for s in gen if _mol(s) is not None)
            print(f"  T={temperature:.1f}: hợp lệ {mols}/{len(gen)}, khoá duy nhất {len(keys)}")
            for s in gen[:4]:
                print(f"      {s[:70]}")
        del spec, prec, m, add, inst, enc, cond


if __name__ == "__main__":
    main()
