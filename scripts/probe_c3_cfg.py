"""Do xem nhanh VO DIEU KIEN co that su khac nhanh CO DIEU KIEN khong.

Vi sao can: classifier-free guidance khuech dai hieu `logits(co dieu kien) - logits(vo dieu
kien)`. Neu hieu do bang 0 thi CFG chi nhan len so khong, va moi gio GPU cho no la lang phi.
Day la dung loai dung cu ma repo nay bat buoc phai co truoc mot lan chay dai: do co che,
khong do loss.

Ba so do:
  1. |logits_cond - logits_uncond| tren cung mot mau  -> CFG co nguyen lieu de khuech dai?
  2. L1 phan phoi token dau (cond vs uncond, cung mau) -> dieu kien co doi dau ra khong?
  3. L1 phan phoi token dau giua HAI mau khac nhau (cond) -> con so da theo doi tu truoc
  4. delta CE khi xao tron dinh -> co phu thuoc vao pho khong

Chay:
  python scripts/probe_c3_cfg.py --checkpoint artifacts/gen_run_cfg/epoch1.pt \
      --train artifacts/gen_train_cnn150k.parquet --rows 96
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_gen_bf16 import (  # noqa: E402
    DEFAULT_PEAK_TOKENS,
    N_BINS,
    PEAK_DIM,
    load_dataset,
    make_model,
    make_targets,
    split_keys,
)

GATE_LOGIT_GAP = 0.05   # |logits_cond - logits_uncond| trung binh phai vuot muc nay
GATE_FIRST_L1 = 0.02    # L1 phan phoi token dau, cung mau, phai vuot muc nay


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument(
        "--limit",
        type=int,
        default=20000,
        help="so dong dau doc tu parquet; phai nho, vi dung dac trung dinh cho ca 150k\ndong ton ~1,3 GB RAM va tung lam nghen instance 15 GB",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = obj["config"]
    stoi = config["vocab"]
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
    ).to(device)
    model.load_state_dict(obj["model"])
    model.eval()

    drop_rate = config.get("condition_dropout", 0.0)
    print(f"[cfg] checkpoint epoch={obj.get('epoch')} condition_dropout={drop_rate}")
    if drop_rate <= 0:
        print("[cfg] CANH BAO: checkpoint nay huan luyen KHONG bo dieu kien.")
        print("[cfg] Nhanh vo dieu kien la ngoai phan phoi, so do khong dung de ket luan.")

    data = load_dataset(
        args.train,
        maxlen=config["maxlen"],
        limit=args.limit,
        embeddings_path=None,
        peak_tokens=config.get("peak_tokens", DEFAULT_PEAK_TOKENS),
        fp_bits=config.get("fp_bits", 0),
        stoi=config["vocab"],
    )
    _, val_keys = split_keys(data.keys, args.seed, args.val_fraction)
    val_set = set(val_keys)
    index = [i for i, k in enumerate(data.keys) if k in val_set][: args.rows]
    if len(index) < 8:
        index = list(range(min(args.rows, len(data.keys))))
    idx = np.asarray(index)

    def batch(sel_idx):
        return dict(
            spec=torch.as_tensor(data.spectra[sel_idx], device=device),
            prec=torch.as_tensor(data.precursors[sel_idx], device=device),
            meta=torch.as_tensor(data.metadata[sel_idx], device=device),
            add=torch.as_tensor(data.adducts[sel_idx], device=device),
            inst=torch.as_tensor(data.instruments[sel_idx], device=device),
            pk=torch.as_tensor(data.peaks[sel_idx], device=device) if data.peaks is not None else None,
            pm=torch.as_tensor(data.peak_mask[sel_idx], device=device) if data.peak_mask is not None else None,
            target=make_targets([data.sequences[i] for i in sel_idx], data.stoi["<pad>"], device),
        )

    def run(b, cdrop=None):
        with torch.inference_mode():
            return model(
                b["spec"], b["prec"], b["target"][:, :-1],
                metadata=b["meta"], adduct_ids=b["add"], instrument_ids=b["inst"],
                peaks=b["pk"], peak_mask=b["pm"], condition_drop=cdrop,
            )

    b = batch(idx)
    n = b["spec"].shape[0]
    pad = data.stoi["<pad>"]
    logits_c = run(b)
    logits_u = run(b, torch.ones(n, dtype=torch.bool, device=device))

    ce_c = float(F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]),
                                 b["target"][:, 1:].reshape(-1), ignore_index=pad))
    ce_u = float(F.cross_entropy(logits_u.reshape(-1, logits_u.shape[-1]),
                                 b["target"][:, 1:].reshape(-1), ignore_index=pad))
    gap = (logits_c - logits_u).abs()
    gap_mean = float(gap.mean())
    gap_max = float(gap.max())

    pc = torch.softmax(logits_c[:, 0], -1)
    pu = torch.softmax(logits_u[:, 0], -1)
    first_l1 = float((pc - pu).abs().sum(-1).mean())
    # L1 giua hai mau KHAC nhau, ca hai deu co dieu kien
    if n >= 2:
        cross_l1 = float((pc[:-1] - pc[1:]).abs().sum(-1).mean())
    else:
        cross_l1 = float("nan")

    # xao tron dinh (ca peaks lan mask)
    shuf = torch.randperm(n, device=device)
    b2 = dict(b)
    b2["pk"] = b["pk"][shuf] if b["pk"] is not None else None
    b2["pm"] = b["pm"][shuf] if b["pm"] is not None else None
    ce_shuf = float(F.cross_entropy(run(b2).reshape(-1, logits_c.shape[-1]),
                                    b["target"][:, 1:].reshape(-1), ignore_index=pad))

    print(f"\n=== {n} mau val ===")
    print(f"  CE co dieu kien        : {ce_c:.5f}")
    print(f"  CE vo dieu kien        : {ce_u:.5f}   (delta {ce_u - ce_c:+.5f})")
    print(f"  CE khi xao tron dinh   : {ce_shuf:.5f}   (delta {ce_shuf - ce_c:+.5f})")
    print(f"  |logits_c - logits_u|  : trung binh {gap_mean:.5f}  cao nhat {gap_max:.3f}")
    print(f"  L1 token dau cung mau  : {first_l1:.5f}")
    print(f"  L1 token dau khac mau  : {cross_l1:.5f}")
    print()
    ok_gap = gap_mean >= GATE_LOGIT_GAP
    ok_l1 = first_l1 >= GATE_FIRST_L1
    print(f"  cong logit gap >= {GATE_LOGIT_GAP}: {'DAT' if ok_gap else 'KHONG DAT'}")
    print(f"  cong L1 cung mau >= {GATE_FIRST_L1}: {'DAT' if ok_l1 else 'KHONG DAT'}")
    if not ok_gap:
        print("  => CFG khong co gi de khuech dai. Dung lai, dung train tiep.")


if __name__ == "__main__":
    main()
