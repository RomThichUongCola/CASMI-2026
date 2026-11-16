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
    ap.add_argument("--cfg-sweep", default="1,1.5,2,3,5",
                    help="cac he so guidance de quet")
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
        meta_dim=config.get("meta_dim", 4),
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
        want_composition=config.get("formula_conditioning", False),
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

    def run(b, cdrop=None, pdrop=None):
        with torch.inference_mode():
            return model(
                b["spec"], b["prec"], b["target"][:, :-1],
                metadata=b["meta"], adduct_ids=b["add"], instrument_ids=b["inst"],
                peaks=b["pk"], peak_mask=b["pm"], condition_drop=cdrop, peak_drop=pdrop,
            )

    b = batch(idx)
    n = b["spec"].shape[0]
    pad = data.stoi["<pad>"]
    ones = torch.ones(n, dtype=torch.bool, device=device)
    meta_dim = config.get("meta_dim", 4)
    logits_nf = None
    if meta_dim > 4:
        # metadata = [khoi luong, CE, co_CE, phan cuc | vector thanh phan ...]
        # xoa tu cot 4 tro di => con lai dung dieu kien khoi luong, tren CUNG mot mo hinh.
        b_nf = dict(b)
        m2 = b["meta"].clone()
        m2[:, 4:] = 0.0
        b_nf["meta"] = m2
        logits_nf = run(b_nf)
    logits_c = run(b)
    logits_u = run(b, cdrop=ones)      # bo TAT CA dieu kien
    logits_p = run(b, pdrop=ones)      # chi bo DINH, giu tien chat/khoi luong

    ce_c = float(F.cross_entropy(logits_c.reshape(-1, logits_c.shape[-1]),
                                 b["target"][:, 1:].reshape(-1), ignore_index=pad))
    ce_u = float(F.cross_entropy(logits_u.reshape(-1, logits_u.shape[-1]),
                                 b["target"][:, 1:].reshape(-1), ignore_index=pad))
    gap = (logits_c - logits_u).abs()
    gap_mean = float(gap.mean())
    gap_max = float(gap.max())
    gap_pk = (logits_c - logits_p).abs()
    gap_pk_mean = float(gap_pk.mean())
    gap_pk_max = float(gap_pk.max())

    pc = torch.softmax(logits_c[:, 0], -1)
    pu = torch.softmax(logits_u[:, 0], -1)
    pp = torch.softmax(logits_p[:, 0], -1)
    first_l1 = float((pc - pu).abs().sum(-1).mean())
    first_l1_pk = float((pc - pp).abs().sum(-1).mean())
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
    ce_pk = float(F.cross_entropy(run(b, pdrop=ones).reshape(-1, logits_c.shape[-1]),
                                  b["target"][:, 1:].reshape(-1), ignore_index=pad))
    if logits_nf is not None:
        ce_nf = float(F.cross_entropy(logits_nf.reshape(-1, logits_c.shape[-1]),
                                      b["target"][:, 1:].reshape(-1), ignore_index=pad))
        print(f"  CE khong co CONG THUC  : {ce_nf:.5f}   (delta {ce_nf - ce_c:+.5f})")
    print(f"  CE chi bo dinh        : {ce_pk:.5f}   (delta {ce_pk - ce_c:+.5f})")
    print()
    print(f"  |logits_c - logits_u| (bo TAT CA)  : trung binh {gap_mean:.5f}  cao nhat {gap_max:.3f}")
    print(f"  |logits_c - logits_p| (chi bo DINH): trung binh {gap_pk_mean:.5f}  cao nhat {gap_pk_max:.3f}")
    print(f"  L1 token dau cung mau (tat ca)     : {first_l1:.5f}")
    print(f"  L1 token dau cung mau (chi dinh)   : {first_l1_pk:.5f}")
    print(f"  L1 token dau khac mau  : {cross_l1:.5f}")
    print()
    ok_gap = gap_mean >= GATE_LOGIT_GAP
    ok_l1 = first_l1 >= GATE_FIRST_L1
    share = (gap_pk_mean / gap_mean) if gap_mean > 0 else 0.0
    print()
    print(f"  phan gap do DINH dong gop: {share:.1%}")
    if gap_pk_mean < GATE_LOGIT_GAP:
        print("  => tin hieu dieu kien KHONG den tu pho, ma tu tien chat/khoi luong.")
    print(f"  cong logit gap >= {GATE_LOGIT_GAP}: {'DAT' if ok_gap else 'KHONG DAT'}")
    print(f"  cong L1 cung mau >= {GATE_FIRST_L1}: {'DAT' if ok_l1 else 'KHONG DAT'}")
    if not ok_gap:
        print("  => CFG khong co gi de khuech dai. Dung lai, dung train tiep.")
        return

    # Quet he so guidance tren CE teacher-forced: chi la phep tinh tren logits da co san,
    # khong them luot forward nao. Hai bien the:
    #   full  : lu + w*(lc - lu)  -> khuech dai toan bo dieu kien
    #   peaks : lp + w*(lc - lp)  -> chi khuech dai phan PHO, giu nguyen tien chat
    ws = [float(x) for x in str(args.cfg_sweep).split(",") if x.strip()]
    print()
    print(f"  {'w':>5} | {'CE full':>9} {'delta':>8} | {'CE peaks':>9} {'delta':>8}")
    best_full = (ce_c, 1.0)
    best_pk = (ce_c, 1.0)
    for w in ws:
        lg_f = logits_u + w * (logits_c - logits_u)
        lg_p = logits_p + w * (logits_c - logits_p)
        cf = float(F.cross_entropy(lg_f.reshape(-1, lg_f.shape[-1]),
                                   b["target"][:, 1:].reshape(-1), ignore_index=pad))
        cp = float(F.cross_entropy(lg_p.reshape(-1, lg_p.shape[-1]),
                                   b["target"][:, 1:].reshape(-1), ignore_index=pad))
        if cf < best_full[0]:
            best_full = (cf, w)
        if cp < best_pk[0]:
            best_pk = (cp, w)
        print(f"  {w:5.2f} | {cf:9.5f} {cf - ce_c:+8.5f} | {cp:9.5f} {cp - ce_c:+8.5f}")
    print()
    print(f"  tot nhat full : w={best_full[1]:.2f} CE {best_full[0]:.5f} (delta {best_full[0] - ce_c:+.5f})")
    print(f"  tot nhat peaks: w={best_pk[1]:.2f} CE {best_pk[0]:.5f} (delta {best_pk[0] - ce_c:+.5f})")
    base = min(ce_c, ce_u)
    if min(best_full[0], best_pk[0]) < base - 1e-4:
        print("  => guidance CO tac dung: CE xuong duoi ca ban tot nhat khong guidance.")
    else:
        print("  => guidance KHONG giup: khong he so nao tot hon bo dieu kien han.")


if __name__ == "__main__":
    main()
