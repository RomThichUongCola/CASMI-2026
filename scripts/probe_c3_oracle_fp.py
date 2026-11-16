"""Cổng quyết định cho Class 3: DECODER có dùng được điều kiện không?

Vì sao có script này
--------------------
Sáu can thiệp lên bộ sinh đều kết luận cùng một câu: encoder có thể mang cấu trúc (contrastive
đưa struct_loss 5,50 -> 0,10), nhưng decoder vẫn tối thiểu hoá CE của phân phối SMILES vô điều
kiện. Kết luận đó được suy ra từ một memory *gần* mang cấu trúc, không phải từ một memory mang
ĐÚNG cấu trúc. Chưa ai đo câu hỏi sạch hơn.

Script này đo nó. Huấn luyện kèm `--oracle-fp-condition` cho decoder cross-attend vào chính
dấu vân tay Morgan của cấu trúc đúng. Rồi so ba CE trên cùng một mẻ val:

    CE_oracle  : memory = fp_cond(fp dung)
    CE_zero    : memory = fp_cond(0)      -> bỏ hẳn điều kiện cấu trúc
    CE_shuffle : memory = fp_cond(fp cua phan tu khac)

Hai cách đọc:
  - CE_oracle << CE_zero  => decoder DÙNG ĐƯỢC điều kiện. Nút thắt nằm ở encoder/đường nối,
    và hướng đúng là dự đoán dấu vân tay từ phổ rồi giải mã từ nó (hai tầng, mỗi tầng đo riêng).
  - CE_oracle ~= CE_zero  => decoder không dùng được điều kiện ngay cả khi nó ĐÚNG. Mọi nỗ lực
    encoder là vô ích; phải đổi kiến trúc decoder (copy/edit decoder) mới có nghĩa.

Dùng dấu vân tay cố định chứ không dùng vector học được là có chủ ý: vector học được cho mỗi
cấu trúc một tham số riêng, nên decoder chỉ cần học thuộc bảng và thắng giả.

Chạy:
  python scripts/probe_c3_oracle_fp.py --checkpoint artifacts/gen_oracle/epoch1.pt \
      --train artifacts/gen_train_class3_250k_v2.parquet --rows 128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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

GATE_NATS = 0.20  # CE_zero - CE_oracle phai vuot muc nay moi coi la "decoder dung duoc dieu kien"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=30000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = obj["config"]
    if not config.get("oracle_fp_condition"):
        print("[oracle] checkpoint nay KHONG duoc huan luyen voi --oracle-fp-condition.")
        print("[oracle] fp_cond khong ton tai hoac chua hoc gi; so do vo nghia.")
        return

    model = make_model(
        vocab_size=len(config["vocab"]),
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
        oracle_fp_condition=True,
    ).to(device)
    model.load_state_dict(obj["model"])
    model.eval()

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

    target = make_targets([data.sequences[i] for i in idx], data.stoi["<pad>"], device)
    pad = data.stoi["<pad>"]
    fp = torch.as_tensor(data.fingerprints[idx], dtype=torch.float32, device=device)

    def run(oracle_fp):
        with torch.inference_mode():
            logits = model(
                torch.as_tensor(data.spectra[idx], device=device),
                torch.as_tensor(data.precursors[idx], device=device),
                target[:, :-1],
                metadata=torch.as_tensor(data.metadata[idx], device=device),
                adduct_ids=torch.as_tensor(data.adducts[idx], device=device),
                instrument_ids=torch.as_tensor(data.instruments[idx], device=device),
                peaks=torch.as_tensor(data.peaks[idx], device=device) if data.peaks is not None else None,
                peak_mask=torch.as_tensor(data.peak_mask[idx], device=device) if data.peak_mask is not None else None,
                oracle_fp=oracle_fp,
            )
        return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                     target[:, 1:].reshape(-1), ignore_index=pad))

    ce_oracle = run(fp)
    ce_zero = run(torch.zeros_like(fp))
    ce_shuffle = run(fp[torch.randperm(fp.shape[0], device=device)])
    ce_none = run(None)  # memory pho binh thuong

    print(f"\n=== {len(idx)} mau val, checkpoint epoch={obj.get('epoch')} ===")
    print(f"  CE_oracle  (dau van tay DUNG) : {ce_oracle:.5f}")
    print(f"  CE_zero    (bo dieu kien)     : {ce_zero:.5f}   (delta {ce_zero - ce_oracle:+.5f})")
    print(f"  CE_shuffle (fp cua mau khac)  : {ce_shuffle:.5f}   (delta {ce_shuffle - ce_oracle:+.5f})")
    print(f"  CE_memory_pho (binh thuong)   : {ce_none:.5f}")
    gap = ce_zero - ce_oracle
    print()
    if gap >= GATE_NATS:
        print(f"  CONG DAT (gap {gap:+.5f} >= {GATE_NATS}): decoder DUNG DUOC dieu kien cau truc.")
        print("  => nut that la duong encoder -> decoder, khong phai kien truc decoder.")
        print("  => huong dung: du doan dau van tay tu pho, roi giai ma tu dau van tay do.")
    else:
        print(f"  CONG KHONG DAT (gap {gap:+.5f} < {GATE_NATS}): decoder khong dung duoc dieu kien")
        print("  ngay ca khi dieu kien DUNG. Encoder tot hon khong cuu duoc.")
        print("  => phai doi kien truc decoder (copy/edit decoder tren cau truc truy hoi).")


if __name__ == "__main__":
    main()
