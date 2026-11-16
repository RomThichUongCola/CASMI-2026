"""Cong parent-oracle: neu dua DUNG cau truc me, kenh chep co bat sang khong?

Vi sao co script nay
--------------------
Copy/edit decoder da do duoc mot dieu: bo han parent lam CE tang +0,107, nhung XAO parent chi
lam tang +0,0097. Nghia la kenh chep dung parent cho HINH DANG SMILES, khong dung cho DANH
TINH phan tu. Cau hoi con lai la: do la loi cua CO CHE chep, hay loi cua TRUY HOI?

Script nay tach hai thu do. Voi moi dong val, no tim trong gallery cau truc co Tanimoto Morgan
CAO NHAT toi dap an (khac khoa) — cau truc me TOT NHAT CO THE, thu ma mot bo truy hoi hoan hao
se tra ve. Roi so ba CE:

    CE(parent oracle)  : cau truc me tot nhat
    CE(parent xao)     : parent cua dong khac
    CE(parent rong)    : khong co parent

  - CE(oracle) tut manh so voi CE(xao)  => CO CHE tot, nut that la TRUY HOI. Huong dung: cai
    thien parent retrieval (adapter DreaMS, RRF, pool rong hon).
  - CE(oracle) ~= CE(xao)                => den parent tot nhat cung khong giup; chep khong dinh
    vi duoc phep sua, va phai doi cach bieu dien cap (parent, dap an).

Chay:
  python scripts/probe_copy_edit_parent.py --checkpoint gen_copyedit/epoch6.pt \
      --train gen_train_timstof_30k_meta.parquet --limit 12000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_gen_bf16 import (  # noqa: E402
    DEFAULT_PEAK_TOKENS,
    N_BINS,
    load_dataset,
    make_targets,
    morgan_fingerprints,
    split_keys,
)
from train_copy_edit import CopyEditDecoder, joint_nll  # noqa: E402

GATE_PARENT_NATS = 0.20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gallery", type=int, default=8000)
    ap.add_argument("--rows", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(args.checkpoint, map_location=device, weights_only=False)
    c = obj["config"]

    data = load_dataset(args.train, maxlen=c["maxlen"], limit=args.limit,
                        embeddings_path=None, peak_tokens=DEFAULT_PEAK_TOKENS, fp_bits=0)
    train_keys, val_keys = split_keys(data.keys, args.seed, 0.05)
    tr_set, va_set = set(train_keys), set(val_keys)
    train_rows = np.asarray([i for i, k in enumerate(data.keys) if k in tr_set])
    val_rows = np.asarray([i for i, k in enumerate(data.keys) if k in va_set])[: args.rows]

    rng = np.random.default_rng(args.seed)
    gal = np.sort(rng.choice(train_rows, size=min(args.gallery, len(train_rows)), replace=False))

    frame = pd.read_parquet(args.train)
    smiles = frame["smiles"].astype(str).tolist()
    if len(smiles) < len(data.keys):
        smiles = smiles + ["C"] * (len(data.keys) - len(smiles))

    # Tanimoto Morgan giua dap an val va gallery -> parent tot nhat co the
    fp_val = morgan_fingerprints([smiles[i] for i in val_rows]).astype(np.float32)
    fp_gal = morgan_fingerprints([smiles[i] for i in gal]).astype(np.float32)
    inter = fp_val @ fp_gal.T
    card = fp_val.sum(1, keepdims=True) + fp_gal.sum(1)[None, :]
    tani = inter / np.maximum(card - inter, 1e-9)
    best = np.argmax(tani, axis=1)

    max_parent = c["max_parent"]
    par_oracle = np.zeros((len(val_rows), max_parent), dtype=np.int64)
    for r, j in enumerate(best):
        seq = data.sequences[gal[j]]
        par_oracle[r] = (seq + [0] * max_parent)[:max_parent]
    print(f"[oracle-parent] Tanimoto trung vi toi dap an: {np.median(tani.max(1)):.3f}", flush=True)

    model = CopyEditDecoder(len(c["vocab"]), n_bins=N_BINS, d_model=c["d_model"],
                            layers=c["layers"], maxlen=c["maxlen"],
                            max_parent=max_parent).to(device)
    model.load_state_dict(obj["model"])
    model.eval()

    pad = c["vocab"]["<pad>"]
    spec = torch.as_tensor(data.spectra[val_rows], device=device)
    tgt = make_targets([data.sequences[i] for i in val_rows], pad, device)
    par_o = torch.as_tensor(par_oracle, dtype=torch.long, device=device)
    par_sh = par_o[torch.randperm(par_o.shape[0], device=device)]
    par_z = torch.zeros_like(par_o)

    with torch.inference_mode():
        ce_o = joint_nll(model(spec, par_o, tgt[:, :-1]), tgt[:, 1:], par_o, pad)
        ce_s = joint_nll(model(spec, par_sh, tgt[:, :-1]), tgt[:, 1:], par_sh, pad)
        ce_z = joint_nll(model(spec, par_z, tgt[:, :-1]), tgt[:, 1:], par_z, pad)

    gap = float(ce_s) - float(ce_o)
    gap_z = float(ce_z) - float(ce_o)
    print(f"\n=== {len(val_rows)} dong val, epoch={obj.get('epoch')} ===")
    print(f"  CE(parent oracle, Tanimoto cao nhat) : {float(ce_o):.5f}")
    print(f"  CE(parent xao)                       : {float(ce_s):.5f}  (delta {gap:+.5f})")
    print(f"  CE(khong parent)                     : {float(ce_z):.5f}  (delta {gap_z:+.5f})")
    print()
    if gap >= GATE_PARENT_NATS:
        print(f"  CONG DAT (gap {gap:+.5f}): CO CHE chep tot, nut that la TRUY HOI.")
        print("  => cai thien parent retrieval la duong dung.")
    else:
        print(f"  CONG KHONG DAT (gap {gap:+.5f} < {GATE_PARENT_NATS}): den parent tot nhat")
        print("  cung khong giup dinh vi phep sua.")
        print("  => chep khong dinh vi duoc; phai doi cach bieu dien cap (parent, dap an).")


if __name__ == "__main__":
    main()
