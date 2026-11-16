"""Copy/edit decoder: bat buoc phai dung cau truc truy hoi.

Vi sao co script nay
--------------------
Cong oracle (scripts/probe_c3_oracle_fp.py) da do: decoder hien tai KHONG dung dieu kien cau
truc ngay ca khi duoc dua dau van tay cua CHINH phan tu dung (gap -0,0007 sau 3 epoch, -0,0202
sau 12 epoch, trong khi cong la 0,20 nats). Nen moi no luc tren encoder la vo ich.

Tu do chi con mot duong: lam cho su phu thuoc vao cau truc thanh DUNG CAU TRUC chu khong phai
thu hoc duoc. Script nay xay no.

Co che
------
Voi mot cau truc TRUY HOI duoc (parent, chon bang cosine pho), moi buoc giai ma phat ra mot phan
phoi tren hop cua hai khong gian:

    [ V token sinh moi  |  Lp vi tri trong parent de CHEP ]

Tuong ung voi tung token dich, loss la -log(tong xac suat tren moi duong dan den token do):
mot duong sinh, va moi vi tri trong parent mang dung token ay. Day la co che pointer-generator
chuan. Cau truc nam trong KHONG GIAN DAU RA, nen decoder khong the bo qua no ma van toi uu hoa
duoc CE — khac han cross-attention vao mot memory ma no duoc tu do phot lo.

Cong co che (dat TRUOC khi tin bat ky con so chat luong nao)
------------------------------------------------------------
Xao parent giua cac dong roi do lai CE. Voi mot bo sinh thuc su dua vao parent, CE phai tang
RAT MANH. Neu CE xao parent ~= CE parent dung thi co che chep khong hoat dong va moi con so
recall sau do la vo nghia.

Chay:
  python scripts/train_copy_edit.py --train gen_train_timstof_30k_meta.parquet \
      --out gen_copyedit --epochs 6 --batch-size 64 --amp bf16
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_gen_bf16 import (  # noqa: E402
    DEFAULT_PEAK_TOKENS,
    N_BINS,
    load_dataset,
    make_targets,
    split_keys,
)

GATE_PARENT_NATS = 0.20  # CE(parent xao) - CE(parent dung) phai vuot muc nay


class CopyEditDecoder(nn.Module):
    """Encoder pho + encoder parent + decoder co dau chep.

    Dau ra o moi buoc la mot phan phoi tren `vocab_size + max_parent` muc: `vocab_size` muc
    dau la token sinh moi, phan con lai la vi tri trong parent de chep.
    """

    def __init__(self, vocab_size, n_bins=N_BINS, d_model=256, layers=3,
                 heads=4, maxlen=96, max_parent=96, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_parent = max_parent
        self.vocab_size = vocab_size
        self.spec = nn.Sequential(
            nn.Linear(n_bins, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(maxlen + max_parent + 2, d_model)
        self.parent_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout,
                                       batch_first=True, norm_first=True),
            num_layers=2,
        )
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, heads, 4 * d_model, dropout,
                                       batch_first=True, norm_first=True),
            num_layers=layers,
        )
        self.gen = nn.Linear(d_model, vocab_size)
        # diem chep: tich vo huong giua hidden cua decoder va bieu dien tung vi tri parent
        self.copy_q = nn.Linear(d_model, d_model, bias=False)

    def forward(self, spectrum, parent, target):
        """spectrum [B,n_bins], parent [B,Lp], target [B,T] -> logits [B,T,V+Lp]."""
        b, lp = parent.shape
        memory = self.spec(spectrum)[:, None, :]
        p_tok = self.tok(parent) + self.pos(torch.arange(lp, device=parent.device))[None]
        p_hidden = self.parent_enc(p_tok)
        # decoder thay CA HAI: memory pho (1 vi tri) va parent (Lp vi tri)
        mem = torch.cat([memory, p_hidden], dim=1)
        tgt = self.tok(target) + self.pos(
            torch.arange(target.shape[1], device=target.device))[None]
        causal = torch.triu(
            torch.ones(target.shape[1], target.shape[1], device=target.device, dtype=torch.bool), 1)
        hid = self.dec(tgt, mem, tgt_mask=causal)
        gen_logits = self.gen(hid)                          # [B,T,V]
        copy_logits = self.copy_q(hid) @ p_hidden.transpose(1, 2)  # [B,T,Lp]
        return torch.cat([gen_logits, copy_logits], dim=-1)


def joint_nll(logits, target, parent, pad_id):
    """-log tong xac suat tren moi duong dan (sinh moi hoac chep tu parent) den token dich."""
    logp = F.log_softmax(logits, dim=-1)
    vocab = logits.shape[-1] - parent.shape[1]
    emit = F.one_hot(target, vocab).bool()                       # [B,T,V]
    chep = target.unsqueeze(-1) == parent.unsqueeze(1)           # [B,T,Lp]
    mask = torch.cat([emit, chep], dim=-1)
    mass = torch.logsumexp(logp.masked_fill(~mask, float("-inf")), dim=-1)
    keep = target != pad_id
    return -(mass * keep).sum() / keep.sum().clamp(min=1)


def build_parents(seqs, keys, train_rows, gallery_rows, spectra, max_parent, chunk=256):
    """Parent = hang xom cosine cua pho binned, khac khoa, lay trong gallery.

    Dung chinh pho binned lam khong gian truy hoi de khong phu thuoc mot embedding ngoai; day la
    tin hieu truy hoi that (cung ho cosine voi retrieval.py), khong phai mot oracle.
    """
    gal = np.asarray(gallery_rows)
    mat = spectra[train_rows]
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    gmat = spectra[gal]
    gmat = gmat / np.maximum(np.linalg.norm(gmat, axis=1, keepdims=True), 1e-9)
    train_keys = [keys[i] for i in train_rows]
    gal_keys = [keys[i] for i in gal]
    out = np.zeros((len(train_rows), max_parent), dtype=np.int64)
    for s in range(0, len(train_rows), chunk):
        e = min(s + chunk, len(train_rows))
        sim = mat[s:e] @ gmat.T
        for r in range(e - s):
            order = np.argsort(-sim[r])
            picked = []
            for j in order:
                if gal_keys[j] == train_keys[s + r]:
                    continue          # khong duoc chep tu chinh phan tu do
                picked.append(gal[j])
                if len(picked) >= max_parent:
                    break
            seq = seqs[picked[0]] if picked else [0]
            out[s + r] = (seq + [0] * max_parent)[:max_parent]
    return torch.as_tensor(out, dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--maxlen", type=int, default=96)
    ap.add_argument("--max-parent", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    data = load_dataset(args.train, maxlen=args.maxlen, limit=args.limit,
                        embeddings_path=None, peak_tokens=DEFAULT_PEAK_TOKENS, fp_bits=0)
    print(f"[cp] {len(data.keys)} dong, vocab {len(data.stoi)}", flush=True)
    train_keys, val_keys = split_keys(data.keys, args.seed, args.val_fraction)
    tr_set, va_set = set(train_keys), set(val_keys)
    train_rows = np.asarray([i for i, k in enumerate(data.keys) if k in tr_set])
    val_rows = np.asarray([i for i, k in enumerate(data.keys) if k in va_set])
    print(f"[cp] train {len(train_rows)} val {len(val_rows)}", flush=True)

    # Thu vien truy hoi lay mau de tinh cosine kha thi tren CPU; van la hang xom pho that.
    rng = np.random.default_rng(args.seed)
    gal = np.sort(rng.choice(train_rows, size=min(8000, len(train_rows)), replace=False))
    print("[cp] dang dung thu vien truy hoi " + str(len(gal)) + " dong", flush=True)
    parents_tr = build_parents(data.sequences, data.keys, train_rows,
                               gal, data.spectra, args.max_parent).to(device)
    parents_va = build_parents(data.sequences, data.keys, val_rows,
                               gal, data.spectra, args.max_parent).to(device)

    model = CopyEditDecoder(len(data.stoi), n_bins=N_BINS, d_model=args.d_model,
                            layers=args.layers, maxlen=args.maxlen,
                            max_parent=args.max_parent).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else None
    pad = data.stoi["<pad>"]
    args.out.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.default_rng(args.seed + epoch).permutation(len(train_rows))
        run = 0.0
        for s in range(0, len(perm), args.batch_size):
            idx = train_rows[perm[s:s + args.batch_size]]
            if len(idx) < 2:
                continue
            spec = torch.as_tensor(data.spectra[idx], device=device)
            par = parents_tr[np.searchsorted(train_rows, idx)]
            tgt = make_targets([data.sequences[i] for i in idx], pad, device)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(spec, par, tgt[:, :-1])
                loss = joint_nll(logits.float(), tgt[:, 1:], par, pad)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += float(loss)
            if s % (args.batch_size * 50) == 0:
                print(f"[train] epoch={epoch} step={s} loss={float(loss):.4f}", flush=True)
        # ---- cong co che: xao parent ----
        model.eval()
        with torch.inference_mode():
            idx = val_rows[: min(256, len(val_rows))]
            spec = torch.as_tensor(data.spectra[idx], device=device)
            tgt = make_targets([data.sequences[i] for i in idx], pad, device)
            par = parents_va[np.searchsorted(val_rows, idx)]
            par_sh = par[torch.randperm(par.shape[0], device=device)]
            par_z = torch.zeros_like(par)
            amp_ok = amp_dtype is not None
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_ok):
                ce_ok = joint_nll(model(spec, par, tgt[:, :-1]).float(), tgt[:, 1:], par, pad)
                ce_sh = joint_nll(model(spec, par_sh, tgt[:, :-1]).float(), tgt[:, 1:], par_sh, pad)
                ce_z = joint_nll(model(spec, par_z, tgt[:, :-1]).float(), tgt[:, 1:], par_z, pad)
        gap = float(ce_sh) - float(ce_ok)
        print(f"[epoch {epoch}] train={run / max(1, math.ceil(len(perm) / args.batch_size)):.4f} "
              f"| CE parent dung={float(ce_ok):.4f} xao={float(ce_sh):.4f} trong={float(ce_z):.4f} "
              f"| delta={gap:+.4f} {'DAT' if gap >= GATE_PARENT_NATS else 'KHONG DAT'}", flush=True)
        torch.save({"model": model.state_dict(),
                    "config": dict(vocab=data.stoi, d_model=args.d_model, layers=args.layers,
                                   maxlen=args.maxlen, max_parent=args.max_parent,
                                   n_bins=N_BINS),
                    "epoch": epoch, "ce_ok": float(ce_ok), "ce_shuffled": float(ce_sh),
                    "parent_gap": gap},
                   args.out / f"epoch{epoch}.pt")
    print(json.dumps({"out": str(args.out), "epochs": args.epochs}))


if __name__ == "__main__":
    main()
