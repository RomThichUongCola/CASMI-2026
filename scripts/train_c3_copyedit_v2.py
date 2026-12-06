"""Train CopyEdit-v2: Neural Conditional Analog-Edit Generator for Class 3
  Input:  (Nearest Analog SMILES, Exact ΔMass = M_target - M_analog, M_target, Adduct, Inst, Top-64 MS2 Peaks)
  Output: Target SMILES via Pointer-Generator Copy Head [V_vocab | L_parent]

Fixes ALL past Class-3 generator pitfalls documented in .trail/learnings/:
  1) Multi-token MS2 Peak Encoder (64 peak tokens + 4 condition tokens -> memory length 68, NOT 1!)
  2) Pointer-Generator Copy Head so parent scaffold is structurally in the output space
  3) Exact ΔMass & M_target conditioning so the model learns arbitrary multi-atom R-group swaps
  4) Pre-registered Mechanism Gates logged every epoch:
       - Gate 1: CE(shuffled_parent) - CE(true_parent) > 0.20 nats
       - Gate 2: CE(shuffled_spec)   - CE(true_spec)   > 0.10 nats
       - Gate 3: Parallel sampling (N=64) exact-mass validity & Recall on the 37 MISSED pure de-novo C3 mols!
  5) Fast 8-epoch schedule (~30-40 min on RTX 3060, 0% leak on Clean-Val!)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/workspace/c2c3_dev/runtime")
from casmi.mol2spec import map_adduct_id, map_inst_id

# SMILES atom-level regex tokenizer (standard Schwaller/MolTransformer regex)
SMI_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
MAX_LEN = 112
N_PEAKS = 64


def tokenize_smiles(smi: str) -> list[str]:
    return SMI_REGEX.findall(smi)


class SmilesVocab:
    def __init__(self, tokens: list[str] | None = None):
        self.itos = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
        if tokens:
            for t in tokens:
                if t not in self.itos:
                    self.itos.append(t)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, smi: str, max_len: int = MAX_LEN, add_bos_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(t, UNK_ID) for t in tokenize_smiles(smi)]
        if add_bos_eos:
            ids = [BOS_ID] + ids[: max_len - 2] + [EOS_ID]
        else:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID):
                continue
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)

    def __len__(self) -> int:
        return len(self.itos)


class CopyEditV2(nn.Module):
    """Multi-Peak MS2 + Exact ΔMass + Parent Analog Pointer-Generator Transformer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 320,
        n_heads: int = 8,
        n_peak_layers: int = 3,
        n_parent_layers: int = 3,
        n_dec_layers: int = 4,
        max_len: int = MAX_LEN,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len

        # Condition tokens: [adduct+inst+ce, M_target+ΔMass] -> 4 rich memory tokens
        self.adduct_emb = nn.Embedding(16, 32)
        self.inst_emb = nn.Embedding(4, 16)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 8, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 4),
        )

        # Top-64 MS2 Peak Encoder (memory length 64!)
        self.peak_in = nn.Sequential(
            nn.Linear(6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.peak_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, n_heads, d_model * 4, dropout, activation="gelu", batch_first=True, norm_first=True
            ),
            num_layers=n_peak_layers,
        )

        # Parent Analog SMILES Encoder
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len + 4, d_model)
        self.parent_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, n_heads, d_model * 4, dropout, activation="gelu", batch_first=True, norm_first=True
            ),
            num_layers=n_parent_layers,
        )

        # Autoregressive Decoder cross-attending to [4 cond | 64 MS2 peaks | L_parent]
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model, n_heads, d_model * 4, dropout, activation="gelu", batch_first=True, norm_first=True
            ),
            num_layers=n_dec_layers,
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.gen_head = nn.Linear(d_model, vocab_size)
        self.copy_q = nn.Linear(d_model, d_model, bias=False)
        self.copy_k = nn.Linear(d_model, d_model, bias=False)
        self.copy_gate = nn.Linear(d_model, 1)

    def encode_memory(
        self,
        peaks: torch.Tensor,          # (B, 64, 6)
        peak_pad: torch.Tensor,       # (B, 64) bool True=pad
        parent_ids: torch.Tensor,     # (B, Lp)
        adduct_id: torch.Tensor,      # (B,)
        inst_id: torch.Tensor,        # (B,)
        ce_ev: torch.Tensor,          # (B,)
        m_target: torch.Tensor,       # (B,)
        delta_mass: torch.Tensor,     # (B,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Lp = parent_ids.shape
        dev = peaks.device

        # Exact mass & ΔMass continuous features (multiple scales so +-14.0157 / +-2.0157 are crystal clear!)
        dm = delta_mass.float()
        mt = m_target.float()
        cont = torch.stack([
            ce_ev.float() / 100.0,
            mt / 1000.0,
            torch.log1p(mt.clamp(min=0.0)) / 7.0,
            dm / 100.0,
            torch.tanh(dm / 20.0),
            torch.sin(dm * 0.5),
            torch.cos(dm * 0.5),
            (dm.abs() < 0.02).float(),
        ], dim=-1)
        c_vec = torch.cat([self.adduct_emb(adduct_id), self.inst_emb(inst_id), cont], dim=-1)
        c_toks = self.cond_mlp(c_vec).view(B, 4, self.d_model)  # (B, 4, D)
        c_pad = torch.zeros((B, 4), dtype=torch.bool, device=dev)

        # MS2 Peak Encoder
        pk_h = self.peak_in(peaks.float())
        # Ensure at least 1 peak is unmasked to avoid NaN in TransformerEncoder
        all_pad = peak_pad.all(dim=-1)
        pk_pad_safe = peak_pad.clone()
        if all_pad.any():
            pk_pad_safe[all_pad, 0] = False
        pk_h = self.peak_enc(pk_h, src_key_padding_mask=pk_pad_safe)  # (B, 64, D)

        # Parent Analog Encoder
        p_pos = torch.arange(Lp, device=dev).unsqueeze(0)
        p_pad = parent_ids == PAD_ID
        p_pad_safe = p_pad.clone()
        p_all = p_pad.all(dim=-1)
        if p_all.any():
            p_pad_safe[p_all, 0] = False
        p_h = self.parent_enc(self.tok_emb(parent_ids) + self.pos_emb(p_pos), src_key_padding_mask=p_pad_safe)

        mem = torch.cat([c_toks, pk_h, p_h], dim=1)                    # (B, 68 + Lp, D)
        mem_pad = torch.cat([c_pad, pk_pad_safe, p_pad_safe], dim=1)   # (B, 68 + Lp)
        return mem, mem_pad, p_h, p_pad

    def decode_step(
        self,
        dec_in: torch.Tensor,         # (B, T)
        mem: torch.Tensor,
        mem_pad: torch.Tensor,
        p_h: torch.Tensor,
        p_pad: torch.Tensor,
        parent_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Returns log-probabilities over vocab_size (combining gen + pointer-copy probabilities!)."""
        B, T = dec_in.shape
        dev = dec_in.device
        pos = torch.arange(T, device=dev).unsqueeze(0)
        tgt_emb = self.tok_emb(dec_in) + self.pos_emb(pos)
        causal = nn.Transformer.generate_square_subsequent_mask(T, device=dev, dtype=torch.bool)
        dec_pad = dec_in == PAD_ID
        h = self.dec(tgt_emb, mem, tgt_mask=causal, tgt_key_padding_mask=dec_pad, memory_key_padding_mask=mem_pad)
        h = self.final_norm(h)

        # Pointer-Generator distribution: p_final = p_gen * P_vocab + (1 - p_gen) * P_copy_scatter
        p_gen = torch.sigmoid(self.copy_gate(h).float())  # (B, T, 1)
        gen_probs = F.softmax(self.gen_head(h).float(), dim=-1)  # (B, T, V)

        q = self.copy_q(h).float()   # (B, T, D)
        k = self.copy_k(p_h).float() # (B, Lp, D)
        attn_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_model)  # (B, T, Lp)
        attn_logits = attn_logits.masked_fill(p_pad.unsqueeze(1), -1e4)
        copy_attn = F.softmax(attn_logits, dim=-1)  # (B, T, Lp)

        # Scatter copy_attn into vocab space
        copy_probs = torch.zeros_like(gen_probs)
        idx = parent_ids.unsqueeze(1).expand(B, T, -1)
        copy_probs.scatter_add_(dim=-1, index=idx, src=copy_attn)

        final_probs = (p_gen * gen_probs + (1.0 - p_gen) * copy_probs).clamp(min=1e-7)
        return torch.log(final_probs)


def _featurize_peaks(mzs: np.ndarray, ints: np.ndarray, pmz: float) -> tuple[np.ndarray, np.ndarray]:
    pk = np.zeros((N_PEAKS, 6), dtype=np.float16)
    pad = np.ones((N_PEAKS,), dtype=bool)
    if mzs is None or ints is None or len(mzs) == 0:
        return pk, pad
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 40.0) & (mzs <= pmz + 2.0)
    mzs, ints = mzs[ok], ints[ok]
    if len(mzs) == 0:
        return pk, pad
    ints = ints / max(float(ints.max()), 1e-8)
    order = np.argsort(-ints)[:N_PEAKS]
    mzs, ints = mzs[order], ints[order]
    n = len(mzs)
    nl = np.clip(pmz - mzs, 0.0, 1500.0)
    pk[:n, 0] = mzs / 1000.0
    pk[:n, 1] = np.log1p(mzs) / 7.0
    pk[:n, 2] = np.sqrt(ints)
    pk[:n, 3] = np.log1p(ints * 100.0) / 5.0
    pk[:n, 4] = nl / 1000.0
    pk[:n, 5] = mzs / max(pmz, 1.0)
    pad[:n] = False
    return pk, pad


def _fp_chunk(smis: list[str]):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0, None))
        else:
            can = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
            if not can or "." in can or len(tokenize_smiles(can)) > MAX_LEN - 2:
                out.append((None, 0.0, None))
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append((arr, float(Descriptors.ExactMolWt(m)), can))
    return out


def build_analog_edit_dataset(
    train_parquet: str,
    exclude_keys: set[str],
    max_mols: int = 120000,
    k_analogs: int = 2,
    n_workers: int = 12,
    seed: int = 42,
):
    t0 = time.time()
    print("[copyedit-v2] Scanning train.parquet for unique Pos+Neg molecules (0% leak)...", flush=True)
    meta = pq.read_table(
        train_parquet,
        columns=["inchikey14", "normalized_smiles", "ionization_mode", "instrument_type", "num_peaks"],
    ).to_pandas()
    meta["row_idx"] = np.arange(len(meta), dtype=np.int64)
    meta["ik14"] = meta["inchikey14"].astype(str).str[:14]
    valid = (~meta["ik14"].isin(exclude_keys)) & (meta["num_peaks"].fillna(0) >= 4) & meta["normalized_smiles"].notna()
    meta = meta[valid].copy()
    # Prefer timsTOF spectra when picking 1 representative spectrum per molecule!
    meta["is_tims"] = meta["instrument_type"].astype(str).str.lower().str.contains("timstof").astype(np.int8)
    meta = meta.sort_values(["is_tims", "num_peaks"], ascending=[False, False]).drop_duplicates("ik14")
    if len(meta) > max_mols:
        meta = meta.sample(n=max_mols, random_state=seed)
    meta = meta.reset_index(drop=True)
    print(f"[copyedit-v2] Selected {len(meta):,} unique molecules (timsTOF={int(meta['is_tims'].sum()):,})", flush=True)

    # Compute canonical SMILES + Morgan 1024 FP + exact mass in parallel
    smis = meta["normalized_smiles"].astype(str).tolist()
    ch = max(1, len(smis) // (n_workers * 4))
    chunks = [smis[i : i + ch] for i in range(0, len(smis), ch)]
    keep_rows, fps_l, mass_l, can_l, ik_l = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        idx = 0
        for res in ex.map(_fp_chunk, chunks):
            for arr, m, can in res:
                if arr is not None and 80.0 <= m <= 1000.0:
                    keep_rows.append(int(meta["row_idx"].iloc[idx]))
                    fps_l.append(arr)
                    mass_l.append(m)
                    can_l.append(can)
                    ik_l.append(str(meta["ik14"].iloc[idx]))
                idx += 1

    N = len(keep_rows)
    fp_mat = np.stack(fps_l, axis=0).astype(np.float32)  # (N, 1024)
    fp_pop = fp_mat.sum(axis=1)
    masses = np.array(mass_l, dtype=np.float32)
    print(f"[copyedit-v2] Featurized {N:,} valid canonical mols in {time.time()-t0:.1f}s. Finding nearest analogs on GPU...", flush=True)

    # Find Top-k_analogs nearest neighbors (0.45 <= Tanimoto <= 0.94, self excluded!) on GPU in <15s!
    dev = torch.device("cuda")
    fp_gpu = torch.from_numpy(fp_mat).to(dev, dtype=torch.float16)  # ~220 MB VRAM!
    pop_gpu = torch.from_numpy(fp_pop).to(dev, dtype=torch.float32)
    nbr_idx = np.full((N, k_analogs), -1, dtype=np.int32)
    nbr_tan = np.zeros((N, k_analogs), dtype=np.float32)
    blk = 1024
    with torch.no_grad():
        for s in range(0, N, blk):
            e = min(N, s + blk)
            q = fp_gpu[s:e]  # (b, 1024)
            qp = pop_gpu[s:e]
            inter = torch.matmul(q, fp_gpu.T).float()  # (b, N)
            tan = inter / (qp[:, None] + pop_gpu[None, :] - inter).clamp(min=1.0)
            # Exclude self and near-duplicates (>0.95)
            ar = torch.arange(s, e, device=dev)
            tan[torch.arange(e - s, device=dev), ar] = -1.0
            tan = torch.where(tan > 0.95, torch.full_like(tan, -1.0), tan)
            vals, inds = torch.topk(tan, k=k_analogs, dim=-1)
            nbr_tan[s:e] = vals.cpu().numpy()
            nbr_idx[s:e] = inds.cpu().numpy()
    del fp_gpu, pop_gpu
    torch.cuda.empty_cache()

    # Load actual MS2 spectra for keep_rows from train.parquet
    pick_map = {ridx: local_i for local_i, ridx in enumerate(keep_rows)}
    peaks_arr = np.zeros((N, N_PEAKS, 6), dtype=np.float16)
    ppad_arr = np.ones((N, N_PEAKS), dtype=bool)
    add_arr = np.zeros(N, dtype=np.int64)
    inst_arr = np.zeros(N, dtype=np.int64)
    ce_arr = np.full(N, 25.0, dtype=np.float32)

    pf = pq.ParquetFile(train_parquet)
    cols = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type", "collision_energy_ev"]
    grow = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        loc_rows = [i - grow for i in range(grow, grow + n_rg) if i in pick_map]
        if loc_rows:
            df = pf.read_row_group(rg, columns=cols).to_pandas().iloc[loc_rows]
            for li, r in zip(loc_rows, df.itertuples(index=False)):
                mi = pick_map[grow + li]
                pmz = float(r.precursor_mz)
                pk, pd_m = _featurize_peaks(r.ms2_mzs, r.ms2_normalized_intensities, pmz)
                peaks_arr[mi] = pk
                ppad_arr[mi] = pd_m
                add_arr[mi] = map_adduct_id(str(r.adduct))
                inst_arr[mi] = map_inst_id(str(r.instrument_type))
                ce = r.collision_energy_ev
                ce_v = 25.0 if ce is None or (isinstance(ce, (list, np.ndarray)) and len(ce) == 0) else float(np.nanmean(ce))
                ce_arr[mi] = ce_v if np.isfinite(ce_v) else 25.0
        grow += n_rg

    # Build vocab from all canonical SMILES
    tok_counts: dict[str, int] = {}
    for s in can_l:
        for t in tokenize_smiles(s):
            tok_counts[t] = tok_counts.get(t, 0) + 1
    vocab_toks = [t for t, c in sorted(tok_counts.items(), key=lambda x: -x[1]) if c >= 10]
    vocab = SmilesVocab(vocab_toks)
    print(f"[copyedit-v2] Vocab size={len(vocab)} | Loaded {N:,} spectra in {time.time()-t0:.1f}s", flush=True)

    # Encode all SMILES once
    enc_toks = np.full((N, MAX_LEN), PAD_ID, dtype=np.int16)
    for i, s in enumerate(can_l):
        ids = vocab.encode(s, max_len=MAX_LEN, add_bos_eos=True)
        enc_toks[i, : len(ids)] = ids

    # Build molecule-disjoint train/val split (val = 3% of mols; val analogs ONLY from train mols!)
    rng = np.random.default_rng(42)
    val_mask = np.zeros(N, dtype=bool)
    val_mask[rng.choice(N, size=max(200, int(0.03 * N)), replace=False)] = True

    tr_pairs, va_pairs = [], []
    for i in range(N):
        for k in range(k_analogs):
            j = int(nbr_idx[i, k])
            t_sim = float(nbr_tan[i, k])
            if j < 0 or t_sim < 0.45:
                continue
            if val_mask[i]:
                if not val_mask[j]:  # strict molecule-disjoint: val target only sees train analog
                    va_pairs.append((i, j))
            else:
                if not val_mask[j]:
                    tr_pairs.append((i, j))

    tr_pairs = np.array(tr_pairs, dtype=np.int32)
    va_pairs = np.array(va_pairs, dtype=np.int32)
    print(f"[copyedit-v2] Pairs (Tan 0.45-0.95): train={len(tr_pairs):,}, val={len(va_pairs):,}", flush=True)

    bank = {
        "peaks": torch.from_numpy(peaks_arr),
        "ppad": torch.from_numpy(ppad_arr),
        "add": torch.from_numpy(add_arr),
        "inst": torch.from_numpy(inst_arr),
        "ce": torch.from_numpy(ce_arr),
        "mass": torch.from_numpy(masses),
        "toks": torch.from_numpy(enc_toks),
        "can_smis": can_l,
        "iks": ik_l,
        "fp_mat": fp_mat,
        "fp_pop": fp_pop,
    }
    return vocab, bank, tr_pairs, va_pairs


@torch.inference_mode()
def sample_parallel(
    model: CopyEditV2,
    vocab: SmilesVocab,
    peaks: torch.Tensor,
    ppad: torch.Tensor,
    parent_ids: torch.Tensor,
    add: torch.Tensor,
    inst: torch.Tensor,
    ce: torch.Tensor,
    m_target: torch.Tensor,
    delta_mass: torch.Tensor,
    n_samples: int = 32,
    temperature: float = 0.85,
    max_steps: int = 96,
) -> list[str]:
    """Sample n_samples SMILES in parallel (1 forward pass per decoding step!)."""
    dev = peaks.device
    # Repeat batch size 1 -> n_samples
    pk = peaks.expand(n_samples, -1, -1)
    pp = ppad.expand(n_samples, -1)
    par = parent_ids.expand(n_samples, -1)
    ad = add.expand(n_samples)
    ins = inst.expand(n_samples)
    ce_t = ce.expand(n_samples)
    mt = m_target.expand(n_samples)
    dm = delta_mass.expand(n_samples)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        mem, mem_pad, p_h, p_pad = model.encode_memory(pk, pp, par, ad, ins, ce_t, mt, dm)

    seq = torch.full((n_samples, 1), BOS_ID, dtype=torch.long, device=dev)
    finished = torch.zeros(n_samples, dtype=torch.bool, device=dev)
    for _ in range(max_steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            log_p = model.decode_step(seq, mem, mem_pad, p_h, p_pad, par)[:, -1, :]  # (N, V)
        probs = F.softmax(log_p / temperature, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
        seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
        finished = finished | (nxt == EOS_ID)
        if finished.all():
            break

    return [vocab.decode(row.tolist()) for row in seq.cpu()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", default="/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra/train.parquet")
    ap.add_argument("--out-dir", default="/workspace/c2c3_dev/ckpts/c3_copyedit_v2")
    ap.add_argument("--max-mols", type=int, default=120000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n-workers", type=int, default=12)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")

    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    ex_keys = set(gt["inchikey14"].astype(str).str[:14])
    print(f"[copyedit-v2] Excluded {len(ex_keys)} clean-val keys (0% leak!)", flush=True)

    vocab, bank, tr_pairs, va_pairs = build_analog_edit_dataset(
        args.train_parquet, ex_keys, max_mols=args.max_mols, k_analogs=2, n_workers=args.n_workers
    )

    model_kwargs = dict(
        vocab_size=len(vocab), d_model=320, n_heads=8, n_peak_layers=3, n_parent_layers=3, n_dec_layers=4, max_len=MAX_LEN, dropout=0.12
    )
    net = CopyEditV2(**model_kwargs).to(dev)
    print(f"[copyedit-v2] CopyEditV2 params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)

    B = args.batch_size
    steps_per_ep = max(1, len(tr_pairs) // B)
    total_steps = args.epochs * steps_per_ep
    warmup = min(500, max(50, steps_per_ep // 2))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2, fused=True)

    def _lr_lam(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)

    def fetch(pair_batch: np.ndarray, shuffle_parent: bool = False, shuffle_spec: bool = False):
        ti = torch.from_numpy(pair_batch[:, 0]).long()
        pi = torch.from_numpy(pair_batch[:, 1]).long()
        si = ti[torch.randperm(len(ti))] if shuffle_spec else ti
        if shuffle_parent:
            pi = pi[torch.randperm(len(pi))]
        peaks = bank["peaks"][si].to(dev, non_blocking=True)
        ppad = bank["ppad"][si].to(dev, non_blocking=True)
        add = bank["add"][si].to(dev, non_blocking=True)
        inst = bank["inst"][si].to(dev, non_blocking=True)
        ce = bank["ce"][si].to(dev, non_blocking=True)
        m_tgt = bank["mass"][ti].to(dev, non_blocking=True)
        dm = (bank["mass"][ti] - bank["mass"][pi]).to(dev, non_blocking=True)
        par_toks = bank["toks"][pi].long().to(dev, non_blocking=True)
        tgt_toks = bank["toks"][ti].long().to(dev, non_blocking=True)
        return peaks, ppad, par_toks, tgt_toks, add, inst, ce, m_tgt, dm

    @torch.inference_mode()
    def eval_gates(model, n_eval: int = 2048):
        model.eval()
        sub = va_pairs[: min(n_eval, len(va_pairs))]

        def _ce(shuf_p: bool, shuf_s: bool) -> float:
            tot_loss, tot_tok = 0.0, 0
            for s in range(0, len(sub), B):
                pk, pp, par, tgt, ad, ins, ce_t, mt, dm = fetch(sub[s : s + B], shuf_p, shuf_s)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mem, mem_pad, p_h, p_pad = model.encode_memory(pk, pp, par, ad, ins, ce_t, mt, dm)
                    log_p = model.decode_step(tgt[:, :-1], mem, mem_pad, p_h, p_pad, par)
                y = tgt[:, 1:]
                loss_sum = F.nll_loss(log_p.reshape(-1, len(vocab)), y.reshape(-1), ignore_index=PAD_ID, reduction="sum")
                tot_loss += float(loss_sum.item())
                tot_tok += int((y != PAD_ID).sum().item())
            return tot_loss / max(1, tot_tok)

        ce_true = _ce(False, False)
        ce_shuf_p = _ce(True, False)
        ce_shuf_s = _ce(False, True)
        return ce_true, ce_shuf_p - ce_true, ce_shuf_s - ce_true

    # Prepare the 37 MISSED pure de-novo Class 3 molecules for Gate 3 (real Class 3 Recall!)
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    test_df = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/test.parquet")
    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed_c3 = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    # Find Top-3 cross-mass analogs from bank for each missed C3 molecule
    c3_eval_items = []
    for r in missed_c3:
        mid = str(r.molecule_id)
        gt_ik = str(r.inchikey14)[:14]
        m_gt = Chem.MolFromSmiles(str(r.smiles))
        if m_gt is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(m_gt, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        inter = bank["fp_mat"] @ arr
        tan = inter / np.maximum(bank["fp_pop"] + arr.sum() - inter, 1.0)
        top3 = np.argsort(-tan)[:3]
        sub_t = test_df[test_df["molecule_id"].astype(str) == mid]
        if len(sub_t) == 0:
            continue
        row = sub_t.iloc[int(np.argmax([len(x) for x in sub_t["ms2_mzs"]]))]
        pmz = float(row["precursor_mz"])
        pk, pd_m = _featurize_peaks(row["ms2_mzs"], row["ms2_normalized_intensities"], pmz)
        ce = row.get("collision_energy_ev", 25.0)
        ce_v = float(ce) if pd.notna(ce) else 25.0
        c3_eval_items.append({
            "mid": mid, "gt_ik": gt_ik, "m_gt": float(Descriptors.ExactMolWt(m_gt)),
            "pk": torch.from_numpy(pk).unsqueeze(0), "ppad": torch.from_numpy(pd_m).unsqueeze(0),
            "add": torch.tensor([map_adduct_id(str(row["adduct"]))], dtype=torch.long),
            "inst": torch.tensor([map_inst_id(str(row.get("instrument_type", "timsTOF")))], dtype=torch.long),
            "ce": torch.tensor([ce_v], dtype=torch.float32),
            "top3": [int(x) for x in top3],
        })

    @torch.inference_mode()
    def eval_c3_recall(model, n_per_analog: int = 32):
        model.eval()
        hits, valid_cnt, mass_ok_cnt, tot_cnt = 0, 0, 0, 0
        hit_mids = []
        for it in c3_eval_items:
            found = False
            for j in it["top3"]:
                par = bank["toks"][j].long().unsqueeze(0).to(dev)
                mt = torch.tensor([it["m_gt"]], dtype=torch.float32, device=dev)
                dm = torch.tensor([it["m_gt"] - float(bank["mass"][j])], dtype=torch.float32, device=dev)
                smis = sample_parallel(
                    model, vocab, it["pk"].to(dev), it["ppad"].to(dev), par,
                    it["add"].to(dev), it["inst"].to(dev), it["ce"].to(dev), mt, dm,
                    n_samples=n_per_analog, temperature=0.85,
                )
                for s in smis:
                    tot_cnt += 1
                    m = Chem.MolFromSmiles(s)
                    if m is not None and "." not in s:
                        valid_cnt += 1
                        if abs(float(Descriptors.ExactMolWt(m)) - it["m_gt"]) <= 0.03:
                            mass_ok_cnt += 1
                        try:
                            if Chem.MolToInchiKey(m)[:14] == it["gt_ik"]:
                                found = True
                        except Exception:
                            pass
            if found:
                hits += 1
                hit_mids.append(it["mid"])
        return hits, len(c3_eval_items), valid_cnt / max(1, tot_cnt), mass_ok_cnt / max(1, tot_cnt), hit_mids

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    best_ce = 999.0
    history = []

    for ep in range(1, args.epochs + 1):
        net.train()
        t_ep = time.time()
        perm = rng.permutation(len(tr_pairs))
        losses = []
        for s_i in range(steps_per_ep):
            pb = tr_pairs[perm[s_i * B : (s_i + 1) * B]]
            pk, pp, par, tgt, ad, ins, ce_t, mt, dm = fetch(pb)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mem, mem_pad, p_h, p_pad = net.encode_memory(pk, pp, par, ad, ins, ce_t, mt, dm)
                log_p = net.decode_step(tgt[:, :-1], mem, mem_pad, p_h, p_pad, par)
            y = tgt[:, 1:]
            loss = F.nll_loss(log_p.reshape(-1, len(vocab)), y.reshape(-1), ignore_index=PAD_ID)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s_i}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        ce_val, gap_p, gap_s = eval_gates(net)
        dt = time.time() - t_ep
        eta_m = dt * (args.epochs - ep) / 60.0
        rec_str = ""
        if ep in (1, 4, args.epochs):
            hits, n_c3, val_r, m_r, hm = eval_c3_recall(net, n_per_analog=32)
            rec_str = f" | C3_Missed_Rec={hits}/{n_c3} (valid={val_r*100:.1f}%, mass_ok={m_r*100:.1f}%)"
        print(
            f"[copyedit-v2] Ep {ep:2d}/{args.epochs} ({dt:.1f}s, ETA={eta_m:.1f}m) | "
            f"loss={np.mean(losses):.4f} | val_CE={ce_val:.4f} | Gate_Parent=+{gap_p:.4f} | Gate_Spec=+{gap_s:.4f}{rec_str}",
            flush=True,
        )
        history.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "val_ce": round(ce_val, 4), "gap_p": round(gap_p, 4), "gap_s": round(gap_s, 4)})
        (out_dir / "progress.json").write_text(json.dumps(history, indent=2))
        if ce_val < best_ce:
            best_ce = ce_val
            torch.save({
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "model_kwargs": model_kwargs,
                "vocab_itos": vocab.itos,
                "epoch": ep,
                "val_ce": ce_val,
                "gap_p": gap_p,
                "gap_s": gap_s,
            }, out_dir / "copyedit_v2_best.pt")

    print(f"[copyedit-v2] DONE! Best val_CE={best_ce:.4f} saved to {out_dir / 'copyedit_v2_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
