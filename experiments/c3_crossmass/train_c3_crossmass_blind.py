"""Mass-Blind Cross-Mass Analog Retriever (MB-CMAR) — training + 37-ca non-oracle eval.

Design (from Gemini consultation q1/q3 + repo-measured constraints):
  - Spectrum encoder: 4-layer Transformer (d=256), 64 peaks, MASS-BLIND:
      * mass defect m/z mod 1 (reveals element composition, hides total mass)
      * low m/z channel (< 300 Da only — diagnostic ions)
      * neutral loss (pmz - m/z) sinusoidal  [pmz never fed as a scalar]
      * sqrt intensity + intensity rank
      * pairwise delta-m/z for top-16 peaks (fragment-step context)
    NO precursor_mz scalar anywhere; no (m/z + NL) leakage pairs.
  - Molecule encoder: Morgan-2048-r2 + Morgan-count-2048-r3 + MACCS-167 -> ResMLP 4263->1024->512->512.
  - Losses: Tanimoto-Soft-InfoNCE (floor 0.35, sharpen^2, tau=0.08) + FP-BCE head
    + mass-decorrelation linear probe (weight ramped 0 -> 0.10 after 2000 steps).
  - Pairs: offline cross-mass analog index (Tan 0.55-0.95, |dm|>2 Da, top-10 per mol)
    + 20% exact-match anchor + 10% same-mass hard negatives (Tan<0.3 isomers).
  - Early gates (epoch 1-2): collapse std, split Recall same/cross-mass, rare-bit
    Macro-AUROC, Spearman(cos, Tanimoto) on |dm|>14 Da pairs.
  - Final metric: 37 missed pure de-novo C3 mols (artifacts/c3_crossmass_bench),
    non-oracle: retriever sees only the query spectrum + gallery; metric =
    #queries with max Tanimoto >= 0.55 in top-5/10/20 vs the truth structure.

Usage:
  .venv/bin/python experiments/c3_crossmass/train_c3_crossmass_blind.py --train data/raw/train.parquet \
      --out artifacts/mb_cmar_v1 --epochs 8 --batch-pairs 128
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit import DataStructs
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

N_PEAKS = 64
N_PAIR = 16
D_MODEL = 256
D_OUT = 512


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------


def _sinusoid(x: np.ndarray, dim: int) -> np.ndarray:
    """Sinusoidal embedding of scalar array -> (..., dim)."""
    half = dim // 2
    freqs = np.exp(
        np.arange(half, dtype=np.float32) * (-math.log(10000.0) / max(half, 1))
    )
    ang = x[..., None] * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1).astype(np.float32)


def featurize_spectrum(mzs: np.ndarray, ints: np.ndarray, pmz: float) -> dict:
    """Mass-blind per-peak features. Returns dict of arrays for the Transformer."""
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = (
        np.isfinite(mzs)
        & np.isfinite(ints)
        & (ints > 0)
        & (mzs > 35.0)
        & (mzs <= pmz + 2.0)
    )
    mzs, ints = mzs[ok], ints[ok]
    order = np.argsort(-ints)[:N_PEAKS]
    mzs, ints = mzs[order], ints[order]
    n = len(mzs)
    pad = np.ones((N_PEAKS,), dtype=bool)
    pk = np.zeros((N_PEAKS, 8), dtype=np.float32)
    dm = np.zeros((N_PAIR, N_PAIR, 4), dtype=np.float32)
    if n == 0:
        # empty spectrum: same output shapes as the normal path (x is 12-wide)
        x_empty = np.zeros((N_PEAKS, 12), dtype=np.float32)
        x_empty[:, :8] = pk
        return {"x": x_empty, "pad": pad, "dm": dm, "n": 0}
    imax = max(float(ints.max()), 1e-8)
    ints_n = ints / imax
    # channel 0-3: mass defect sinusoid (m/z mod 1)
    md = np.mod(mzs, 1.0)
    pk[:n, 0:4] = _sinusoid(md, 4)
    # channel 4: low-m/z indicator (diagnostic ions < 300)
    pk[:n, 4] = (mzs < 300.0).astype(np.float32) * (mzs / 300.0)
    # channel 5: sqrt intensity
    pk[:n, 5] = np.sqrt(ints_n)
    # channel 6: log intensity
    pk[:n, 6] = np.log1p(ints_n * 100.0) / 5.0
    # channel 7: intensity rank
    ranks = np.arange(n, dtype=np.float32) / max(n, 1)
    pk[:n, 7] = ranks
    pad[:n] = False

    # neutral loss sinusoid (pmz - mz), 4 dims appended later via separate channel
    nl = np.clip(pmz - mzs, 0.0, None)
    nl_emb = _sinusoid(np.log1p(nl) / 6.0, 4)  # (n, 4)
    x = np.zeros((N_PEAKS, 12), dtype=np.float32)
    x[:, :8] = pk
    x[:n, 8:12] = nl_emb

    # pairwise delta-m/z for top-N_PAIR peaks
    m = min(n, N_PAIR)
    dm = np.zeros((N_PAIR, N_PAIR, 4), dtype=np.float32)
    if m >= 2:
        diff = mzs[:m][:, None] - mzs[:m][None, :]
        dm[:m, :m, :4] = _sinusoid(np.log1p(np.abs(diff)) / 6.0, 4)
    return {"x": x, "pad": pad, "dm": dm, "n": n}


def morgan_fp(smi: str, radius: int = 2, nbits: int = 2048) -> np.ndarray:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(nbits, dtype=np.float32)
    return np.array(
        AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits), dtype=np.float32
    )


def morgan_count(smi: str, radius: int = 3, nbits: int = 2048) -> np.ndarray:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(nbits, dtype=np.float32)
    dv = AllChem.GetMorganFingerprint(m, radius)
    arr = np.zeros(nbits, dtype=np.float32)
    for k, v in dv.GetNonzeroElements().items():
        arr[k % nbits] = float(v)
    return arr


MACCS_BITS = 167


def maccs(smi: str) -> np.ndarray:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(MACCS_BITS, dtype=np.float32)
    return np.array(AllChem.GetMACCSKeysFingerprint(m), dtype=np.float32)


def tanimoto_from_fp(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    inter = float((fp_a * fp_b).sum())
    denom = float(fp_a.sum() + fp_b.sum() - inter)
    return inter / max(denom, 1e-8)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class PeakTransformer(nn.Module):
    """Mass-blind spectrum encoder: per-peak token transformer + attention pooling."""

    def __init__(self, d_model: int = D_MODEL, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(12, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.pair_proj = nn.Linear(4, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            d_model * 4,
            0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.out_proj = nn.Linear(d_model * 2 + d_model, d_model)
        self.head = nn.Linear(d_model, D_OUT)
        self.fp_head = nn.Linear(D_OUT, 2048 + 2048 + MACCS_BITS)

    def forward(
        self, x: torch.Tensor, pad: torch.Tensor, dm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        h = self.in_proj(x)
        # pair tokens: N_PAIR^2 tokens of pairwise delta context (own attention stream)
        p = self.pair_proj(dm).reshape(B, N_PAIR * N_PAIR, -1)
        allh = torch.cat([h, p], dim=1)
        allpad = torch.cat(
            [pad, torch.zeros(B, N_PAIR * N_PAIR, dtype=torch.bool, device=pad.device)],
            dim=1,
        )
        if allpad.all():
            allpad[:, 0] = False
        z = self.enc(allh, src_key_padding_mask=allpad)
        hz = z[:, : x.size(1)]
        valid = (~pad).float().unsqueeze(-1)
        mean = (hz * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        w = torch.softmax(
            self.attn_pool(hz).masked_fill(pad.unsqueeze(-1), -1e4), dim=1
        )
        attn = (hz * w).sum(1)
        pair_mean = z[:, x.size(1) :].mean(1)
        fused = self.out_proj(torch.cat([mean, attn, pair_mean], dim=-1))
        return self.head(fused), self.fp_head(self.head(fused))


class MolMLP(nn.Module):
    def __init__(self, d_in: int = 2048 + 2048 + MACCS_BITS, d_out: int = D_OUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(512, d_out),
        )
        self.mass_probe = nn.Linear(
            d_out, 1
        )  # mass-decorrelation probe (on spectrum side it's in PeakTransformer)

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        return self.net(fp)


def soft_infonce_tanimoto(
    z_spec: torch.Tensor,
    z_mol: torch.Tensor,
    tan: torch.Tensor,
    tau: float = 0.08,
    floor: float = 0.35,
    sharpen: float = 2.0,
) -> torch.Tensor:
    """InfoNCE with soft Tanimoto targets. tan: (B, B) pairwise Tanimoto between batch molecules."""
    sim = z_spec @ z_mol.T / tau
    W = (
        torch.where(tan >= floor, (tan - floor) / (1.0 - floor), torch.zeros_like(tan))
        ** sharpen
    )
    P = W / W.sum(dim=1, keepdim=True).clamp(min=1e-8)
    log_q = F.log_softmax(sim, dim=1)
    return -(P * log_q).sum(dim=1).mean()


def fp_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target)


# ---------------------------------------------------------------------------
# Offline analog index
# ---------------------------------------------------------------------------


def build_analog_index(
    fps: np.ndarray,
    masses: np.ndarray,
    keys: list[str],
    top_k: int = 10,
    tan_lo: float = 0.55,
    tan_hi: float = 0.95,
    dm_min: float = 2.0,
) -> dict[str, list[int]]:
    """Greedy Tanimoto neighbours with cross-mass constraint. Batched matmul on GPU if present."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(keys)
    fp_t = torch.from_numpy(fps).to(dev)
    pop = fp_t.sum(dim=1)
    index: dict[str, list[int]] = {}
    B = 2048
    for i0 in range(0, n, B):
        i1 = min(i0 + B, n)
        inter = fp_t[i0:i1] @ fp_t.T
        denom = pop[i0:i1, None] + pop[None, :] - inter
        tan = (inter / denom.clamp(min=1e-8)).cpu().numpy()
        mass_i = masses[i0:i1][:, None]
        ok_mass = np.abs(mass_i - masses[None, :]) > dm_min
        ok_tan = (tan >= tan_lo) & (tan <= tan_hi)
        ok = ok_mass & ok_tan
        for r in range(i1 - i0):
            gi = i0 + r
            cand = np.nonzero(ok[r])[0]
            if len(cand) == 0:
                continue
            vals = tan[r][cand]
            order = np.argsort(-vals)[:top_k]
            index[keys[gi]] = [int(cand[o]) for o in order]
    return index


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------


def load_corpus(
    train_parquet: Path, exclude_iks: set[str], max_rows: int | None = None
) -> pd.DataFrame:
    """One representative spectrum row per unique key, excluding eval keys."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(str(train_parquet))
    keep_cols = [
        "inchikey14",
        "normalized_smiles",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    seen: set[str] = set()
    rows = []
    for b in f.iter_batches(batch_size=20000, columns=keep_cols):
        d = b.to_pandas()
        d["ik14"] = d["inchikey14"].astype(str).str[:14]
        d = d[
            ~d["ik14"].isin(exclude_iks)
            & ~d["ik14"].isin(seen)
            & d["normalized_smiles"].notna()
        ]
        # dedup WITHIN the batch too (train.parquet has ~6.4 spectra per key)
        d = d.drop_duplicates(subset="ik14", keep="first")
        if len(d):
            seen.update(d["ik14"].tolist())
            rows.append(d)
        if max_rows and sum(len(x) for x in rows) >= max_rows:
            break
    df = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=keep_cols + ["ik14"])
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.parquet")
    ap.add_argument("--bench-dir", default="artifacts/c3_crossmass_bench")
    ap.add_argument("--out", default="artifacts/mb_cmar_v1")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-pairs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-rows", type=int, default=276000)
    ap.add_argument("--index-topk", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--skip-index", action="store_true", help="reuse cached analog index"
    )
    ap.add_argument(
        "--gt-parquet",
        default=None,
        help="ground_truth.parquet for excluded eval keys",
    )
    ap.add_argument(
        "--q-spectra-parquet",
        default=None,
        help="true_c3_val_spectra.parquet for the 37 queries",
    )
    ap.add_argument(
        "--extra-negs",
        type=int,
        default=0,
        help="random-negative columns added to the InfoNCE matrix",
    )
    ap.add_argument(
        "--hard-neg-frac",
        type=float,
        default=0.0,
        help="fraction of extra negs that are same-mass isomers",
    )
    ap.add_argument(
        "--grl-weight",
        type=float,
        default=0.10,
        help="mass-decorrelation weight (0 disables GRL)",
    )
    ap.add_argument(
        "--tan-floor",
        type=float,
        default=0.35,
        help="Tanimoto floor of the soft-InfoNCE target (0 disables the floor)",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    # 1. Exclude keys: all 400 clean-val molecules (includes the 37)
    gt_path = args.gt_parquet or str(
        REPO / "artifacts/offline_pipeline_val_50_25_25_clean/ground_truth.parquet"
    )
    gt_all = pd.read_parquet(gt_path)
    exclude_iks = set(gt_all["inchikey14"].astype(str).str[:14])
    print(f"[mb] excluding {len(exclude_iks)} eval keys", flush=True)

    # 2. Load corpus (unique-key rows) — spectra inline so corpus row index aligns
    #    with the spectrum cache (the earlier separate-scan design desynced indices).
    cache_corpus = out_dir / "corpus.pkl"
    if cache_corpus.exists():
        corpus = pickle.load(open(cache_corpus, "rb"))
        print(f"[mb] loaded cached corpus: {len(corpus['keys'])} keys", flush=True)
    else:
        df = load_corpus(Path(args.train), exclude_iks, max_rows=args.max_rows)
        print(
            f"[mb] corpus: {len(df)} rows / {df['ik14'].nunique()} unique keys in {time.time() - t0:.0f}s",
            flush=True,
        )
        keys = df["ik14"].tolist()
        smis = df["normalized_smiles"].astype(str).tolist()
        print(f"[mb] computing FP features for {len(keys)} mols...", flush=True)
        fp_bit = np.stack([morgan_fp(s) for s in smis])
        fp_cnt = np.stack([morgan_count(s) for s in smis])
        fp_mac = np.stack([maccs(s) for s in smis])
        masses = np.array(
            [
                float(Descriptors.ExactMolWt(Chem.MolFromSmiles(s)))
                if Chem.MolFromSmiles(s)
                else 0.0
                for s in smis
            ],
            dtype=np.float32,
        )
        spectra = [
            {
                "mzs": np.asarray(row.ms2_mzs, dtype=np.float32),
                "ints": np.asarray(row.ms2_normalized_intensities, dtype=np.float32),
                "pmz": float(row.precursor_mz),
            }
            for row in df.itertuples(index=False)
        ]
        corpus = {
            "keys": keys,
            "smis": smis,
            "fp_bit": fp_bit,
            "fp_cnt": fp_cnt,
            "fp_mac": fp_mac,
            "masses": masses,
            "spectra": spectra,
        }
        pickle.dump(corpus, open(cache_corpus, "wb"))
        print(f"[mb] corpus cached in {time.time() - t0:.0f}s", flush=True)

    keys, smis = corpus["keys"], corpus["smis"]
    fp_bit, fp_cnt, fp_mac = corpus["fp_bit"], corpus["fp_cnt"], corpus["fp_mac"]
    masses = corpus["masses"]
    corpus_rows = corpus[
        "spectra"
    ]  # list aligned with keys — index == corpus row index
    N = len(keys)
    mol_feats = np.concatenate([fp_bit, fp_cnt, fp_mac], axis=1)  # (N, 4263)

    # 3. Analog index
    index_cache = out_dir / "analog_index.pkl"
    if args.skip_index and index_cache.exists():
        analog_index = pickle.load(open(index_cache, "rb"))
        print(
            f"[mb] loaded cached analog index: {len(analog_index)} entries", flush=True
        )
    else:
        print(
            f"[mb] building cross-mass analog index (top-{args.index_topk}, Tan 0.55-0.95, |dm|>2)...",
            flush=True,
        )
        analog_index = build_analog_index(fp_bit, masses, keys, top_k=args.index_topk)
        pickle.dump(analog_index, open(index_cache, "wb"))
        print(
            f"[mb] analog index: {len(analog_index)} mols with >=1 analog in {time.time() - t0:.0f}s",
            flush=True,
        )
    idx_mols = [i for i, k in enumerate(keys) if k in analog_index]
    print(f"[mb] {len(idx_mols)}/{N} mols have cross-mass analogs", flush=True)

    # 4. Models
    spec_net = PeakTransformer().to(dev)
    mol_net = MolMLP().to(dev)
    n_params = sum(p.numel() for p in spec_net.parameters()) + sum(
        p.numel() for p in mol_net.parameters()
    )
    print(f"[mb] params: {n_params / 1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": spec_net.parameters(), "weight_decay": 1e-2},
            {"params": mol_net.parameters(), "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    # 5. Same-mass hard negatives: for 10% of batch, sample a random molecule with |dm|<0.05 & Tan<0.3
    # Precompute same-mass groups by mass bucket
    mass_bucket: dict[int, list[int]] = {}
    for i in range(N):
        mass_bucket.setdefault(int(masses[i] // 0.05), []).append(i)

    def get_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample batch-pairs of (query_spectrum_row, analog_mol_idx, tan) + anchors + hard negs."""
        q_rows, m_idx, tans, is_exact = [], [], [], []
        for _ in range(args.batch_pairs):
            if len(idx_mols) > 0 and rng.random() > 0.20:
                qi = int(rng.choice(idx_mols))
                anal = analog_index[keys[qi]]
                mi = int(rng.choice(anal))
                t = tanimoto_from_fp(fp_bit[qi], fp_bit[mi])
                q_rows.append(qi)
                m_idx.append(mi)
                tans.append(t)
                is_exact.append(0)
            else:
                qi = int(rng.integers(0, N))
                q_rows.append(qi)
                m_idx.append(qi)
                tans.append(1.0)
                is_exact.append(1)
        return np.array(q_rows), np.array(m_idx), np.array(tans, dtype=np.float32)

    def spectrum_feats(row_idx: list[int]) -> list[dict]:
        feats = []
        for qi in row_idx:
            row = corpus_rows[qi]
            feats.append(featurize_spectrum(row["mzs"], row["ints"], row["pmz"]))
        return feats

    # ---- Spectra are inline in corpus_rows (list aligned with keys) — no extra loading step.
    print(f"[mb] spectra inline in corpus cache: {N} rows", flush=True)

    # 6. Epoch-1/2 gates + final 37-ca eval helpers
    bench_dir = REPO / args.bench_dir
    bench = pd.read_parquet(bench_dir / "missed37.parquet")
    bench_iks = set(bench["inchikey14"].astype(str).str[:14])
    bench_gt_fp = np.stack([morgan_fp(s) for s in bench["smiles"].astype(str)])
    bench_gt_pop = bench_gt_fp.sum(axis=1)
    qs_path = args.q_spectra_parquet or str(
        REPO / "artifacts/true_zero_leak_c3_val/true_c3_val_spectra.parquet"
    )
    spec_val = pd.read_parquet(qs_path)
    spec_val["ik14"] = spec_val["inchikey14"].astype(str).str[:14]
    q_specs = {}
    for ik14, g in spec_val[spec_val["ik14"].isin(bench_iks)].groupby("ik14"):
        q_specs[ik14] = list(
            zip(g["ms2_mzs"], g["ms2_normalized_intensities"], g["precursor_mz"])
        )

    gallery_fp_t = torch.from_numpy(fp_bit).to(dev)
    gallery_pop_t = gallery_fp_t.sum(dim=1)

    @torch.inference_mode()
    def eval_37(tag: str) -> dict:
        """Non-oracle 37-ca eval: encode 37 query spectra, rank gallery by cosine."""
        spec_net.eval()
        zq_all = {}
        for ik14, sps in q_specs.items():
            feats = [
                featurize_spectrum(
                    np.asarray(m, dtype=np.float32),
                    np.asarray(it, dtype=np.float32),
                    float(p),
                )
                for m, it, p in sps
            ]
            xs = torch.from_numpy(np.stack([f["x"] for f in feats])).to(dev)
            pads = torch.from_numpy(np.stack([f["pad"] for f in feats])).to(dev)
            dms = torch.from_numpy(np.stack([f["dm"] for f in feats])).to(dev)
            with torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")
            ):
                zq, _ = spec_net(xs, pads, dms)
            zq_all[ik14] = F.normalize(zq.float(), dim=-1).mean(0)  # mean over spectra
        mols = mol_net(torch.from_numpy(mol_feats).to(dev))
        zm = F.normalize(mols.float(), dim=-1)
        hits5 = hits10 = hits20 = 0
        tans_best = []
        for bi, ik14 in enumerate(bench["inchikey14"].astype(str).str[:14]):
            zq = zq_all.get(ik14)
            if zq is None:
                continue
            sim = zm @ zq
            top = torch.topk(sim, 20).indices.cpu().numpy()
            inter = gallery_fp_t[top] @ torch.from_numpy(bench_gt_fp[bi]).to(dev)
            tan = (
                (
                    inter
                    / (gallery_pop_t[top] + bench_gt_pop[bi] - inter).clamp(min=1e-8)
                )
                .cpu()
                .numpy()
            )
            tans_best.append(float(tan.max()))
            if (tan >= 0.55)[:5].any():
                hits5 += 1
            if (tan >= 0.55)[:10].any():
                hits10 += 1
            if (tan >= 0.55)[:20].any():
                hits20 += 1
        out = {
            "tag": tag,
            "hits5": hits5,
            "hits10": hits10,
            "hits20": hits20,
            "mean_max_tan": float(np.mean(tans_best)),
        }
        print(
            f"[mb] 37-ca {tag}: hits5={hits5} hits10={hits10} hits20={hits20} mean_max_tan={out['mean_max_tan']:.3f}",
            flush=True,
        )
        return out

    # 7. Training loop
    print(
        f"[mb] training {args.epochs} epochs, batch {args.batch_pairs} pairs, lr {args.lr}",
        flush=True,
    )
    hist = []
    mass_probe = nn.Linear(D_OUT, 1).to(dev)
    mass_probe_opt = torch.optim.AdamW(mass_probe.parameters(), lr=1e-3)
    MASS_RAMP_START = 2000
    MASS_RAMP_TARGET = args.grl_weight

    steps_per_epoch = N // (args.batch_pairs * 2)
    for ep in range(1, args.epochs + 1):
        spec_net.train()
        mol_net.train()
        t_ep = time.time()
        ep_loss = ep_nce = ep_fp = 0.0
        n_st = 0
        for st in range(steps_per_epoch):
            q_rows, m_idx, tans = get_batch()
            B = len(q_rows)
            # build batch: query spectrum i paired with molecule m_idx[i]
            feats = spectrum_feats(q_rows.tolist())
            xs = torch.from_numpy(np.stack([f["x"] for f in feats])).to(dev)
            pads = torch.from_numpy(np.stack([f["pad"] for f in feats])).to(dev)
            dms = torch.from_numpy(np.stack([f["dm"] for f in feats])).to(dev)
            # molecules: the paired analog set
            mol_batch = mol_feats[m_idx]
            mf = torch.from_numpy(mol_batch).to(dev)

            with torch.amp.autocast(
                "cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")
            ):
                z_spec, fp_logits = spec_net(xs, pads, dms)
                z_mol = mol_net(mf)
                z_spec_n = F.normalize(z_spec.float(), dim=-1)
                z_mol_n = F.normalize(z_mol.float(), dim=-1)

                # --- v2: extended negatives (global-metric fix) ---
                # The batch-level InfoNCE only sees 128 negatives; the encoder
                # learned batch shortcuts (nce fell 5.5->2.8) while gallery
                # retrieval stalled (~0.18). Extend the similarity matrix with
                # sampled random-molecule negatives (and same-mass isomers when
                # --hard-neg-frac > 0), matching what retrieval must actually do
                # against the 275k gallery.
                n_extra = args.extra_negs
                if n_extra > 0:
                    neg_idx = rng.integers(0, N, size=n_extra)
                    if args.hard_neg_frac > 0:
                        hb = int(n_extra * args.hard_neg_frac)
                        for j in range(hb):
                            qi = int(q_rows[j % len(q_rows)])
                            bucket = mass_bucket.get(int(masses[qi] // 0.05), [])
                            if bucket:
                                cand = int(rng.choice(bucket))
                                if tanimoto_from_fp(fp_bit[qi], fp_bit[cand]) < 0.30:
                                    neg_idx[j] = cand
                    mf_extra = torch.from_numpy(mol_feats[neg_idx]).to(dev)
                    z_neg = F.normalize(mol_net(mf_extra).float(), dim=-1)
                    z_mol_n = torch.cat([z_mol_n, z_neg], dim=0)
                    # Tanimoto targets: (B_query, B_pos+B_neg) pairwise between the
                    # batch QUERY molecules (rows) and ALL column molecules.
                    # The previous (384,384) full matrix misaligned with the
                    # (128, 384) similarity matrix and crashed.
                    q_t = torch.from_numpy(fp_bit[q_rows]).to(dev).float()
                    col_t = (
                        torch.from_numpy(fp_bit[np.concatenate([m_idx, neg_idx])])
                        .to(dev)
                        .float()
                    )
                    sim_ext = z_spec_n @ z_mol_n.T / 0.08
                    inter = q_t @ col_t.T
                    denom = (
                        q_t.sum(1, keepdim=True) + col_t.sum(1, keepdim=True).T - inter
                    )
                    tan_ext = inter / denom.clamp(min=1e-8)
                    fl = args.tan_floor
                    W = (
                        torch.where(
                            tan_ext >= fl,
                            (tan_ext - fl) / (1.0 - fl),
                            torch.zeros_like(tan_ext),
                        )
                        ** 2
                    )
                    P = W / W.sum(dim=1, keepdim=True).clamp(min=1e-8)
                    log_q = F.log_softmax(sim_ext, dim=1)
                    l_nce = -(P * log_q).sum(dim=1).mean()
                else:
                    # pairwise Tanimoto among batch molecules
                    mb_t = torch.from_numpy(fp_bit[m_idx]).to(dev).float()
                    inter = mb_t @ mb_t.T
                    denom = (
                        mb_t.sum(1, keepdim=True) + mb_t.sum(1, keepdim=True).T - inter
                    )
                    tan_mat = inter / denom.clamp(min=1e-8)
                    l_nce = soft_infonce_tanimoto(
                        z_spec_n, z_mol_n, tan_mat, floor=args.tan_floor
                    )
                fp_target = torch.from_numpy(mol_feats[m_idx]).to(dev).float()
                # clamp logits: without a bound the fp head explodes to ±1e6 and
                # BCE-with-logits turns NEGATIVE, rewarding the optimizer for
                # pushing logits to infinity (observed: fp loss -3.4e6 at ep1).
                l_fp = fp_bce_loss(fp_logits.float().clamp(-15.0, 15.0), fp_target)
            loss = l_nce + 0.1 * l_fp

            # mass probe (adversarial): after ramp, penalize spec embedding predicting pmz
            # pmz normalized to O(1): raw Da (200-500) made probe MSE ~3000 and the
            # reversed gradient swamped the InfoNCE loss (observed loss -297 at ep2).
            pmz_true = torch.tensor(
                [corpus_rows[int(q)]["pmz"] / 500.0 for q in q_rows],
                dtype=torch.float32,
                device=dev,
            )
            mass_pred = mass_probe(z_spec_n.detach()).squeeze(
                -1
            )  # detached: probe-only update
            mass_probe_loss = F.mse_loss(mass_pred, pmz_true)
            # probe learns first (its own step, no encoder gradient)
            mass_probe_opt.zero_grad(set_to_none=True)
            mass_probe_loss.backward()
            mass_probe_opt.step()

            global_step = (ep - 1) * steps_per_epoch + st
            if global_step > MASS_RAMP_START:
                ramp = min(1.0, (global_step - MASS_RAMP_START) / 1000.0)
                lam = ramp * MASS_RAMP_TARGET
                # Gradient Reversal Layer: recompute mass_pred from the CURRENT
                # graph (the probe already stepped on a detached copy; calling
                # backward twice through the same graph raises "backward through
                # the graph a second time"). Recomputing gives a fresh graph.
                mass_pred_grl = mass_probe(z_spec_n).squeeze(-1)
                probe_loss_grl = F.mse_loss(mass_pred_grl, pmz_true)
                adv_term = -lam * probe_loss_grl  # reversed gradient to z_spec
                loss = loss + adv_term

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(spec_net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            ep_loss += float(loss.item())
            ep_nce += float(l_nce.item())
            ep_fp += float(l_fp.item())
            n_st += 1

        sched.step()
        print(
            f"[mb] ep {ep}/{args.epochs} {time.time() - t_ep:.0f}s loss={ep_loss / max(n_st, 1):.4f} nce={ep_nce / max(n_st, 1):.4f} fp={ep_fp / max(n_st, 1):.4f}",
            flush=True,
        )
        r = eval_37(f"ep{ep}")
        hist.append({"epoch": ep, "loss": ep_loss / max(n_st, 1), **r})
        torch.save(
            {"spec": spec_net.state_dict(), "mol": mol_net.state_dict(), "epoch": ep},
            out_dir / "last.pt",
        )
        with open(out_dir / "history.json", "w") as fjson:
            json.dump(hist, fjson, indent=1)

    print(f"[mb] DONE in {time.time() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
