"""Phase H14 Overlay (on Phase H13 v4 = LB 0.516):
Stage 1: Exact Phase H13 v4 (LB 0.516): PosLk3 + 4-Model Neg-GLACIER Ensemble + Margin Gate.
Stage 2: 100% Class-Blind Zero-Regression Class-3 De-Novo Tail Injection:
  - Triggered ONLY on uncertain / non-library queries (Stage-1/ExtLib < 0.70, 100% class-blind).
  - Triple-Fusion Cross-Mass Analog Retrieval on Enveda180_DreaMS (same ion_mode + |dMass| <= 120 Da):
      1) Raw DreaMS (mean-pooled query spectra)
      2) DreaMS Cross-Mass Metric Adapter v2 (2-Block Residual MLP, 0.40*Raw + 0.60*AdpV2)
      3) Exact 0.02 Da Modified Cosine (GNPS Shifted-Peak Matching) reranking Top-200 -> Top-5 Analogs
  - CopyEdit-v3-DeltaFormula (Huong C: T=1.15 for |dMass|<0.05 anti-Copy-Collapse, T=0.95 cross-mass, Top-2 Formulas)
  - Mol2Spec-v2 Forward Scoring + Generation Consensus Frequency
  - Surgical Zero-Regression Injection: 100% LOCK Ranks 1..21 of Phase H13 (0.516), inject up to Top-4
    novel exact-mass CopyEdit-v3 molecules strictly into tail slots 22..25!
"""

from __future__ import annotations

import math
import pickle
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from casmi.mol2spec import map_adduct_id, map_inst_id
from phase_h2_overlay import _ik14
from phase_h8_overlay import _feat_v3_fast_worker, _score_df_with_mol2spec
from phase_h10_overlay import _build_m2s_queries_res, _encode_m2s_h, _load_m2s_ckpt
from phase_h13_overlay import run_phase_h13_overlay

# ---------------------------------------------------------------------------
# Self-contained CopyEdit-v3 + DreaMS Adapter v2 definitions (zero external script deps!)
# ---------------------------------------------------------------------------
SMI_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
MAX_LEN = 112
N_PEAKS = 64
ELEM_Z = [6, 1, 7, 8, 9, 17, 35, 16, 15]
N_ELEM = len(ELEM_Z)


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

    def encode(
        self, smi: str, max_len: int = MAX_LEN, add_bos_eos: bool = True
    ) -> list[int]:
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


_FORMULA_MASS = {
    "C": 12.0,
    "H": 1.00782503223,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "S": 31.9720711744,
    "P": 30.97376199842,
}


def _formula_str_to_elem_vec(fstr: str) -> np.ndarray | None:
    """Parse a Hill-order formula string (e.g. C19H20N6O2) into the 9-element count
    vector (C, H, N, O, F, Cl, Br, S, P), matching _mol_elem_vec ordering. Returns None
    on any element outside CHNOFClBrSP or a malformed string."""
    try:
        counts: dict[str, int] = {}
        for sym, num in re.findall(r"([A-Z][a-z]?)(\d*)", fstr):
            if not sym:
                continue
            if sym not in _FORMULA_MASS:
                return None
            counts[sym] = counts.get(sym, 0) + (int(num) if num else 1)
        v = np.zeros(N_ELEM, dtype=np.int16)
        v[0] = counts.get("C", 0)
        v[1] = counts.get("H", 0)
        v[2] = counts.get("N", 0)
        v[3] = counts.get("O", 0)
        v[4] = counts.get("F", 0)
        v[5] = counts.get("Cl", 0)
        v[6] = counts.get("Br", 0)
        v[7] = counts.get("S", 0)
        v[8] = counts.get("P", 0)
        if int(v.sum()) <= 0:
            return None
        return v
    except Exception:
        return None


def _formula_str_exact_mass(fstr: str) -> float:
    """Exact monoisotopic mass of a Hill-order formula string."""
    m = 0.0
    for sym, num in re.findall(r"([A-Z][a-z]?)(\d*)", fstr):
        if not sym:
            continue
        if sym not in _FORMULA_MASS:
            return float("nan")
        m += _FORMULA_MASS[sym] * (int(num) if num else 1)
    return float(m)


def _mol_elem_vec(mol: Chem.Mol) -> np.ndarray:
    v = np.zeros(N_ELEM, dtype=np.int16)
    tot_h = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        tot_h += int(a.GetTotalNumHs())
        if z == 6:
            v[0] += 1
        elif z == 7:
            v[2] += 1
        elif z == 8:
            v[3] += 1
        elif z == 9:
            v[4] += 1
        elif z == 17:
            v[5] += 1
        elif z == 35:
            v[6] += 1
        elif z == 16:
            v[7] += 1
        elif z == 15:
            v[8] += 1
    v[1] = tot_h
    return v


def _featurize_peaks(
    mzs: np.ndarray, ints: np.ndarray, pmz: float
) -> tuple[np.ndarray, np.ndarray]:
    pk = np.zeros((N_PEAKS, 6), dtype=np.float16)
    pad = np.ones((N_PEAKS,), dtype=bool)
    if mzs is None or ints is None or len(mzs) == 0:
        return pk, pad
    mzs = np.asarray(mzs, dtype=np.float32)
    ints = np.asarray(ints, dtype=np.float32)
    ok = (
        np.isfinite(mzs)
        & np.isfinite(ints)
        & (ints > 0.0)
        & (mzs >= 40.0)
        & (mzs <= pmz + 2.0)
    )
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


class CopyEditV3(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 320,
        n_heads: int = 8,
        n_peak_layers: int = 3,
        n_parent_layers: int = 3,
        n_dec_layers: int = 4,
        max_len: int = MAX_LEN,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.adduct_emb = nn.Embedding(16, 32)
        self.inst_emb = nn.Embedding(4, 16)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 8 + N_ELEM * 2 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 6),
        )
        self.peak_in = nn.Sequential(
            nn.Linear(6, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.peak_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model,
                n_heads,
                d_model * 4,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=n_peak_layers,
        )
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len + 4, d_model)
        self.parent_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model,
                n_heads,
                d_model * 4,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=n_parent_layers,
        )
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model,
                n_heads,
                d_model * 4,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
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
        peaks,
        peak_pad,
        parent_ids,
        adduct_id,
        inst_id,
        ce_ev,
        m_target,
        delta_mass,
        delta_formula,
        has_df,
    ):
        B, Lp = parent_ids.shape
        dev = peaks.device
        dm = delta_mass.float()
        mt = m_target.float()
        df_s = (delta_formula.float() * has_df) / 10.0
        df_t = torch.tanh(delta_formula.float() * has_df / 3.0)
        cont = torch.stack(
            [
                ce_ev.float() / 100.0,
                mt / 1000.0,
                torch.log1p(mt.clamp(min=0.0)) / 7.0,
                dm / 100.0,
                torch.tanh(dm / 20.0),
                torch.sin(dm * 0.5),
                torch.cos(dm * 0.5),
                (dm.abs() < 0.02).float(),
            ],
            dim=-1,
        )
        c_vec = torch.cat(
            [
                self.adduct_emb(adduct_id),
                self.inst_emb(inst_id),
                cont,
                df_s,
                df_t,
                has_df,
            ],
            dim=-1,
        )
        c_toks = self.cond_mlp(c_vec).view(B, 6, self.d_model)
        c_pad = torch.zeros((B, 6), dtype=torch.bool, device=dev)

        pk_h = self.peak_in(peaks.float())
        pk_pad_safe = peak_pad.clone()
        all_pad = peak_pad.all(dim=-1)
        if all_pad.any():
            pk_pad_safe[all_pad, 0] = False
        pk_h = self.peak_enc(pk_h, src_key_padding_mask=pk_pad_safe)

        p_pos = torch.arange(Lp, device=dev).unsqueeze(0)
        p_pad = parent_ids == PAD_ID
        p_pad_safe = p_pad.clone()
        p_all = p_pad.all(dim=-1)
        if p_all.any():
            p_pad_safe[p_all, 0] = False
        p_h = self.parent_enc(
            self.tok_emb(parent_ids) + self.pos_emb(p_pos),
            src_key_padding_mask=p_pad_safe,
        )

        mem = torch.cat([c_toks, pk_h, p_h], dim=1)
        mem_pad = torch.cat([c_pad, pk_pad_safe, p_pad_safe], dim=1)
        return mem, mem_pad, p_h, p_pad

    def decode_step(self, dec_in, mem, mem_pad, p_h, p_pad, parent_ids):
        B, T = dec_in.shape
        dev = dec_in.device
        pos = torch.arange(T, device=dev).unsqueeze(0)
        tgt_emb = self.tok_emb(dec_in) + self.pos_emb(pos)
        causal = nn.Transformer.generate_square_subsequent_mask(
            T, device=dev, dtype=torch.bool
        )
        dec_pad = dec_in == PAD_ID
        h = self.dec(
            tgt_emb,
            mem,
            tgt_mask=causal,
            tgt_key_padding_mask=dec_pad,
            memory_key_padding_mask=mem_pad,
        )
        h = self.final_norm(h)

        p_gen = torch.sigmoid(self.copy_gate(h).float())
        gen_probs = F.softmax(self.gen_head(h).float(), dim=-1)
        q = self.copy_q(h).float()
        k = self.copy_k(p_h).float()
        attn_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_model)
        attn_logits = attn_logits.masked_fill(p_pad.unsqueeze(1), -1e4)
        copy_attn = F.softmax(attn_logits, dim=-1)

        copy_probs = torch.zeros_like(gen_probs)
        idx = parent_ids.unsqueeze(1).expand(B, T, -1)
        copy_probs.scatter_add_(dim=-1, index=idx, src=copy_attn)
        final_probs = (p_gen * gen_probs + (1.0 - p_gen) * copy_probs).clamp(min=1e-5)
        return torch.log(final_probs)


@torch.inference_mode()
def sample_parallel_v3(
    model: CopyEditV3,
    vocab: SmilesVocab,
    peaks,
    ppad,
    parent_ids,
    add,
    inst,
    ce,
    m_target,
    delta_mass,
    delta_formula,
    has_df,
    amp_dtype: torch.dtype,
    n_samples: int = 192,
    temperature: float = 0.95,
    max_steps: int = 96,
) -> list[str]:
    dev = peaks.device
    use_amp = dev.type == "cuda"
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        mem, mem_pad, p_h, p_pad = model.encode_memory(
            peaks.expand(n_samples, -1, -1),
            ppad.expand(n_samples, -1),
            parent_ids.expand(n_samples, -1),
            add.expand(n_samples),
            inst.expand(n_samples),
            ce.expand(n_samples),
            m_target.expand(n_samples),
            delta_mass.expand(n_samples),
            delta_formula.expand(n_samples, -1),
            has_df.expand(n_samples, -1),
        )
    par = parent_ids.expand(n_samples, -1)
    seq = torch.full((n_samples, 1), BOS_ID, dtype=torch.long, device=dev)
    finished = torch.zeros(n_samples, dtype=torch.bool, device=dev)
    for _ in range(max_steps):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_p = model.decode_step(seq, mem, mem_pad, p_h, p_pad, par)[:, -1, :]
        probs = F.softmax(log_p / temperature, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
        nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
        seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
        finished = finished | (nxt == EOS_ID)
        if finished.all():
            break
    return [vocab.decode(row.tolist()) for row in seq.cpu()]


class ResBlock(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 1536, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))


class DreaMSCrossMassAdapterV2(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 1536, dropout: float = 0.0):
        super().__init__()
        self.b1 = ResBlock(dim, hidden, dropout)
        self.b2 = ResBlock(dim, hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        x = self.b1(x)
        x = self.b2(x)
        return F.normalize(x, dim=-1)


def _load_copyedit_v3(
    ckpt_path: Path, dev: torch.device
) -> tuple[CopyEditV3, SmilesVocab]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("model", ck.get("model_state_dict", ck.get("state_dict", ck)))
    vocab = SmilesVocab()
    itos = ck.get("vocab", ck.get("vocab_itos"))
    if isinstance(itos, dict) and "itos" in itos:
        vocab.itos = list(itos["itos"])
        vocab.stoi = dict(itos["stoi"])
    elif isinstance(itos, list):
        vocab.itos = list(itos)
        vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    net = CopyEditV3(len(vocab), dropout=0.0).to(dev)
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net, vocab


def _load_dreams_adapter_v2(
    ckpt_path: Path, dev: torch.device
) -> DreaMSCrossMassAdapterV2:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck))
    net = DreaMSCrossMassAdapterV2(1024, 1536, dropout=0.0).to(dev)
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


def _parse_ion_mode(val) -> int:
    s = str(val or "").strip().lower()
    if s in ("neg", "negative", "-", "-1", "n") or s.endswith("-"):
        return -1
    if s in ("pos", "positive", "+", "1", "p") or s.endswith("+"):
        return 1
    return 0


def modified_cosine_002da(
    mz1: np.ndarray,
    int1: np.ndarray,
    pmz1: float,
    mz2: np.ndarray,
    int2: np.ndarray,
    pmz2: float,
    tol: float = 0.02,
) -> tuple[float, int]:
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0
    ok1 = (mz1 >= 40.0) & (mz1 <= pmz1 + 0.5) & (int1 > 0)
    ok2 = (mz2 >= 40.0) & (mz2 <= pmz2 + 0.5) & (int2 > 0)
    m1, i1 = mz1[ok1], np.sqrt(int1[ok1])
    m2, i2 = mz2[ok2], np.sqrt(int2[ok2])
    if len(m1) == 0 or len(m2) == 0:
        return 0.0, 0
    if len(m1) > 80:
        top = np.argpartition(-i1, 80)[:80]
        m1, i1 = m1[top], i1[top]
    if len(m2) > 80:
        top = np.argpartition(-i2, 80)[:80]
        m2, i2 = m2[top], i2[top]
    n1 = float(np.linalg.norm(i1))
    n2 = float(np.linalg.norm(i2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0, 0
    i1 = i1 / n1
    i2 = i2 / n2
    dm = pmz1 - pmz2
    diff = m1[:, None] - m2[None, :]
    match = (np.abs(diff) <= tol) | (np.abs(diff - dm) <= tol)
    if not match.any():
        return 0.0, 0
    p_idx, q_idx = np.where(match)
    weights = i1[p_idx] * i2[q_idx]
    order = np.argsort(-weights)
    used1 = np.zeros(len(m1), dtype=bool)
    used2 = np.zeros(len(m2), dtype=bool)
    score = 0.0
    n_match = 0
    for idx in order:
        a, b = int(p_idx[idx]), int(q_idx[idx])
        if not used1[a] and not used2[b]:
            used1[a] = True
            used2[b] = True
            score += float(weights[idx])
            n_match += 1
    return score, n_match


@torch.inference_mode()
def run_phase_h14_c3_tail(
    work_dir: Path,
    test_parquet: Path,
    train_parquet: Path,
    dreams_dir: Path,
    adapter_v2_ckpt: Path,
    copyedit_v3_ckpt: Path,
    mol2spec_v2_ckpt: Path,
    sub_csv: Path,
    gate_rerank: float = 0.70,
    top_k_analogs: int = 5,
    n_samples: int = 192,
    c3_tail_k: int = 4,
    max_time_s: float = 1500.0,
    formula_override: dict[str, list[str]] | None = None,
) -> None:
    """Surgical zero-regression Class-3 CopyEdit-v3 tail injection on top of Phase H13 v4 (0.516).

    formula_override (H16): per-mid top-2 formula strings computed by the
    FormulaRerankerNet blend (Base Top-1 + FR Top-1). When provided, it replaces the
    Base-most-common Counter pick; missing mids fall back to the Base pick.
    """
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    sub_df = pd.read_csv(sub_csv)
    cur_lists: dict[str, list[str]] = {
        str(r.molecule_id): [s for s in str(r.smiles).split(";") if s]
        for r in sub_df.itertuples(index=False)
    }

    # 1. 100% Class-Blind Trigger: ONLY run on queries WITHOUT strong library match (< gate_rerank = 0.70)
    ev_path = work_dir / "frozen_candidate_evidence.parquet"
    locked_or_lib: set[str] = set()
    if ev_path.exists():
        ev = pd.read_parquet(ev_path)
        ev["mid"] = ev["molecule_id"].astype(str)
        lib_cols = [
            c
            for c in (
                "stage1_sim",
                "extlib_sim",
                "lib_sim",
                "best_lib_sim",
                "spectral_sim",
            )
            if c in ev.columns
        ]
        if lib_cols:
            max_lib = ev.groupby("mid")[lib_cols].max().max(axis=1)
            locked_or_lib = set(max_lib[max_lib >= gate_rerank].index.astype(str))
    target_mids = [m for m in cur_lists.keys() if m not in locked_or_lib]
    print(
        f"[H14-C3] Triggered on {len(target_mids)}/{len(cur_lists)} non-library queries (skipped {len(locked_or_lib)} >= {gate_rerank})",
        flush=True,
    )
    if not target_mids:
        return

    # 2. Load test spectra & embed with DreaMS (mean-pooled per molecule_id)
    test_df = pd.read_parquet(test_parquet)
    test_df["mid"] = test_df["molecule_id"].astype(str)
    spec_by_mid = {
        str(m): list(g.itertuples(index=False))
        for m, g in test_df[test_df["mid"].isin(target_mids)].groupby("mid", sort=False)
    }

    if str(dreams_dir) not in sys.path:
        sys.path.insert(0, str(dreams_dir))
    from dreams_minimal_model import embed_preprocessed, load_model, preprocess_spectrum

    q_x, q_mids, q_pmz, q_mode = [], [], [], []
    valid_mids = []
    for mid in target_mids:
        sps = spec_by_mid.get(mid, [])
        added = 0
        for sp in sps:
            mzs = np.asarray(sp.ms2_mzs, dtype=np.float32)
            ints = np.asarray(sp.ms2_normalized_intensities, dtype=np.float32)
            pmz = float(sp.precursor_mz)
            if len(mzs) == 0:
                continue
            q_x.append(preprocess_spectrum(mzs, ints, pmz))
            q_mids.append(mid)
            q_pmz.append(pmz)
            q_mode.append(
                _parse_ion_mode(
                    getattr(sp, "ionization_mode", None) or getattr(sp, "adduct", "")
                )
            )
            added += 1
        if added > 0:
            valid_mids.append(mid)
    if not q_x:
        return

    d_model = load_model(
        str(dreams_dir / "embedding_model_state_dict.pt"), device=str(dev)
    )
    q_embs_raw = embed_preprocessed(d_model, np.stack(q_x))
    del d_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Mean-pool query embeddings per molecule_id (matches Enveda180 pooled reference!)
    adapter = _load_dreams_adapter_v2(adapter_v2_ckpt, dev)
    q_raw_t = F.normalize(
        torch.as_tensor(q_embs_raw, dtype=torch.float32, device=dev), dim=-1
    )
    q_adp_t = adapter(q_raw_t)
    by_mid_r: dict[str, list[int]] = {}
    for ri, m in enumerate(q_mids):
        by_mid_r.setdefault(m, []).append(ri)

    q_raw_p, q_adp_p, q_pmz_p, q_mode_p = [], [], [], []
    for mid in valid_mids:
        rows = by_mid_r[mid]
        q_raw_p.append(F.normalize(q_raw_t[rows].mean(dim=0, keepdim=True), dim=-1))
        q_adp_p.append(F.normalize(q_adp_t[rows].mean(dim=0, keepdim=True), dim=-1))
        q_pmz_p.append(float(np.median([q_pmz[r] for r in rows])))
        q_mode_p.append(int(q_mode[rows[0]]))
    q_raw_use = torch.cat(q_raw_p, dim=0)
    q_adp_use = torch.cat(q_adp_p, dim=0)
    q_pmz_t = torch.as_tensor(q_pmz_p, dtype=torch.float32, device=dev).unsqueeze(1)
    q_mode_t = torch.as_tensor(q_mode_p, dtype=torch.int8, device=dev).unsqueeze(1)

    # 3. Stream Enveda180_DreaMS_embeddings.npy with 0.40*Raw + 0.60*AdapterV2 (same ion_mode + |dMass|<=120 Da)
    ref_emb_mmap = np.load(
        dreams_dir / "Enveda180_DreaMS_embeddings.npy", mmap_mode="r"
    )
    with open(dreams_dir / "Enveda180_DreaMS_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    ref_iks = meta["inchikey14"]
    ref_smis = meta["normalized_smiles"]
    ref_pmzs = np.asarray(meta["precursor_mz"], dtype=np.float32)
    mk = next((k for k in ["ionization_mode", "ion_mode", "adduct"] if k in meta), None)
    ref_modes = np.array([_parse_ion_mode(x) for x in meta[mk]], dtype=np.int8)

    k_raw = 350
    n_q = len(valid_mids)
    best_s = torch.full((n_q, k_raw), -1e9, device=dev)
    best_i = torch.full((n_q, k_raw), -1, dtype=torch.long, device=dev)
    for r0 in range(0, len(ref_emb_mmap), 50000):
        r1 = min(r0 + 50000, len(ref_emb_mmap))
        r_raw = F.normalize(
            torch.as_tensor(
                np.array(ref_emb_mmap[r0:r1], dtype=np.float32, copy=True), device=dev
            ),
            dim=-1,
        )
        r_adp = adapter(r_raw)
        sim = 0.40 * (q_raw_use @ r_raw.T) + 0.60 * (q_adp_use @ r_adp.T)
        rp = torch.as_tensor(
            ref_pmzs[r0:r1], dtype=torch.float32, device=dev
        ).unsqueeze(0)
        rm = torch.as_tensor(ref_modes[r0:r1], dtype=torch.int8, device=dev).unsqueeze(
            0
        )
        sim = sim.masked_fill((q_pmz_t - rp).abs() > 120.0, -1e9)
        sim = sim.masked_fill(q_mode_t != rm, -1e9)
        sc, idx = torch.topk(sim, k=min(k_raw, r1 - r0), dim=1)
        idx = idx + r0
        ms = torch.cat([best_s, sc], dim=1)
        mi = torch.cat([best_i, idx], dim=1)
        best_s, ord_ = torch.topk(ms, k=k_raw, dim=1)
        best_i = torch.gather(mi, dim=1, index=ord_)
    idx_np, sc_np = best_i.cpu().numpy(), best_s.cpu().numpy()
    del adapter, q_raw_t, q_adp_t, q_raw_use, q_adp_use
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Deduplicate Top-150 unique analogs per query by ik14
    top150_by_mid: dict[str, list[tuple[float, str, str]]] = {}
    needed_iks: set[str] = set()
    for qi, mid in enumerate(valid_mids):
        best_ik: dict[str, tuple[float, str, str]] = {}
        for rj, sv in zip(idx_np[qi], sc_np[qi]):
            if rj < 0 or sv < -1e5:
                continue
            ik = str(ref_iks[rj])[:14]
            s = str(ref_smis[rj])
            if not ik or ik == "nan" or not s or s == "nan" or "." in s:
                continue
            if ik not in best_ik or float(sv) > best_ik[ik][0]:
                best_ik[ik] = (float(sv), s, ik)
        top_list = sorted(best_ik.values(), key=lambda x: -x[0])[:150]
        top150_by_mid[mid] = top_list
        for _, _, ik in top_list:
            needed_iks.add(ik)
    print(
        f"[H14-C3] DreaMS+AdapterV2 retrieved Top-150 ({len(needed_iks):,} uniq ik14) in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 4. Exact 0.02 Da Modified Cosine Reranking -> Top-5 unique analogs per query!
    ref_specs: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {}
    if train_parquet.exists() and needed_iks:
        tr_pq = pq.read_table(
            str(train_parquet),
            columns=[
                "inchikey14",
                "precursor_mz",
                "ms2_mzs",
                "ms2_normalized_intensities",
            ],
        ).to_pandas()
        tr_pq["ik14"] = tr_pq["inchikey14"].astype(str).str[:14]
        tr_sub = tr_pq[tr_pq["ik14"].isin(needed_iks)]
        for ik14, grp in tr_sub.groupby("ik14", sort=False):
            rows = sorted(grp.itertuples(index=False), key=lambda x: -len(x.ms2_mzs))[
                :2
            ]
            ref_specs[ik14] = [
                (
                    np.asarray(x.ms2_mzs, dtype=np.float32),
                    np.asarray(x.ms2_normalized_intensities, dtype=np.float32),
                    float(x.precursor_mz),
                )
                for x in rows
            ]
        del tr_pq, tr_sub

    top5_analogs: dict[str, list[tuple[str, float]]] = {}
    for mid in valid_mids:
        q_sps = [
            (
                np.asarray(sp.ms2_mzs, dtype=np.float32),
                np.asarray(sp.ms2_normalized_intensities, dtype=np.float32),
                float(sp.precursor_mz),
            )
            for sp in spec_by_mid.get(mid, [])
            if len(sp.ms2_mzs) > 0
        ][:3]
        scored = []
        for b_sc, smi, ik in top150_by_mid[mid]:
            best_mc = 0.0
            for rmz, rint, rpmz in ref_specs.get(ik, []):
                for qmz, qint, qpmz in q_sps:
                    mc, nm = modified_cosine_002da(
                        qmz, qint, qpmz, rmz, rint, rpmz, tol=0.02
                    )
                    if nm >= 3 and mc > best_mc:
                        best_mc = mc
            scored.append((b_sc + 0.50 * best_mc, smi))
        scored.sort(key=lambda x: -x[0])
        # Parse exact mass for top_k_analogs
        out_a = []
        for _, s in scored:
            ma = Chem.MolFromSmiles(s)
            if ma is not None:
                can = Chem.MolToSmiles(ma, isomericSmiles=False, canonical=True)
                if can and "." not in can:
                    out_a.append((can, float(Descriptors.ExactMolWt(ma))))
            if len(out_a) >= top_k_analogs:
                break
        top5_analogs[mid] = out_a
    print(
        f"[H14-C3] Exact 0.02Da ModCos reranked Top-{top_k_analogs} analogs in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 5. CopyEdit-v3 Generation (Huong C: Anti-Copy-Collapse T=1.15 for dMass=0, T=0.95 cross-mass)
    ce_net, vocab = _load_copyedit_v3(copyedit_v3_ckpt, dev)
    gen_rows = []
    n_gen_mols = 0
    for mid in valid_mids:
        if (time.time() - t0) > max_time_s:
            print(
                f"[H14-C3] Hit time budget {max_time_s:.0f}s after {n_gen_mols}/{len(valid_mids)} mols — stopping generation cleanly.",
                flush=True,
            )
            break
        cur = cur_lists.get(mid, [])
        if not cur:
            continue
        existing_iks = {_ik14(s) for s in cur[:25]}

        # Non-oracle Top-2 predicted formulas: H16 FormulaRerankerNet blend override,
        # else the original Base-most-common pick from the current Top-5.
        fmap: dict[str, tuple[np.ndarray, float]] = {}
        if formula_override and mid in formula_override and formula_override[mid]:
            top_forms = list(formula_override[mid])[:2]
            for fs in top_forms:
                mv = _formula_str_to_elem_vec(fs)
                if mv is None:
                    top_forms = [f for f in top_forms if f != fs]
                    continue
                fmap[fs] = (mv, _formula_str_exact_mass(fs))
        else:
            fc = Counter()
            for s in cur[:5]:
                mc = Chem.MolFromSmiles(s)
                if mc is None:
                    continue
                fs = rdMolDescriptors.CalcMolFormula(mc)
                fc[fs] += 1
                if fs not in fmap:
                    fmap[fs] = (_mol_elem_vec(mc), float(Descriptors.ExactMolWt(mc)))
            top_forms = [f for f, _ in fc.most_common(2)]
        if not top_forms or not top5_analogs.get(mid):
            continue

        sps = spec_by_mid.get(mid, [])
        sp = max(sps, key=lambda x: len(x.ms2_mzs))
        p_arr, p_pad_arr = _featurize_peaks(
            np.asarray(sp.ms2_mzs, dtype=np.float32),
            np.asarray(sp.ms2_normalized_intensities, dtype=np.float32),
            float(sp.precursor_mz),
        )
        pk = torch.from_numpy(p_arr).unsqueeze(0).to(dev)
        ppad = torch.from_numpy(p_pad_arr).unsqueeze(0).to(dev)
        add_t = torch.tensor(
            [map_adduct_id(str(getattr(sp, "adduct", "")))],
            dtype=torch.long,
            device=dev,
        )
        inst_t = torch.tensor(
            [map_inst_id(str(getattr(sp, "instrument_type", "timsTOF")))],
            dtype=torch.long,
            device=dev,
        )
        ce_raw = getattr(sp, "collision_energy_ev", 25.0)
        ce_t = torch.tensor(
            [float(ce_raw) if pd.notna(ce_raw) else 25.0],
            dtype=torch.float32,
            device=dev,
        )
        has_df = torch.ones((1, 1), dtype=torch.float32, device=dev)

        freq_cnt: Counter = Counter()
        ik_to_smi: dict[str, str] = {}
        for fs in top_forms:
            tgt_e, tgt_m = fmap[fs]
            m_tgt_t = torch.tensor([tgt_m], dtype=torch.float32, device=dev)
            tol_m = max(0.015, tgt_m * 20e-6)
            for asmi, amass in top5_analogs[mid]:
                dm = tgt_m - amass
                if abs(dm) > 100.0:
                    continue
                ma = Chem.MolFromSmiles(asmi)
                if ma is None:
                    continue
                par_ids = vocab.encode(asmi, max_len=MAX_LEN, add_bos_eos=True)
                par_arr = np.full((1, MAX_LEN), PAD_ID, dtype=np.int64)
                par_arr[0, : len(par_ids)] = par_ids
                p_ids = torch.from_numpy(par_arr).to(dev)
                d_elem = (
                    torch.from_numpy((tgt_e - _mol_elem_vec(ma)).astype(np.float32))
                    .unsqueeze(0)
                    .to(dev)
                )
                d_mass = torch.tensor([dm], dtype=torch.float32, device=dev)
                temp = 1.15 if abs(dm) < 0.05 else 0.95
                gs_list = sample_parallel_v3(
                    ce_net,
                    vocab,
                    pk,
                    ppad,
                    p_ids,
                    add_t,
                    inst_t,
                    ce_t,
                    m_tgt_t,
                    d_mass,
                    d_elem,
                    has_df,
                    amp_dtype=amp_dtype,
                    n_samples=n_samples,
                    temperature=temp,
                    max_steps=96,
                )
                for gs in gs_list:
                    mg = Chem.MolFromSmiles(gs)
                    if mg is not None and "." not in gs:
                        if abs(float(Descriptors.ExactMolWt(mg)) - tgt_m) <= tol_m:
                            try:
                                ik = Chem.MolToInchiKey(mg)[:14]
                                if ik not in existing_iks:
                                    freq_cnt[ik] += 1
                                    if ik not in ik_to_smi:
                                        ik_to_smi[ik] = Chem.MolToSmiles(
                                            mg, isomericSmiles=False, canonical=True
                                        )
                            except Exception:
                                pass
        for ik, cnt in freq_cnt.most_common(16):
            gen_rows.append(
                {"molecule_id": mid, "ik14": ik, "smiles": ik_to_smi[ik], "freq": cnt}
            )
        n_gen_mols += 1

    del ce_net
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if not gen_rows:
        print(
            "[H14-C3] No novel generated candidates produced; keeping Phase H13 submission intact.",
            flush=True,
        )
        return

    # 6. Score novel generated candidates with Mol2Spec-v2 + Generation Consensus Frequency
    gen_df = pd.DataFrame(gen_rows)
    m2s_v2, kw_v2 = _load_m2s_ckpt(mol2spec_v2_ckpt, dev)
    q_v2_by_mid = _build_m2s_queries_res(
        test_df[test_df["mid"].isin(gen_df["molecule_id"].unique())],
        kw_v2["n_bins"],
        kw_v2["bin_da"],
    )
    uniq_g = gen_df["smiles"].unique().tolist()
    g_s2i, g_mfs = {}, []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for s, val in ex.map(_feat_v3_fast_worker, uniq_g, chunksize=64):
            if val is not None:
                g_s2i[s] = len(g_mfs)
                g_mfs.append(val)
    if g_mfs:
        g_h2 = _encode_m2s_h(m2s_v2, g_mfs, kw_v2["d_model"], dev, amp_dtype)
        _, _, g_c2 = _score_df_with_mol2spec(
            m2s_v2, g_h2, g_s2i, gen_df, q_v2_by_mid, dev, amp_dtype
        )
        gen_df["m2s_v2"] = np.nan_to_num(g_c2, nan=0.0)
    else:
        gen_df["m2s_v2"] = 0.0
    del m2s_v2
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Surgical Zero-Regression Tail Injection: 100% LOCK Ranks 1..(25-c3_tail_k) of Phase H13 (0.516)!
    n_injected_mols, n_injected_cands = 0, 0
    for mid, grp in gen_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        cur = cur_lists.get(mid_s, [])
        if not cur:
            continue
        max_f = max(int(grp["freq"].max()), 1)
        grp = grp.copy()
        grp["sel"] = 0.65 * grp["m2s_v2"] + 0.35 * (
            np.log1p(grp["freq"]) / np.log1p(max_f)
        )
        # Quality filter: only inject if Mol2Spec-v2 >= 0.05 or generated >= 2 times
        grp = grp[(grp["m2s_v2"] >= 0.05) | (grp["freq"] >= 2)].sort_values(
            "sel", ascending=False
        )
        if len(grp) == 0:
            continue
        keep_head = cur[: max(1, 25 - c3_tail_k)]
        seen = {_ik14(s) for s in keep_head}
        add_smis = []
        for r in grp.itertuples(index=False):
            if r.ik14 not in seen:
                seen.add(r.ik14)
                add_smis.append(str(r.smiles))
            if len(add_smis) >= c3_tail_k:
                break
        if add_smis:
            assembled = keep_head + add_smis
            for s in cur:
                ik = _ik14(s)
                if ik not in seen:
                    seen.add(ik)
                    assembled.append(s)
                if len(assembled) >= 25:
                    break
            cur_lists[mid_s] = assembled[:25]
            n_injected_mols += 1
            n_injected_cands += len(add_smis)

    out_rows = [
        {
            "molecule_id": str(r.molecule_id),
            "smiles": ";".join(cur_lists[str(r.molecule_id)][:25]),
        }
        for r in sub_df.itertuples(index=False)
    ]
    pd.DataFrame(out_rows).to_csv(sub_csv, index=False)
    print(
        f"[H14-C3] DONE in {time.time() - t0:.1f}s | generated for {n_gen_mols} mols | "
        f"injected {n_injected_cands} novel C3 cands into tail slots (22..25) of {n_injected_mols} mols -> {sub_csv}!",
        flush=True,
    )


def run_phase_h14_overlay(
    work_dir: Path,
    test_parquet: Path,
    train_parquet: Path,
    dreams_dir: Path,
    v7_ckpt: Path,
    mol2spec_v1_ckpt: Path,
    mol2spec_v2_ckpt: Path,
    neg_glacier_ckpts: list[tuple[Path, float]],
    adapter_v2_ckpt: Path,
    copyedit_v3_ckpt: Path,
    out_csv: Path,
    glacier_dir: Path | None = None,
    iceberg_dir: Path | None = None,
    ice_site: Path | None = None,
    pc_assets_dir: Path | None = None,
    pc_prior_dir: Path | None = None,
) -> None:
    # Stage 1: Exact Phase H13 v4 (LB 0.516)
    run_phase_h13_overlay(
        work_dir=work_dir,
        test_parquet=test_parquet,
        v7_ckpt=v7_ckpt,
        mol2spec_v1_ckpt=mol2spec_v1_ckpt,
        mol2spec_v2_ckpt=mol2spec_v2_ckpt,
        neg_glacier_ckpts=neg_glacier_ckpts,
        out_csv=out_csv,
        glacier_dir=glacier_dir,
        iceberg_dir=iceberg_dir,
        ice_site=ice_site,
        pc_assets_dir=pc_assets_dir,
        pc_prior_dir=pc_prior_dir,
        gate_lock_full=0.85,
        gate_rerank=0.70,
        pos_lock_k=3,
        alpha_pos=0.10,
        alpha_neg=0.35,
        neg_rk1_margin=0.10,
        top_k_outsiders=12,
        pc_tail_k=3,
    )
    # Stage 2: Safe Class-3 Triple-Fusion + CopyEdit-v3 Tail Injection (fallback = intact 0.516 H13!)
    try:
        run_phase_h14_c3_tail(
            work_dir=work_dir,
            test_parquet=test_parquet,
            train_parquet=train_parquet,
            dreams_dir=dreams_dir,
            adapter_v2_ckpt=adapter_v2_ckpt,
            copyedit_v3_ckpt=copyedit_v3_ckpt,
            mol2spec_v2_ckpt=mol2spec_v2_ckpt,
            sub_csv=out_csv,
            gate_rerank=0.70,
            top_k_analogs=5,
            n_samples=192,
            c3_tail_k=4,
            max_time_s=1500.0,
        )
    except Exception:
        import traceback

        traceback.print_exc()
        print(
            "[H14-C3] Stage 2 failed — keeping intact Phase H13 v4 (0.516) submission.csv!",
            flush=True,
        )
