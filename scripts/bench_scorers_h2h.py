"""Head-to-Head Offline Scorer Benchmark: sanpier_v1 vs popwenman_v80 vs bgunshui_v2 vs x1full vs SpecGraphNet-v2."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from torch import nn
from torch.nn import functional as F

from casmi.specgraphnet import (
    FP_DIM,
    MACCS_DIM,
    MAX_PEAKS,
    META_DIM,
    MOL_FEAT_DIM,
    SpecGraphNet,
    expand_peaks_torch,
    featurize_spectrum_compact,
)

RDLogger.DisableLog("rdApp.*")

KIT_ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+C2H4O2-H]-",
]
ADDUCT_DELTAS = {
    "[M+H]+": 1.007276466,
    "[M-H]-": -1.007276466,
    "[M+Na]+": 22.989220701,
    "[M+NH4]+": 18.033823154,
    "[M+K]+": 38.963158100,
    "[M+CH2O2-H]-": 44.998201246,
    "[M+Cl]-": 34.969401260,
    "[M-H2O+H]+": -17.003288233,
    "[M-2H2O+H]+": -35.013852932,
    "[M+C2H4O2-H]-": 59.013851310,
    "[M+CH3COO]-": 59.013851310,
}
_ELEM_LIST = ("C", "H", "O", "N", "S", "P", "F", "Cl", "Br", "I")


class SpectrumCandidateModel(nn.Module):
    """Exact copy of vt_kit_model.SpectrumCandidateModel used on Kaggle."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        d = cfg["width"]
        self.cfg = cfg
        self.register_buffer("freq", 2.0 ** torch.arange(10).float())
        self.peak = nn.Linear(44, d)
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(11, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(
            d, cfg["heads"], d * 4, cfg["dropout"], batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, cfg["embedding"])
        self.fp_head = nn.Linear(d, cfg["fp_bits"])
        self.molecule = nn.Sequential(
            nn.Linear(cfg["fp_bits"], 512),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(512, cfg["embedding"]),
        )

    def encode_spectra(self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor):
        a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], -1)
        tokens = self.peak(p)
        cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], 1)
        mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
        h = self.norm(self.transformer(tokens, src_key_padding_mask=mask))[:, 0]
        return F.normalize(self.spec_projection(h), dim=-1), torch.sigmoid(self.fp_head(h))

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.molecule(fp), dim=-1)


def kit_featurize_spectrum(mzs: Any, its: Any, precursor: float, max_peaks: int) -> tuple[np.ndarray, int]:
    mz = np.asarray(mzs, np.float32).ravel()
    it = np.asarray(its, np.float32).ravel()
    n = min(len(mz), len(it))
    mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return np.zeros((max_peaks, 4), np.float32), 0
    ix = np.argsort(-it, kind="stable")[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind="stable")]
    mz, it = mz[ix], it[ix]
    it = it / (it.max() or 1.0)
    out = np.zeros((max_peaks, 4), np.float32)
    out[: len(mz)] = np.stack(
        [mz / 1000.0, np.sqrt(it), np.log1p(100.0 * it) / np.log(101.0), (float(precursor) - mz) / 1000.0],
        axis=1,
    )
    return out, len(mz)


def kit_metadata(precursor: float, adduct: str, mode: str, ce: Any) -> tuple[np.ndarray, int]:
    try:
        a = np.atleast_1d(np.asarray(ce, float))
        a = a[np.isfinite(a) & (a > 0)]
        ev, known = (float(a.mean()), 1.0) if len(a) else (0.0, 0.0)
    except (ValueError, TypeError):
        ev, known = 0.0, 0.0
    m = str(mode).lower()
    pol = 1.0 if m in ("positive", "pos", "1", "+") else -1.0 if m in ("negative", "neg", "-1", "-") else (1.0 if str(adduct).endswith("+") else -1.0)
    add_id = KIT_ADDUCTS.index(adduct) + 1 if adduct in KIT_ADDUCTS else 0
    return np.array([float(precursor) / 1000.0, np.clip(ev, 0.0, 500.0) / 100.0, known, pol], np.float32), add_id


_W_T = None
_W_G2048 = None
_W_G4096 = None


def _init_worker() -> None:
    global _W_T, _W_G2048, _W_G4096
    _W_T = rdMolStandardize.TautomerEnumerator()
    _W_G2048 = GetMorganGenerator(radius=2, fpSize=2048)
    _W_G4096 = GetMorganGenerator(radius=2, fpSize=4096)


def _featurize_cand_worker(smiles: str) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None
    # SGN-v2 features (exact parity with src/casmi/specgraphnet.py)
    count_fp = _W_G4096.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    fp4096_bin = (count_fp > 0.0).astype(np.float32)
    maccs = np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)[:MACCS_DIM]
    counts = {el: 0 for el in _ELEM_LIST}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
        counts["H"] += atom.GetTotalNumHs()
    nC, nH, nO, nN = counts["C"], counts["H"], counts["O"], counts["N"]
    dbe = nC - (nH + counts["F"] + counts["Cl"] + counts["Br"] + counts["I"]) / 2.0 + nN / 2.0 + 1.0
    chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    desc20 = np.array([
        Descriptors.ExactMolWt(mol) / 1000.0, Descriptors.MolLogP(mol) / 10.0, Descriptors.TPSA(mol) / 200.0,
        rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcNumRings(mol) / 10.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0, rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
        rdMolDescriptors.CalcNumHBD(mol) / 10.0, rdMolDescriptors.CalcNumHBA(mol) / 15.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0, mol.GetNumHeavyAtoms() / 100.0, dbe / 20.0,
        nO / max(nC, 1), nN / max(nC, 1), 1.0 if nN > 0 else 0.0, 1.0 if counts["S"] > 0 else 0.0,
        1.0 if counts["P"] > 0 else 0.0, 1.0 if counts["F"] > 0 else 0.0,
        1.0 if counts["Cl"] > 0 else 0.0, chiral / 15.0,
    ], dtype=np.float32)
    mol_feat = np.empty(MOL_FEAT_DIM, dtype=np.float32)
    mol_feat[:FP_DIM] = np.log1p(count_fp)
    mol_feat[FP_DIM : FP_DIM + MACCS_DIM] = maccs
    mol_feat[FP_DIM + MACCS_DIM :] = desc20
    np.nan_to_num(mol_feat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # Kit stereo-free tautomer-canonicalized 2048-bit FP
    mol_sf = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol_sf)
    mol_sf = _W_T.Canonicalize(mol_sf)
    kit_fp = _W_G2048.GetFingerprintAsNumPy(mol_sf).astype(np.float32)
    return kit_fp, mol_feat, fp4096_bin


def _parse_ce(val: Any) -> float | None:
    try:
        a = np.atleast_1d(np.asarray(val, float))
        a = a[np.isfinite(a) & (a > 0)]
        return float(a.mean()) if len(a) else None
    except Exception:
        return None


def _zs(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    out = np.full(len(x), -5.0, dtype=np.float64)
    if ok.sum() > 1:
        sd = float(x[ok].std()) or 1.0
        out[ok] = (x[ok] - float(x[ok].mean())) / sd
    return out


def _eval_scores(queries: list[dict[str, Any]], scores_per_q: list[np.ndarray]) -> dict[str, float]:
    mrr25 = top1 = top5 = rec25 = 0.0
    n = len(queries)
    for q, sc in zip(queries, scores_per_q):
        t_pos = q["true_pos"]
        order = np.argsort(-sc, kind="stable")
        rank = int(np.flatnonzero(order == t_pos)[0]) + 1
        if rank == 1:
            top1 += 1.0
        if rank <= 5:
            top5 += 1.0
        if rank <= 25:
            rec25 += 1.0
            mrr25 += 1.0 / rank
    return {
        "n": n,
        "mrr25": round(mrr25 / n, 5),
        "top1": round(top1 / n, 5),
        "top5": round(top5 / n, 5),
        "rec25": round(rec25 / n, 5),
    }


def build_queries(
    structures: pd.DataFrame,
    panel_keys: list[str],
    fold0_keys: list[str],
    train_path: Path,
    max_cands: int = 50,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(42)
    st_clean = structures.drop_duplicates("inchikey14").reset_index(drop=True)
    masses = st_clean["mono_mass"].to_numpy(dtype=np.float64)
    order = np.argsort(masses)
    masses = masses[order]
    keys_arr = st_clean["inchikey14"].astype(str).to_numpy()[order]
    smis_arr = st_clean["smiles"].astype(str).to_numpy()[order]
    forms_arr = st_clean["formula"].astype(str).to_numpy()[order]
    key_to_row = {k: i for i, k in enumerate(keys_arr)}

    target_keys = set(panel_keys) | set(fold0_keys)
    pf = pq.ParquetFile(train_path)
    cols = [
        "inchikey14", "ionization_mode", "adduct", "precursor_mz",
        "precursor_error_ppm", "num_peaks", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
    ]
    spec_map: dict[str, list[dict[str, Any]]] = {}
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        m = df["inchikey14"].isin(target_keys) & (df["num_peaks"] >= 3) & (df["precursor_error_ppm"].abs() <= 20.0)
        df = df.loc[m]
        for r in df.itertuples(index=False):
            delta = ADDUCT_DELTAS.get(str(r.adduct), 1.007276 if str(r.ionization_mode).lower().startswith("p") else -1.007276)
            spec_map.setdefault(str(r.inchikey14), []).append({
                "mz": r.ms2_mzs, "it": r.ms2_normalized_intensities,
                "prec": float(r.precursor_mz), "nm": float(r.precursor_mz) - delta,
                "adduct": str(r.adduct), "mode": str(r.ionization_mode),
                "ce": _parse_ce(r.collision_energy_ev),
            })

    def _make_set(q_keys: list[str], require_same_formula: bool) -> list[dict[str, Any]]:
        qs = []
        for k in q_keys:
            if k not in key_to_row or k not in spec_map:
                continue
            r_idx = key_to_row[k]
            qm, qf = float(masses[r_idx]), forms_arr[r_idx]
            tol = qm * 15e-6
            lo = int(np.searchsorted(masses, qm - tol, side="left"))
            hi = int(np.searchsorted(masses, qm + tol, side="right"))
            pool = [i for i in range(lo, hi) if i != r_idx and (not require_same_formula or forms_arr[i] == qf)]
            if len(pool) < 9:
                # Fallback to 15 ppm if same-formula count is small
                pool = [i for i in range(lo, hi) if i != r_idx]
            if len(pool) < 9:
                continue
            if len(pool) > max_cands - 1:
                pool = rng.choice(pool, size=max_cands - 1, replace=False).tolist()
            c_idx = [r_idx] + pool
            rng.shuffle(c_idx)
            t_pos = c_idx.index(r_idx)
            specs = spec_map[k]
            if len(specs) > 12:
                pick = np.linspace(0, len(specs) - 1, 12, dtype=int)
                specs = [specs[j] for j in pick]
            qs.append({
                "key": k,
                "cands": [smis_arr[i] for i in c_idx],
                "true_pos": t_pos,
                "spectra": specs,
            })
        return qs

    b1 = _make_set(panel_keys, require_same_formula=False)
    b2 = _make_set(fold0_keys, require_same_formula=True)
    return b1, b2


def main() -> None:
    t0 = time.time()
    out_dir = Path("artifacts/phase_a")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[h2h] device={dev}", flush=True)

    panel = pd.read_parquet("data/external/casmi26_panel/panel.parquet")
    structures = pd.read_parquet("data/external/casmi26_panel/casmi26-identity-disjoint-validation-folds/structures.parquet")
    panel_keys = panel["molecule"].astype(str).tolist()
    fold0_df = structures.loc[(structures["fold_identity"] == 0) & (~structures["inchikey14"].isin(set(panel_keys)))].head(450)
    fold0_keys = fold0_df["inchikey14"].astype(str).tolist()

    b1, b2 = build_queries(structures, panel_keys, fold0_keys, Path("data/raw/train.parquet"), max_cands=50)
    b2 = b2[:250]
    print(f"[h2h] Built Bench1(panel)={len(b1)} mols, Bench2(fold0-disjoint)={len(b2)} mols in {time.time()-t0:.1f}s", flush=True)

    # Deduplicate & featurize all unique candidate SMILES in parallel
    all_smiles = sorted({s for q in b1 + b2 for s in q["cands"]})
    smi_to_id = {s: i for i, s in enumerate(all_smiles)}
    n_smi = len(all_smiles)
    print(f"[h2h] Featurizing {n_smi} unique candidate SMILES...", flush=True)
    t_f = time.time()
    kit_fps = np.zeros((n_smi, 2048), dtype=np.float32)
    sgn_feats = np.zeros((n_smi, MOL_FEAT_DIM), dtype=np.float32)
    sgn_fps = np.zeros((n_smi, FP_DIM), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        for i, (kfp, mf, sfp) in enumerate(ex.map(_featurize_cand_worker, all_smiles, chunksize=128)):
            if kfp is not None:
                kit_fps[i], sgn_feats[i], sgn_fps[i] = kfp, mf, sfp
    print(f"[h2h] Featurized {n_smi} SMILES in {time.time()-t_f:.1f}s", flush=True)

    kit_models = {
        "sanpier_v1": (
            "artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/config.json",
            "artifacts/public_scorers/sanpier_v1/casmi_spectrum_model_v1/best_validation_model.pt",
        ),
        "popwenman_v80": (
            "artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/config_used.json",
            "artifacts/scorer_v80_output/casmi_spectrum_model_ours_v80/final_model.pt",
        ),
        "bgunshui_v2": (
            "artifacts/public_scorers/bgunshui_v2/config_used.json",
            "artifacts/public_scorers/bgunshui_v2/final_model.pt",
        ),
        "ishankarnick_x1full": (
            "artifacts/public_scorers/x1full/config_used.json",
            "artifacts/public_scorers/x1full/final_model.pt",
        ),
    }

    def _score_bench(queries: list[dict[str, Any]], tag: str) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
        raw_scores: dict[str, list[np.ndarray]] = {}
        t_kit_fps = torch.from_numpy(kit_fps).to(dev)
        for mname, (cfg_p, pt_p) in kit_models.items():
            ts = time.time()
            kc = json.loads(Path(cfg_p).read_text())
            net = SpectrumCandidateModel(kc).to(dev)
            net.load_state_dict(torch.load(pt_p, map_location=dev, weights_only=True)["state_dict"])
            net.eval()
            with torch.inference_mode():
                # Encode all unique candidates once!
                cz_list = []
                for st in range(0, n_smi, 1024):
                    cz_list.append(net.encode_molecules(t_kit_fps[st : st + 1024]))
                cand_z = torch.cat(cz_list, dim=0)
                q_scores = []
                for q in queries:
                    recs = [kit_featurize_spectrum(s["mz"], s["it"], s["prec"], kc["max_peaks"]) + kit_metadata(s["prec"], s["adduct"], s["mode"], s["ce"]) for s in q["spectra"]]
                    tx = torch.from_numpy(np.stack([r[0] for r in recs])).to(dev)
                    tl = torch.tensor([r[1] for r in recs], dtype=torch.long, device=dev)
                    tm = torch.from_numpy(np.stack([r[2] for r in recs])).to(dev)
                    ta = torch.tensor([r[3] for r in recs], dtype=torch.long, device=dev)
                    zq, pq = net.encode_spectra(tx, tl, tm, ta)
                    zq, pq = zq.mean(0), pq.mean(0)
                    cidx = torch.tensor([smi_to_id[s] for s in q["cands"]], dtype=torch.long, device=dev)
                    cf = t_kit_fps[cidx]
                    sc = ((cand_z[cidx] @ zq) / kc["temperature"] + kc["fp_score_weight"] * (cf @ pq) / kc["fp_bits"]).cpu().numpy().astype(np.float64)
                    q_scores.append(sc)
            raw_scores[mname] = q_scores
            print(f"[h2h {tag}] {mname} scored {len(queries)} mols in {time.time()-ts:.1f}s", flush=True)

        # Score SpecGraphNet-v2
        ts = time.time()
        sgn = SpecGraphNet().to(dev)
        sgn.load_state_dict({k: v.float() for k, v in torch.load("artifacts/specgraphnet_v2/specgraphnet_v2_fold0.pt", map_location=dev, weights_only=True)["state_dict"].items()}, strict=True)
        sgn.eval()
        t_sgn_feats = torch.from_numpy(sgn_feats).to(dev)
        t_sgn_fps = torch.from_numpy(sgn_fps).to(dev)
        with torch.inference_mode():
            cz_l = [sgn.encode_molecules(t_sgn_feats[st : st + 512]) for st in range(0, n_smi, 512)]
            cand_z = torch.cat(cz_l, dim=0)
            sc_cos_l, sc_fp_l, sc_comb_l = [], [], []
            for q in queries:
                recs = q["spectra"][:16]
                ns = len(recs)
                mz_it = np.zeros((1, ns, MAX_PEAKS, 2), dtype=np.float32)
                meta = np.zeros((1, ns, META_DIM), dtype=np.float32)
                add_id = np.zeros((1, ns), dtype=np.int64)
                plen = np.zeros((1, ns), dtype=np.int64)
                sval = np.ones((1, ns), dtype=bool)
                for si, s in enumerate(recs):
                    f = featurize_spectrum_compact(s["mz"], s["it"], s["prec"], s["nm"], s["adduct"], ce_ev=s["ce"], polarity=s["mode"])
                    mz_it[0, si], meta[0, si], add_id[0, si], plen[0, si] = f["peaks_mz_it"], f["meta"], f["adduct_id"], f["peak_len"]
                t_pk = expand_peaks_torch(torch.from_numpy(mz_it).to(dev), torch.from_numpy(meta).to(dev), torch.from_numpy(plen).to(dev))
                out = sgn.encode_spectra(t_pk, torch.from_numpy(meta).to(dev), torch.from_numpy(add_id).to(dev), torch.from_numpy(plen).to(dev), torch.from_numpy(sval).to(dev))
                z_spec, fp_prob = out["z_spec"][0], torch.sigmoid(out["fp_logits"])[0:1]
                cidx = torch.tensor([smi_to_id[s] for s in q["cands"]], dtype=torch.long, device=dev)
                sc_cos = (cand_z[cidx] @ z_spec).cpu().numpy().astype(np.float64)
                cf = t_sgn_fps[cidx]
                inter = (cf * fp_prob).sum(dim=-1)
                sc_fp = (inter / (cf.sum(dim=-1) + fp_prob.sum() - inter + 1e-6)).cpu().numpy().astype(np.float64)
                sc_cos_l.append(sc_cos)
                sc_fp_l.append(sc_fp)
                sc_comb_l.append(_zs(sc_cos) + 0.5 * _zs(sc_fp))
        raw_scores["sgn_v2_cos"] = sc_cos_l
        raw_scores["sgn_v2_fp"] = sc_fp_l
        raw_scores["sgn_v2"] = sc_comb_l
        print(f"[h2h {tag}] sgn_v2 scored {len(queries)} mols in {time.time()-ts:.1f}s", flush=True)

        # Single-model & Ensemble metrics
        metrics: dict[str, Any] = {"single": {}, "ensembles": {}, "corr": {}}
        for mname, ql in raw_scores.items():
            metrics["single"][mname] = _eval_scores(queries, ql)

        ens_specs = {
            "stage4_v1_v80": [("sanpier_v1", 0.5), ("popwenman_v80", 0.5)],
            "vt_0509_base (v2+x1full)": [("bgunshui_v2", 0.125), ("ishankarnick_x1full", 0.375)],
            "vt_3kit (v2+x1full+v80)": [("bgunshui_v2", 0.125), ("ishankarnick_x1full", 0.375), ("popwenman_v80", 0.15)],
            "vt_slot2 (v2+x1full+sgnv2)": [("bgunshui_v2", 0.125), ("ishankarnick_x1full", 0.375), ("sgn_v2", 0.25)],
            "vt_slot3 (v2+x1full+v80+sgnv2)": [("bgunshui_v2", 0.125), ("ishankarnick_x1full", 0.375), ("popwenman_v80", 0.15), ("sgn_v2", 0.25)],
            "all4_kit_equal": [("sanpier_v1", 0.25), ("popwenman_v80", 0.25), ("bgunshui_v2", 0.25), ("ishankarnick_x1full", 0.25)],
            "all4_kit+sgnv2_w015": [("sanpier_v1", 0.25), ("popwenman_v80", 0.25), ("bgunshui_v2", 0.25), ("ishankarnick_x1full", 0.25), ("sgn_v2", 0.15)],
        }
        for ename, terms in ens_specs.items():
            ql = []
            for qi in range(len(queries)):
                comb = np.zeros(len(queries[qi]["cands"]), dtype=np.float64)
                for mname, w in terms:
                    comb += w * _zs(raw_scores[mname][qi])
                ql.append(comb)
            metrics["ensembles"][ename] = _eval_scores(queries, ql)

        # Pairwise Pearson correlation on z-scored candidate scores
        m_keys = ["sanpier_v1", "popwenman_v80", "bgunshui_v2", "ishankarnick_x1full", "sgn_v2"]
        flat = {m: np.concatenate([_zs(x) for x in raw_scores[m]]) for m in m_keys}
        for m1 in m_keys:
            metrics["corr"][m1] = {m2: round(float(np.corrcoef(flat[m1], flat[m2])[0, 1]), 4) for m2 in m_keys}
        return raw_scores, metrics

    r1, m1 = _score_bench(b1, "bench1_panel")
    r2, m2 = _score_bench(b2, "bench2_fold0")

    report = {"bench1_panel": m1, "bench2_fold0": m2, "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "h2h_benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
