"""Natural Product Scaffold Editor + Physical Fragment-Explanation Hybrid Reranker for Class 3.

Addresses the exact structural bottleneck of pure SMILES autoregressive decoders:
  1. Retrieves top structural Natural Product parents (`train NP + LOTUS/COCONUT/ChEBI` bank, strictly
     excluding exact truth) whose predicted Morgan-r2 probabilities & precursor mass delta match a known
     1-step / 2-step biosynthetic or medicinal modification (`±OH`, `±CH3`, `±OCH3`, `±COCH3`, `±H2`,
     `±H2O`, `CH2<->O/NH`, isomerization via `fragment_edit` MMPA swaps, or glycosidation).
  2. Performs O(1) exact-delta-mass lookups so ONLY edits whose mass change matches `target_mass - parent_mass`
     within `±15 ppm` are applied across chemically valid sites of each parent (~milliseconds per query!).
  3. Combines generated candidates from `Spec2MolGen` + `NPScaffoldEditor` and scores every candidate with:
       - `SpecCrossRanker` (neural peak<->substructure cross-attention + global embedding)
       - `frag_rescore.score_molecule` (physical <=2-bond cleavage MS2 explained-intensity fraction)
       - Normalized Rank / Score Fusion for zero-leak validation & Kaggle submission gating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from casmi import frag_rescore, fragment_edit

RDLogger.DisableLog("rdApp.*")

_AMU_H = 1.00782503207
_AMU_C = 12.0
_AMU_N = 14.0030740048
_AMU_O = 15.9949146196
_AMU_S = 31.97207100
_AMU_F = 18.99840322
_AMU_CL = 34.96885268

# Exact single-step chemical edits: (name, delta_exact_mass, edit_fn(rwmol) -> list[Chem.Mol])
# Focused on natural-product biosynthetic & analog transformations!


def _add_terminal_group(mol: Chem.Mol, smi_frag: str, atom_filter: Callable[[Chem.Atom], bool], max_sites: int = 8) -> list[Chem.Mol]:
    """Attach a univalent fragment (`OH`, `CH3`, `OCH3`, `C(=O)CH3`, `F`, `Cl`, `NH2`) to atoms with H >= 1."""
    frag = Chem.MolFromSmiles(smi_frag)
    if frag is None:
        return []
    out: list[Chem.Mol] = []
    # Deduplicate symmetry-equivalent attachment sites using canonical atom ranks!
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    seen_ranks: set[int] = set()
    candidates: list[int] = []
    for a in mol.GetAtoms():
        if a.GetTotalNumHs() >= 1 and atom_filter(a):
            rk = int(ranks[a.GetIdx()])
            if rk not in seen_ranks:
                seen_ranks.add(rk)
                candidates.append(a.GetIdx())
    for a_idx in candidates[:max_sites]:
        try:
            combo = Chem.CombineMols(mol, frag)
            rw = Chem.RWMol(combo)
            frag_attach = mol.GetNumAtoms()  # first atom of frag
            rw.AddBond(a_idx, frag_attach, Chem.BondType.SINGLE)
            prod = rw.GetMol()
            Chem.SanitizeMol(prod)
            out.append(prod)
        except Exception:
            continue
    return out


def _replace_terminal_group(mol: Chem.Mol, smi_pattern: str, smi_repl: str | None, max_sites: int = 8) -> list[Chem.Mol]:
    """Replace or strip (`smi_repl=None`) a terminal substituent SMARTS pattern."""
    pat = Chem.MolFromSmarts(smi_pattern)
    if pat is None:
        return []
    repl = Chem.MolFromSmiles(smi_repl) if smi_repl else None
    out: list[Chem.Mol] = []
    seen_smi: set[str] = set()
    matches = mol.GetSubstructMatches(pat)
    for match in matches[:max_sites]:
        try:
            # match[0] = anchor atom (kept), match[1:] = atoms of leaving terminal group
            rw = Chem.RWMol(mol)
            anchor = match[0]
            remove_set = sorted(set(match[1:]), reverse=True)
            for idx in remove_set:
                rw.RemoveAtom(idx)
            # Re-index anchor after removals
            new_anchor = anchor - sum(1 for r in remove_set if r < anchor)
            if repl is not None:
                n_cur = rw.GetNumAtoms()
                rw = Chem.RWMol(Chem.CombineMols(rw.GetMol(), repl))
                rw.AddBond(new_anchor, n_cur, Chem.BondType.SINGLE)
            prod = rw.GetMol()
            Chem.SanitizeMol(prod)
            Chem.RemoveStereochemistry(prod)
            cs = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
            if cs not in seen_smi:
                seen_smi.add(cs)
                out.append(prod)
        except Exception:
            continue
    return out


def _toggle_unsaturation(mol: Chem.Mol, add_h2: bool, max_sites: int = 8) -> list[Chem.Mol]:
    """Hydrogenate C=C/C=O -> CH-CH/CH-OH (+H2) or dehydrogenate (-H2)."""
    out: list[Chem.Mol] = []
    seen: set[str] = set()
    for b in mol.GetBonds():
        if len(out) >= max_sites:
            break
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetIsAromatic():
            continue
        if add_h2 and b.GetBondType() == Chem.BondType.DOUBLE:
            try:
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                prod = rw.GetMol()
                Chem.SanitizeMol(prod)
                cs = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
                if cs not in seen:
                    seen.add(cs)
                    out.append(prod)
            except Exception:
                continue
        elif (not add_h2) and b.GetBondType() == Chem.BondType.SINGLE and a1.GetTotalNumHs() >= 1 and a2.GetTotalNumHs() >= 1:
            try:
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                prod = rw.GetMol()
                Chem.SanitizeMol(prod)
                cs = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
                if cs not in seen:
                    seen.add(cs)
                    out.append(prod)
            except Exception:
                continue
    return out


def _swap_ch2_heteroatom(mol: Chem.Mol, from_z: int, from_min_h: int, to_z: int, max_sites: int = 8) -> list[Chem.Mol]:
    """Mutate a single atom (`CH2 <-> O`, `CH2 <-> NH`, `CH <-> N`, `O <-> NH`) for exact small deltas."""
    out: list[Chem.Mol] = []
    seen: set[str] = set()
    for a in mol.GetAtoms():
        if len(out) >= max_sites:
            break
        if a.GetAtomicNum() == from_z and a.GetTotalNumHs() >= from_min_h and not a.GetIsAromatic():
            try:
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(a.GetIdx()).SetAtomicNum(to_z)
                prod = rw.GetMol()
                Chem.SanitizeMol(prod)
                cs = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
                if cs not in seen:
                    seen.add(cs)
                    out.append(prod)
            except Exception:
                continue
    return out


@dataclass(frozen=True)
class EditOp:
    name: str
    delta_mass: float
    apply_fn: Callable[[Chem.Mol], list[Chem.Mol]]


NP_EDIT_OPS: tuple[EditOp, ...] = (
    # Oxidation / Hydroxylation / Epoxidation / Dehydrogenation
    EditOp("+O", _AMU_O, lambda m: _add_terminal_group(m, "O", lambda a: a.GetSymbol() == "C")),
    EditOp("-O", -_AMU_O, lambda m: _replace_terminal_group(m, "[#6][OX2H1]", None)),
    EditOp("+H2O", _AMU_O + 2 * _AMU_H, lambda m: []),  # covered by hydrate/ring-open swaps if needed
    EditOp("-H2O", -(_AMU_O + 2 * _AMU_H), lambda m: []),
    EditOp("+H2", 2 * _AMU_H, lambda m: _toggle_unsaturation(m, add_h2=True)),
    EditOp("-H2", -2 * _AMU_H, lambda m: _toggle_unsaturation(m, add_h2=False)),
    # Methylation / Demethylation / Methoxylation
    EditOp("+CH2", _AMU_C + 2 * _AMU_H, lambda m: _add_terminal_group(m, "C", lambda a: a.GetSymbol() in ("C", "O", "N"))),
    EditOp("-CH2", -(_AMU_C + 2 * _AMU_H), lambda m: _replace_terminal_group(m, "[#6,#7,#8;D2,D3,D4][CH3X4]", None)),
    EditOp("+OCH2", _AMU_O + _AMU_C + 2 * _AMU_H, lambda m: _add_terminal_group(m, "OC", lambda a: a.GetSymbol() == "C")),
    EditOp("-OCH2", -(_AMU_O + _AMU_C + 2 * _AMU_H), lambda m: _replace_terminal_group(m, "[#6][OX2][CH3]", None)),
    # Acetylation / Deacetylation & Ester/Carboxyl edits
    EditOp("+COCH2", 2 * _AMU_C + 2 * _AMU_H + _AMU_O, lambda m: _add_terminal_group(m, "C(=O)C", lambda a: a.GetSymbol() in ("O", "N", "C"))),
    EditOp("-COCH2", -(2 * _AMU_C + 2 * _AMU_H + _AMU_O), lambda m: _replace_terminal_group(m, "[OX2,NX3][CX3](=[OX1])[CH3]", None)),
    EditOp("+CO", _AMU_C + _AMU_O, lambda m: _add_terminal_group(m, "C=O", lambda a: a.GetSymbol() in ("C", "O", "N"))),
    EditOp("+CO2", _AMU_C + 2 * _AMU_O, lambda m: _add_terminal_group(m, "C(=O)O", lambda a: a.GetSymbol() in ("C", "O"))),
    EditOp("-CO2", -(_AMU_C + 2 * _AMU_O), lambda m: _replace_terminal_group(m, "[#6][CX3](=[OX1])[OX2H1]", None)),
    # Amination / Deamination & Atom Swaps
    EditOp("+NH", _AMU_N + _AMU_H, lambda m: _add_terminal_group(m, "N", lambda a: a.GetSymbol() == "C")),
    EditOp("-NH", -(_AMU_N + _AMU_H), lambda m: _replace_terminal_group(m, "[#6][NX3H2]", None)),
    EditOp("CH2->O", _AMU_O - (_AMU_C + 2 * _AMU_H), lambda m: _swap_ch2_heteroatom(m, 6, 2, 8)),
    EditOp("O->CH2", (_AMU_C + 2 * _AMU_H) - _AMU_O, lambda m: _swap_ch2_heteroatom(m, 8, 0, 6)),
    EditOp("OH<->NH2", (_AMU_N + 2 * _AMU_H) - (_AMU_O + _AMU_H), lambda m: _swap_ch2_heteroatom(m, 8, 1, 7)),
    EditOp("CH2->NH", (_AMU_N + _AMU_H) - (_AMU_C + 2 * _AMU_H), lambda m: _swap_ch2_heteroatom(m, 6, 2, 7)),
    EditOp("H->F", _AMU_F - _AMU_H, lambda m: _add_terminal_group(m, "F", lambda a: a.GetSymbol() == "C", max_sites=4)),
    EditOp("H->Cl", _AMU_CL - _AMU_H, lambda m: _add_terminal_group(m, "Cl", lambda a: a.GetSymbol() == "C", max_sites=4)),
    # Common glycosidation onto -OH/-NH: R-OH + C6H10O5 (pyranosyl C1 attached to O -> R-O-Hexose, +162.05282 Da)
    EditOp("+Hexose", 6 * _AMU_C + 10 * _AMU_H + 5 * _AMU_O, lambda m: _add_terminal_group(m, "C1OC(CO)C(O)C(O)C1O", lambda a: a.GetSymbol() in ("O", "N"), max_sites=4)),
    # Isomer swaps (0 Da): OH/OMe swap positions via fragment_edit, plus exact-mass identity isomer checks
)

# Precompute 2-step combinations ONLY for complementary distinct delta masses? Keep 1-step O(1) + 2-step small-delta!
_EDIT_DELTAS = np.array([op.delta_mass for op in NP_EDIT_OPS], dtype=np.float64)


class NPScaffoldEditor:
    """Fast FP-guided Natural Product scaffold retriever & exact-mass transformer."""

    def __init__(
        self,
        smiles_list: Sequence[str],
        iks_list: Sequence[str],
        masses: np.ndarray,
        fp_packed_u8: np.ndarray,  # [N, 512] packed 4096-bit Morgan-r2
        vocab: fragment_edit.FragmentVocabulary | None = None,
    ) -> None:
        self.smiles = np.asarray(smiles_list, dtype=object)
        self.iks = np.asarray(iks_list, dtype=object)
        self.masses = np.asarray(masses, dtype=np.float64)
        self.fp_packed = np.asarray(fp_packed_u8, dtype=np.uint8)
        self.vocab = vocab
        # Pre-compute unpacked float32 FP norm? On ~200-300K, unpacking on-demand inside a mass window [N_win] is < 2ms!
        self._max_abs_delta = float(np.max(np.abs(_EDIT_DELTAS))) + 0.05

    def find_best_parents(
        self,
        fp_probs: np.ndarray,
        target_mass: float,
        exclude_iks: set[str] | None = None,
        top_k: int = 16,
        window_da: float = 170.0,
    ) -> list[tuple[int, float, float]]:
        """Return [(db_idx, fp_sim, parent_mass)] matching reachable deltas (|dm| <= window_da)."""
        dm = target_mass - self.masses
        # Keep rows whose delta_mass falls within 0.05 Da of ANY known edit (or 0.0 Da for isomerization / MMPA!)
        in_win = np.abs(dm) <= window_da
        if not in_win.any():
            return []
        cand_idx = np.flatnonzero(in_win)
        dm_c = dm[cand_idx]
        # Fast vectorized check: matches any op delta within 0.05 Da OR |dm| <= 45 Da (covered by MMPA / 2-step!)
        op_near = np.min(np.abs(dm_c[:, None] - _EDIT_DELTAS[None, :]), axis=1) <= 0.05
        isom_or_mmpa = np.abs(dm_c) <= 45.0
        keep_mask = op_near | isom_or_mmpa
        cand_idx = cand_idx[keep_mask]
        if len(cand_idx) == 0:
            return []

        bits = np.unpackbits(self.fp_packed[cand_idx], axis=1).astype(np.float32)  # [M, 4096]
        fp_q = np.asarray(fp_probs, dtype=np.float32).ravel()
        sims = (bits @ fp_q) / (np.linalg.norm(bits, axis=1) + 1e-6)
        order = np.argsort(-sims)
        out: list[tuple[int, float, float]] = []
        seen_ik: set[str] = set(exclude_iks or ())
        for j in order:
            idx = int(cand_idx[j])
            ik = str(self.iks[idx])
            if ik in seen_ik:
                continue
            seen_ik.add(ik)
            out.append((idx, float(sims[j]), float(self.masses[idx])))
            if len(out) >= top_k:
                break
        return out

    def edit_for_query(
        self,
        fp_probs: np.ndarray,
        target_mass: float,
        exclude_iks: set[str] | None = None,
        top_parents: int = 16,
        max_out: int = 64,
        tol_ppm: float = 10.0,
    ) -> dict[str, str]:
        """Generate valid canonical SMILES keyed by ik14 within ±tol_ppm of `target_mass`."""
        tol_da = max(0.005, target_mass * (tol_ppm * 1e-6))
        parents = self.find_best_parents(fp_probs, target_mass, exclude_iks=exclude_iks, top_k=top_parents)
        out: dict[str, str] = {}
        excl = exclude_iks or set()

        for p_idx, _, p_mass in parents:
            if len(out) >= max_out:
                break
            p_smi = str(self.smiles[p_idx])
            p_mol = Chem.MolFromSmiles(p_smi)
            if p_mol is None:
                continue
            Chem.RemoveStereochemistry(p_mol)
            dm = target_mass - p_mass

            # 1. O(1)-filtered exact-delta biosynthetic edits
            for op in NP_EDIT_OPS:
                if abs(dm - op.delta_mass) > tol_da + 0.02:
                    continue
                for prod in op.apply_fn(p_mol):
                    try:
                        em = float(Descriptors.ExactMolWt(prod))
                        if abs(em - target_mass) > tol_da:
                            continue
                        Chem.RemoveStereochemistry(prod)
                        ik = Chem.MolToInchiKey(prod)[:14]
                        if not ik or ik in excl or ik in out:
                            continue
                        out[ik] = Chem.MolToSmiles(prod, isomericSmiles=False, canonical=True)
                        if len(out) >= max_out:
                            return out
                    except Exception:
                        continue

            # 2. If MMPA Natural-Product substituent vocab loaded & |dm| <= 45 Da, try context-aware swaps!
            if self.vocab is not None and abs(dm) <= 45.0:
                for fc in fragment_edit.derive_fragment_candidates(p_smi, target_mass, self.vocab, tol_da=tol_da, max_candidates=12):
                    m = Chem.MolFromSmiles(fc.smiles)
                    if m is None:
                        continue
                    Chem.RemoveStereochemistry(m)
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik and ik not in excl and ik not in out:
                        out[ik] = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
                        if len(out) >= max_out:
                            return out
        return out


def score_physical_fragments(
    specs_raw: list[tuple],
    cand_smiles: list[str],
    cache: dict | None = None,
) -> np.ndarray:
    """Wrap `casmi.frag_rescore.score_molecule` into [len(cand_smiles)] explained-intensity scores."""
    if not cand_smiles or not specs_raw:
        return np.zeros(len(cand_smiles), dtype=np.float64)
    frag_specs = []
    for mzs, its, prec, nm, add, ce, pol in specs_raw[:6]:
        mz_a = np.asarray(mzs, dtype=np.float64).ravel()
        it_a = np.asarray(its, dtype=np.float64).ravel()
        ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
        if not ok.any():
            continue
        mz_a, it_a = mz_a[ok], it_a[ok]
        it_a = it_a / max(1e-12, float(it_a.max()))
        frag_specs.append({
            "mz": mz_a,
            "it": it_a,
            "adduct": str(add),
            "prec": float(prec),
            "mode": 1 if "pos" in str(pol).lower() else -1,
        })
    scores = frag_rescore.score_molecule(frag_specs, cand_smiles, cache=cache)
    return np.asarray([0.0 if s is None else float(s) for s in scores], dtype=np.float64)


def _bank_mol_worker(sm: str):
    m = Chem.MolFromSmiles(sm)
    if m is None or m.GetNumHeavyAtoms() < 4:
        return None
    Chem.RemoveStereochemistry(m)
    ik = Chem.MolToInchiKey(m)[:14]
    cs = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    em = float(Descriptors.ExactMolWt(m))
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    fp = np.packbits(fpg.GetFingerprintAsNumPy(m).astype(np.uint8))
    return (cs, ik, em, fp)


def build_parent_bank_from_parquet(
    parquet_paths: Sequence[str],
    exclude_iks: set[str] | None = None,
    max_mols: int = 250000,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Load deduplicated SMILES/ik14/mass/packed-FP bank from NP parquets (strictly excluding `exclude_iks`)."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd

    excl = set(exclude_iks or ())
    raw_smis: list[str] = []
    seen_raw = set(excl)
    for p in parquet_paths:
        df = pd.read_parquet(p)
        ik_c = "inchikey14" if "inchikey14" in df.columns else "key"
        sm_c = "smiles" if "smiles" in df.columns else "normalized_smiles"
        for ik, sm in zip(df[ik_c].astype(str), df[sm_c].astype(str)):
            ik14 = ik[:14]
            if ik14 in seen_raw:
                continue
            seen_raw.add(ik14)
            raw_smis.append(sm)
            if len(raw_smis) >= int(max_mols * 1.05):
                break
        if len(raw_smis) >= int(max_mols * 1.05):
            break

    nw = min(10, os.cpu_count() or 2)
    with ProcessPoolExecutor(max_workers=nw) as ex:
        parsed = list(ex.map(_bank_mol_worker, raw_smis, chunksize=512))

    smis, iks, masses, fps = [], [], [], []
    seen = set(excl)
    for res in parsed:
        if res is None:
            continue
        cs, ik_c14, em, fp = res
        if ik_c14 in seen:
            continue
        seen.add(ik_c14)
        smis.append(cs); iks.append(ik_c14); masses.append(em); fps.append(fp)
        if len(smis) >= max_mols:
            break
    return smis, iks, np.asarray(masses, dtype=np.float64), np.stack(fps)
