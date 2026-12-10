"""Hướng 3A: Exact Delta-Formula-Matched Biotransformation / Organic Edit Enumerator (0 training, ~0.02s/mol!)
Complements CopyEdit-v3 neural generation by exhaustively enumerating ALL chemically valid sites for
1-step exact ΔFormula edits (e.g., +CH2 methylation/homologation, -CH2 demethylation, +O hydroxylation,
-O deoxygenation, -H2 dehydrogenation, +H2 hydrogenation, +H2O/-H2O, +C2H2O acetylation, +Cl/-H, +F/-H,
+O/-NH, +NH/-O, +CH2O methoxylation) when target_formula - analog_formula matches the rule's exact ΔFormula!

Zero-leak benchmark on the 37 MISSED pure de-novo Class 3 molecules using Triple-Fusion Top-10 analogs
+ Non-Oracle Top-2 predicted formulas!
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Exact ΔFormula tuple: (ΔC, ΔH, ΔN, ΔO, ΔF, ΔCl, ΔBr, ΔS, ΔP)
ELEM_Z = [6, 1, 7, 8, 9, 17, 35, 16, 15]


def _elem_tuple(mol: Chem.Mol) -> tuple[int, ...]:
    v = [0] * 9
    tot_h = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        tot_h += int(a.GetTotalNumHs())
        if z == 6: v[0] += 1
        elif z == 7: v[2] += 1
        elif z == 8: v[3] += 1
        elif z == 9: v[4] += 1
        elif z == 17: v[5] += 1
        elif z == 35: v[6] += 1
        elif z == 16: v[7] += 1
        elif z == 15: v[8] += 1
    v[1] = tot_h
    return tuple(v)


def _sub_tuple(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x - y for x, y in zip(a, b))


# Exact-ΔFormula SMARTS biotransformation & medicinal-chemistry edit rules:
# Maps exact ΔFormula tuple -> list of (rule_name, reaction_smarts)
EXACT_DF_RULES: dict[tuple[int, ...], list[tuple[str, str]]] = {
    # +CH2 (Methylation on O, N, C; or methylene insertion)
    (1, 2, 0, 0, 0, 0, 0, 0, 0): [
        ("O-methylation", "[O;H1:1]>>[O:1]C"),
        ("N-methylation", "[N;H1,H2:1]>>[N:1]C"),
        ("C-methylation_arom", "[c;H1:1]>>[c:1]C"),
        ("C-methylation_aliph", "[C;H1,H2,H3:1]>>[C:1]C"),
        ("CH2_insert_CC", "[C:1]-[C:2]>>[C:1]-C-[C:2]"),
        ("CH2_insert_CO", "[C:1]-[O:2]>>[C:1]-C-[O:2]"),
        ("CH2_insert_CN", "[C:1]-[N:2]>>[C:1]-C-[N:2]"),
    ],
    # -CH2 (Demethylation / chain shortening)
    (-1, -2, 0, 0, 0, 0, 0, 0, 0): [
        ("O-demethylation", "[O:1]-[CH3]>>[O:1]"),
        ("N-demethylation", "[N:1]-[CH3]>>[N:1]"),
        ("C-demethylation", "[c,C:1]-[CH3]>>[c,C:1]"),
        ("CH2_remove_CCC", "[C,c:1]-[CH2]-[C,c:2]>>[C,c:1]-[C,c:2]"),
        ("CH2_remove_CCO", "[C,c:1]-[CH2]-[O,N:2]>>[C,c:1]-[O,N:2]"),
    ],
    # +O (Hydroxylation / N-oxidation / S-oxidation / epoxidation)
    (0, 0, 0, 1, 0, 0, 0, 0, 0): [
        ("arom_hydroxylation", "[c;H1:1]>>[c:1]O"),
        ("aliph_hydroxylation", "[C;H1,H2,H3:1]>>[C:1]O"),
        ("S_oxidation", "[S;X2:1]>>[S:1]=O"),
        ("SO_oxidation", "[S;X3:1]=O>>[S:1](=O)=O"),
        ("ether_insert", "[C:1]-[C:2]>>[C:1]-O-[C:2]"),
    ],
    # -O (Deoxygenation / dehydroxylation / sulfoxide reduction)
    (0, 0, 0, -1, 0, 0, 0, 0, 0): [
        ("dehydroxylation", "[c,C:1]-[OH]>>[c,C:1]"),
        ("S_deoxygenation", "[S:1]=O>>[S:1]"),
        ("ether_collapse", "[C,c:1]-O-[C,c:2]>>[C,c:1]-[C,c:2]"),
    ],
    # -H2 (Dehydrogenation / alcohol->ketone / alkane->alkene)
    (0, -2, 0, 0, 0, 0, 0, 0, 0): [
        ("alkane_to_alkene", "[C;H1,H2,H3:1]-[C;H1,H2,H3:2]>>[C:1]=[C:2]"),
        ("alcohol_to_carbonyl", "[C;H1,H2:1]-[O;H1:2]>>[C:1]=[O:2]"),
        ("amine_to_imine", "[C;H1,H2:1]-[N;H1,H2:2]>>[C:1]=[N:2]"),
    ],
    # +H2 (Hydrogenation / ketone->alcohol / alkene->alkane)
    (0, 2, 0, 0, 0, 0, 0, 0, 0): [
        ("alkene_to_alkane", "[C:1]=[C:2]>>[C:1]-[C:2]"),
        ("carbonyl_to_alcohol", "[C:1]=[O:2]>>[C:1]-[O:2]"),
        ("imine_to_amine", "[C:1]=[N:2]>>[C:1]-[N:2]"),
    ],
    # +H2O (Hydration / ester/amide hydrolysis)
    (0, 2, 0, 1, 0, 0, 0, 0, 0): [
        ("alkene_hydration", "[C:1]=[C:2]>>[C:1](O)-[C:2]"),
        ("lactone_hydrolysis", "[C:1](=O)-[O:2]>>[C:1](=O)O.[O:2]"),
    ],
    # -H2O (Dehydration)
    (0, -2, 0, -1, 0, 0, 0, 0, 0): [
        ("dehydration", "[C;H1,H2:1]-[C:2]-[OH]>>[C:1]=[C:2]"),
    ],
    # +C2H2O (Acetylation)
    (2, 2, 0, 1, 0, 0, 0, 0, 0): [
        ("O-acetylation", "[O;H1:1]>>[O:1]C(=O)C"),
        ("N-acetylation", "[N;H1,H2:1]>>[N:1]C(=O)C"),
        ("C-acetylation", "[c;H1:1]>>[c:1]C(=O)C"),
    ],
    # -C2H2O (Deacetylation)
    (-2, -2, 0, -1, 0, 0, 0, 0, 0): [
        ("O-deacetylation", "[O:1]-C(=O)[CH3]>>[O:1]"),
        ("N-deacetylation", "[N:1]-C(=O)[CH3]>>[N:1]"),
    ],
    # +CH2O (Methoxylation / hydroxymethylation)
    (1, 2, 0, 1, 0, 0, 0, 0, 0): [
        ("arom_methoxylation", "[c;H1:1]>>[c:1]OC"),
        ("aliph_methoxylation", "[C;H1,H2:1]>>[C:1]OC"),
        ("hydroxymethylation", "[c,C,N;H1,H2:1]>>[c,C,N:1]CO"),
    ],
    # -CH2O (Demethoxylation)
    (-1, -2, 0, -1, 0, 0, 0, 0, 0): [
        ("demethoxylation", "[c,C:1]-O[CH3]>>[c,C:1]"),
        ("dehydroxymethylation", "[c,C:1]-[CH2]O>>[c,C:1]"),
    ],
    # +Cl -H (Chlorination)
    (0, -1, 0, 0, 0, 1, 0, 0, 0): [
        ("arom_chlorination", "[c;H1:1]>>[c:1]Cl"),
        ("aliph_chlorination", "[C;H1,H2,H3:1]>>[C:1]Cl"),
    ],
    # -Cl +H (Dechlorination)
    (0, 1, 0, 0, 0, -1, 0, 0, 0): [
        ("dechlorination", "[c,C:1]-Cl>>[c,C:1]"),
    ],
    # +F -H (Fluorination)
    (0, -1, 0, 0, 1, 0, 0, 0, 0): [
        ("arom_fluorination", "[c;H1:1]>>[c:1]F"),
        ("aliph_fluorination", "[C;H1,H2,H3:1]>>[C:1]F"),
    ],
    # -F +H (Defluorination)
    (0, 1, 0, 0, -1, 0, 0, 0, 0): [
        ("defluorination", "[c,C:1]-F>>[c,C:1]"),
    ],
    # +C2H4 (Ethylation / 2x CH2)
    (2, 4, 0, 0, 0, 0, 0, 0, 0): [
        ("O-ethylation", "[O;H1:1]>>[O:1]CC"),
        ("N-ethylation", "[N;H1,H2:1]>>[N:1]CC"),
        ("C-ethylation", "[c,C;H1,H2:1]>>[c,C:1]CC"),
    ],
    # -C2H4 (Deethylation)
    (-2, -4, 0, 0, 0, 0, 0, 0, 0): [
        ("O-deethylation", "[O:1]-CC>>[O:1]"),
        ("N-deethylation", "[N:1]-CC>>[N:1]"),
        ("C-deethylation", "[c,C:1]-[CH2][CH3]>>[c,C:1]"),
    ],
}

_COMPILED_RXNS: dict[tuple[int, ...], list[tuple[str, object]]] = {
    df_k: [(nm, AllChem.ReactionFromSmarts(sm)) for nm, sm in rules]
    for df_k, rules in EXACT_DF_RULES.items()
}


def enumerate_biotransforms(
    parent_smi: str,
    target_elem: tuple[int, ...],
    max_products: int = 128,
) -> list[tuple[str, str, str]]:
    """Exhaustively enumerate ALL chemically valid 1-step exact-ΔFormula products for (parent, target_elem).
    Returns list of (canonical_smiles, ik14, rule_name).
    """
    mol = Chem.MolFromSmiles(parent_smi)
    if mol is None:
        return []
    p_elem = _elem_tuple(mol)
    df = _sub_tuple(target_elem, p_elem)
    rules = _COMPILED_RXNS.get(df)
    if not rules:
        return []

    seen: set[str] = set()
    out: list[tuple[str, str, str]] = []
    for rname, rxn in rules:
        try:
            prods = rxn.RunReactants((mol,))
        except Exception:
            continue
        for p_tup in prods:
            pm = p_tup[0]
            try:
                Chem.SanitizeMol(pm)
                can = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                if not can or "." in can:
                    continue
                if _elem_tuple(pm) != target_elem:
                    continue
                ik = Chem.MolToInchiKey(pm)[:14]
                if ik not in seen:
                    seen.add(ik)
                    out.append((can, ik, rname))
                    if len(out) >= max_products:
                        return out
            except Exception:
                continue
    return out


def main():
    t0 = time.time()
    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [
        r for r in c3_dn.itertuples(index=False)
        if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])
    ]
    with open("/workspace/c2c3_dev/dreams_adpv2_modcos_top20.json") as f:
        top_map = json.load(f)

    hits = []
    total_prods = []
    for r in missed:
        mid = str(r.molecule_id)
        true_ik = str(r.inchikey14)[:14]
        sub = cf[cf["mid"] == mid].sort_values("sub_rk").head(5)
        fc, fmap = Counter(), {}
        for sc in sub["smiles"].astype(str):
            mc = Chem.MolFromSmiles(sc)
            if mc is None:
                continue
            fs = rdMolDescriptors.CalcMolFormula(mc)
            fc[fs] += 1
            if fs not in fmap:
                fmap[fs] = _elem_tuple(mc)
        top_forms = [f for f, _ in fc.most_common(2)]
        hs = top_map.get(mid, [])[:10]
        mol_prods = {}
        hit_info = None
        for fr, fs in enumerate(top_forms):
            tgt_e = fmap[fs]
            for ar, h in enumerate(hs):
                for can, ik, rname in enumerate_biotransforms(h["smi"], tgt_e):
                    mol_prods[ik] = can
                    if ik == true_ik and hit_info is None:
                        hit_info = f"F{fr+1}+Triple_r{ar+1}({rname}, tan={h['tan']:.2f})"
        total_prods.append(len(mol_prods))
        if hit_info:
            hits.append((mid, hit_info, len(mol_prods)))
            print(f"  [BIOTRANSFORM HIT!] {mid} via {hit_info} (total_enum={len(mol_prods)})", flush=True)

    print(
        f"\n=== HUONG 3A: EXACT BIOTRANSFORM ENUMERATION ({time.time()-t0:.2f}s total = {(time.time()-t0)/37:.3f}s/mol!) ===\n"
        f"  100% Non-Oracle Hits on 37 MISSED Pure De-Novo C3: {len(hits)}/37 ({100*len(hits)/37:.1f}%) | mean_enum={np.mean(total_prods):.1f}/mol",
        flush=True,
    )


if __name__ == "__main__":
    main()
