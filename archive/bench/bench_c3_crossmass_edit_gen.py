"""Benchmark Option A2: Cross-Mass Exact-Mass Chemical Edit Generator on the 62 pure de-novo Class 3 molecules
(specifically measuring how many of the 37 MISSED pure de-novo C3 molecules are recovered!).

Uses exact RDKit SMARTS / graph edits matched to ΔMass = M_target - M_analog (+-0.015 Da):
  +CH2 / -CH2, +O / -O, +H2 / -H2, +H2O / -H2O, +F-H / -F+H, +Cl-H / -Cl+H, +Br-H / -Br+H,
  +CH2O / -CH2O, +C2H2O / -C2H2O, +CO / -CO, +NH / -NH, +HCl / -HCl, +C2H4 / -C2H4,
  +O-NH / +NH-O (O<->NH swap), +S-O / +O-S (S<->O swap), +CH2-O (O<->CH2), +N-CH / +CH-N!
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdChemReactions

RDLogger.DisableLog("rdApp.*")

# Exact-mass 1-step chemical transformations: (name, delta_mass, list_of_reaction_SMARTS)
TRANSFORMATIONS: list[tuple[str, float, list[str]]] = [
    ("+CH2", +14.015650, [
        "[C,N,O;!H0:1]>>[*:1]C",                    # C/N/O-methylation
        "[c;!H0:1]>>[c:1]C",                        # aromatic methylation
    ]),
    ("-CH2", -14.015650, [
        "[*:1]-[CH3]>>[*:1]",                       # demethylation
        "[*:1]-[CH2]-[*:2]>>[*:1]-[*:2]",           # chain shortening
    ]),
    ("+O", +15.994915, [
        "[C,c;!H0:1]>>[*:1]O",                      # hydroxylation
        "[N;H0;D3:1]>>[N+:1][O-]",                  # N-oxide
        "[S;D2:1]>>[S:1]=O",                        # sulfoxide
        "[C;!H0;D2,D3:1]-[C;!H0;D2,D3:2]>>[C:1]1O[C:2]1",  # epoxidation
    ]),
    ("-O", -15.994915, [
        "[*:1]-[OH]>>[*:1]",                        # dehydroxylation
        "[*:1]=O>>[*:1]",                           # deoxygenation (carbonyl -> CH2)
        "[*:1]-O-[*:2]>>[*:1]-[*:2]",               # ether -> single bond
    ]),
    ("+H2", +2.015650, [
        "[C:1]=[C:2]>>[C:1]-[C:2]",                 # alkene hydrogenation
        "[C:1]=[O:2]>>[C:1]-[O:2]",                 # carbonyl -> alcohol
        "[C:1]=[N:2]>>[C:1]-[N:2]",                 # imine -> amine
    ]),
    ("-H2", -2.015650, [
        "[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]",         # dehydrogenation
        "[C;!H0:1]-[O;!H0:2]>>[C:1]=[O:2]",         # alcohol -> carbonyl
        "[C;!H0:1]-[N;!H0:2]>>[C:1]=[N:2]",         # amine -> imine
    ]),
    ("+H2O", +18.010565, [
        "[C:1]=[C:2]>>[C:1]([OH])[C:2]",            # alkene hydration
        "[C:1](=O)-[O,N:2]>>[C:1](=O)O.[*:2]",      # hydrolysis (filtered if disconnected)
    ]),
    ("-H2O", -18.010565, [
        "[C;!H0:1]-[C:2]-[OH]>>[C:1]=[C:2]",        # dehydration
    ]),
    ("+F-H", +17.990578, [
        "[C,c;!H0:1]>>[*:1]F",                      # fluorination
    ]),
    ("-F+H", -17.990578, [
        "[*:1]-F>>[*:1]",                           # defluorination
    ]),
    ("+Cl-H", +33.961028, [
        "[C,c;!H0:1]>>[*:1]Cl",                     # chlorination
    ]),
    ("-Cl+H", -33.961028, [
        "[*:1]-Cl>>[*:1]",                          # dechlorination
    ]),
    ("+Br-H", +77.910513, [
        "[C,c;!H0:1]>>[*:1]Br",                     # bromination
    ]),
    ("-Br+H", -77.910513, [
        "[*:1]-Br>>[*:1]",                          # debromination
    ]),
    ("+CH2O", +30.010565, [
        "[C,c;!H0:1]>>[*:1]OC",                     # methoxylation
        "[C,c;!H0:1]>>[*:1]CO",                     # hydroxymethylation
    ]),
    ("-CH2O", -30.010565, [
        "[*:1]-O-[CH3]>>[*:1]",                     # demethoxylation
        "[*:1]-[CH2]-[OH]>>[*:1]",                  # loss of CH2OH
    ]),
    ("+C2H2O", +42.010565, [
        "[N,O;!H0:1]>>[*:1]C(=O)C",                 # N/O-acetylation
        "[c;!H0:1]>>[c:1]C(=O)C",                   # C-acetylation
    ]),
    ("-C2H2O", -42.010565, [
        "[N,O,c:1]-C(=O)-[CH3]>>[*:1]",             # deacetylation
    ]),
    ("+C2H4", +28.031300, [
        "[C,N,O,c;!H0:1]>>[*:1]CC",                 # ethylation
    ]),
    ("-C2H4", -28.031300, [
        "[*:1]-[CH2]-[CH3]>>[*:1]",                 # de-ethylation
    ]),
    ("+CO", +27.994915, [
        "[C,c,N,O;!H0:1]>>[*:1]C=O",                # formylation
    ]),
    ("-CO", -27.994915, [
        "[*:1]-C(=O)-[H]>>[*:1]",
        "[*:1]-C(=O)-[*:2]>>[*:1]-[*:2]",           # decarbonylation
    ]),
    ("+NH", +15.010899, [
        "[C,c;!H0:1]>>[*:1]N",                      # amination
    ]),
    ("-NH", -15.010899, [
        "[*:1]-[NH2]>>[*:1]",                       # deamination
    ]),
    ("+O-NH", +0.984016, [
        "[*:1]-[NH2]>>[*:1]O",                      # NH2 -> OH
        "[*:1]-[NH]-[*:2]>>[*:1]-O-[*:2]",          # NH -> O
    ]),
    ("+NH-O", -0.984016, [
        "[*:1]-[OH]>>[*:1]N",                       # OH -> NH2
        "[*:1]-O-[*:2]>>[*:1]-N-[*:2]",             # O -> NH
    ]),
    ("+N-CH", +0.995249, [
        "[c;H1:1]>>[n:1]",                          # CH -> N in aromatic ring
    ]),
    ("+CH-N", -0.995249, [
        "[n;H0;D2:1]>>[c:1]",                       # N -> CH in aromatic ring
    ]),
    ("+S-O", +15.977156, [
        "[O;D2:1]>>[S:1]",                          # O -> S
        "[O;D1:1]>>[S:1]",
    ]),
    ("+O-S", -15.977156, [
        "[S;D2:1]>>[O:1]",                          # S -> O
    ]),
    ("+Cl-F", +15.970450, [
        "[*:1]-F>>[*:1]Cl",                         # F -> Cl
    ]),
    ("+F-Cl", -15.970450, [
        "[*:1]-Cl>>[*:1]F",                         # Cl -> F
    ]),
    ("+CH2-O", -1.979265, [
        "[O;D2:1]>>[C:1]",                          # ether O -> CH2
        "[*:1]-[OH]>>[*:1]C",                       # OH -> CH3
    ]),
    ("+O-CH2", +1.979265, [
        "[*:1]-[CH3]>>[*:1]O",                      # CH3 -> OH
    ]),
    ("+CO2", +43.989829, [
        "[C,c;!H0:1]>>[*:1]C(=O)O",                 # carboxylation
    ]),
    ("-CO2", -43.989829, [
        "[*:1]-C(=O)-[OH]>>[*:1]",                  # decarboxylation
    ]),
    ("+C6H10O5", +162.052823, [
        "[O;!H0:1]>>[O:1]C1OC(CO)C(O)C(O)C1O",      # O-glucosylation
    ]),
    ("-C6H10O5", -162.052823, [
        "[O:1]-C1OC(CO)C(O)C(O)C1O>>[O:1]",         # deglycosylation
    ]),
]

COMPILED_RXNS = [
    (name, dm, [rdChemReactions.ReactionFromSmarts(s) for s in smarts_l])
    for name, dm, smarts_l in TRANSFORMATIONS
]


def apply_crossmass_edits(seed_list: list[tuple[str, float]], target_mass: float, tol_da: float = 0.015) -> dict[str, str]:
    out: dict[str, str] = {}
    for smi, m_seed in seed_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        dm = target_mass - m_seed
        for name, rxn_dm, rxns in COMPILED_RXNS:
            if abs(dm - rxn_dm) <= tol_da:
                for rxn in rxns:
                    try:
                        prods = rxn.RunReactants((mol,))
                    except Exception:
                        continue
                    for tup in prods:
                        pm = tup[0]
                        try:
                            Chem.SanitizeMol(pm)
                            psmi = Chem.MolToSmiles(pm, isomericSmiles=False, canonical=True)
                            if not psmi or "." in psmi:
                                continue
                            m2 = Chem.MolFromSmiles(psmi)
                            if m2 is None:
                                continue
                            if abs(float(Descriptors.ExactMolWt(m2)) - target_mass) <= tol_da:
                                ik = Chem.MolToInchiKey(m2)[:14]
                                if ik not in out:
                                    out[ik] = psmi
                        except Exception:
                            continue
    return out


def _fp_chunk(smis):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append((None, 0.0))
        else:
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros(1024, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append((arr, float(Descriptors.ExactMolWt(m))))
    return out


def main():
    t0 = time.time()
    gt = pd.read_parquet("/kaggle/input/casmi26-offline-pipeline-val/ground_truth.parquet")
    cf = pd.read_parquet("/workspace/c2c3_dev/clean502525_cand_features.parquet")
    tr = pd.read_parquet("/kaggle/input/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet")

    cf["mid"] = cf["molecule_id"].astype(str)
    cf["ik"] = cf["ik14"].astype(str).str[:14]
    c3_dn = gt[gt["subclass"] == "c3_pure_denovo_not_in_pc"].copy()
    missed = [r for r in c3_dn.itertuples(index=False) if str(r.inchikey14)[:14] not in set(cf[cf["mid"] == str(r.molecule_id)].sort_values("sub_rk").head(25)["ik"])]
    gt_iks = {str(r.inchikey14)[:14] for r in missed}

    # Exclude all clean-val keys from analog library (0% leak!)
    all_clean_iks = set(gt["inchikey14"].astype(str).str[:14])
    tr = tr[~tr["inchikey14"].astype(str).str[:14].isin(all_clean_iks)].reset_index(drop=True)

    q_fps, q_mass = [], []
    for r in missed:
        m = Chem.MolFromSmiles(str(r.smiles))
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        q_fps.append(arr)
        q_mass.append(float(Descriptors.ExactMolWt(m)))
    Q = np.stack(q_fps)
    Qp = Q.sum(axis=1)

    smis = tr["smiles"].astype(str).tolist()
    ch = max(1, len(smis) // 48)
    chunks = [smis[i : i + ch] for i in range(0, len(smis), ch)]
    fps, masses, valid_smis = [], [], []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res, chunk_s in zip(ex.map(_fp_chunk, chunks), chunks):
            for (arr, m), s in zip(res, chunk_s):
                if arr is not None:
                    fps.append(arr); masses.append(m); valid_smis.append(s)
    T = np.stack(fps).astype(np.float32)
    Tp = T.sum(axis=1)
    masses = np.array(masses, dtype=np.float64)

    # Top-20 cross-mass analogs per missed C3 molecule (oracle FP ceiling test for Option A2!)
    top_k = 20
    best_scores = np.full((len(missed), top_k), -1.0, dtype=np.float32)
    best_idx = np.zeros((len(missed), top_k), dtype=np.int64)
    for s in range(0, len(T), 30000):
        tb = T[s : s + 30000]
        tp = Tp[s : s + 30000]
        inter = Q @ tb.T
        tan = inter / np.maximum(Qp[:, None] + tp[None, :] - inter, 1.0)
        # Keep top_k from this block and merge
        k_loc = min(top_k, tan.shape[1])
        part = np.argpartition(-tan, k_loc - 1, axis=1)[:, :k_loc]
        sc_loc = np.take_along_axis(tan, part, axis=1)
        idx_loc = part + s
        comb_sc = np.concatenate([best_scores, sc_loc], axis=1)
        comb_idx = np.concatenate([best_idx, idx_loc], axis=1)
        top_m = np.argpartition(-comb_sc, top_k - 1, axis=1)[:, :top_k]
        best_scores = np.take_along_axis(comb_sc, top_m, axis=1)
        best_idx = np.take_along_axis(comb_idx, top_m, axis=1)

    rec = 0
    total_gen = 0
    hits = []
    for i, r in enumerate(missed):
        order = np.argsort(-best_scores[i])
        seeds = [(valid_smis[int(best_idx[i, j])], float(masses[int(best_idx[i, j])])) for j in order]
        gen = apply_crossmass_edits(seeds, q_mass[i], tol_da=0.015)
        total_gen += len(gen)
        gt_ik = str(r.inchikey14)[:14]
        if gt_ik in gen:
            rec += 1
            hits.append((str(r.molecule_id), round(float(best_scores[i, order[0]]), 3), len(gen)))
    print(f"[c3-genA2] Done in {time.time()-t0:.1f}s | Cross-Mass 1-Step Edits from Top-20 analogs:", flush=True)
    print(f"  Recovered {rec}/{len(missed)} MISSED pure de-novo C3 mols (mean {total_gen/len(missed):.1f} cands/mol)!", flush=True)
    print(f"  Hits: {hits}", flush=True)


if __name__ == "__main__":
    main()
