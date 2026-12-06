"""Reranker overlay v3: the list-level reorder rules evaluated in reports/reranker_criteria_v3.md, shared verbatim by the
offline bench simulation (src/rr_v3_eval.py) and the Kaggle overlay cell.

The reranker scores training-set structures about 0.34 SD lower than other candidates in the same list (they were both
truths and decoys in its training, the others are out of its distribution). The bench's truths are all outside the
training set, so there the offset only helps; on the hidden test's class 1 (truth = training structure) it hurts.
Modes (alpha = weight of z(reranker score) against z(-log rank), as in rr_deploy.rerank):
  none    : the submitted rule (rr_deploy.rerank)
  freeze  : training-structure candidates keep their slots; the other candidates are reordered among the other slots
  debias  : delta is added to the training candidates' z(score) before combining
  skiptop : lists whose current top-1 is a training structure are left unchanged, the others as 'none'
is_train: InChIKey first block (RDKit) of the candidate SMILES is in the training inchikey14 set (train_flags)."""
import numpy as np


def zs(x):
    x = np.asarray(x, np.float64)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-9 else 1.0)


def ik14(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def train_flags(smiles, train_ik14):
    return np.array([(k := ik14(s)) is not None and k in train_ik14 for s in smiles], bool)


def rerank_v3(smiles, scores, alpha, mode='none', is_train=None, delta=0.0):
    """Reorder a ranked SMILES list; returns a new list (stable; unchanged when scores is None or len < 2)."""
    smiles = list(smiles)
    if scores is None or len(smiles) < 2:
        return smiles
    n = len(smiles)
    tr = np.zeros(n, bool) if is_train is None else np.asarray(is_train, bool)
    if mode == 'skiptop' and tr[0]:
        return smiles
    base = zs(-np.log(np.arange(1, n + 1, dtype=np.float64)))
    zsc = zs(scores)
    if mode == 'debias':
        zsc = zsc + float(delta) * tr
    f = base + float(alpha) * zsc
    if mode == 'freeze':
        free = np.flatnonzero(~tr)
        order = np.arange(n)
        order[free] = free[np.argsort(-f[free], kind='stable')]
        return [smiles[i] for i in order]
    order = np.argsort(-f, kind='stable')
    return [smiles[i] for i in order]
