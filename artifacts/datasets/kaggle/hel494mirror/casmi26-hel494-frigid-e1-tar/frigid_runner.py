"""FRIGID + E1 on the competition test (reports/c3_design_v0.md 11.20). The notebook starts it in the background on the
second T4 once its own pipeline has written the lists, and merges whatever is finished by its deadline.

Per molecule, in the given order:
  1. its positive spectra whose adduct MIST knows (as in the E1 training data);
  2. each spectrum's subformula tree at 20 ppm from the given formula (the list's rank-1 formula), with MIST's own
     process_spec_file / get_output_dict, exactly the path that built the E1 training data; a formula with more than 1e7
     subformulas is skipped (MIST's enumeration would need > 7.7 GB);
  3. the encoder's probabilities averaged over the molecule's spectra, binarized at the encoder's validation threshold
     (one fingerprint per molecule: reports 11.11);
  4. FRIGID-base generation with the formula filter, the MassSpecGym benchmark settings and the frozen length model.
One JSON line per molecule, flushed when written: molecule_id, formula, ranked [smiles, count, mean similarity] (top 25),
n_gen / n_valid / n_match, fp_on, sim1, seconds. Molecules not started by the deadline are left out.
usage: python frigid_runner.py --test <test.parquet> --formulas <tsv: molecule_id, formula> --out <jsonl> --assets <dir>
       [--order <txt>] [--deadline <unix time>] [--limit N]"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch


def setup(assets):
    sys.path.insert(0, f'{assets}/frigid_src')
    os.environ.setdefault('HF_HUB_CACHE', f'{assets}/safes')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')


# competition adduct -> MIST ion (c3_panels.ADDUCT, the map the E1 data were built with)
ADDUCT = {'[M+H]+': '[M+H]+', '[M+Na]+': '[M+Na]+', '[M+K]+': '[M+K]+', '[M-H2O+H]+': '[M-H2O+H]+',
          '[M+NH4]+': '[M+NH4]+', '[M+H3N+H]+': '[M+NH4]+'}
FEAT_KW = dict(cls_type='ms1', inten_transform='float', inten_prob=0.1, remove_prob=0.5, max_peaks=10, magma_modulo=2048)
MAX_SUBSETS = 1e7


def norm_instr(s):
    s = str(s or '').lower()
    if 'orbitrap' in s or 'ft' in s:
        return 'Orbitrap'
    if 'tof' in s:
        return 'QTOF'
    return ''


class Spec:
    __slots__ = ('name', 'instrument', 'tree')

    def __init__(self, name, instrument, tree):
        self.name, self.instrument, self.tree = name, instrument, tree

    def get_spec_name(self, **kwargs):
        return self.name

    def get_instrument(self):
        return self.instrument


def make_featurizer(F, empty_dir):
    class MemPeakFormula(F.PeakFormula):
        """PeakFormula with the tree carried by the Spec (e1_lib.MemPeakFormula; gate G1 / G1s: identical features)."""

        def __init__(self):
            super().__init__(subform_folder=empty_dir, augment_data=False, **FEAT_KW)

        def _get_peak_dict(self, spec):
            tree = spec.tree
            if tree is None:
                return {}
            out = tree['output_tbl']
            frags, intens, ions = ([], [], []) if out is None else (out['formula'], out['ms2_inten'], out['ions'])
            d = {'frags': frags, 'intens': intens, 'ions': ions, 'root_form': tree['cand_form'], 'root_ion': tree['cand_ion']}
            if self.max_peaks is not None:
                order = np.argsort(list(d['intens']))[::-1][:min(len(d['intens']), self.max_peaks)]
                d['intens'] = np.array(list(d['intens']))[order].tolist()
                d['frags'] = np.array(d['frags'])[order].tolist()
                d['ions'] = np.array(d['ions'])[order].tolist()
            return d
    return MemPeakFormula()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True)
    ap.add_argument('--formulas', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--assets', required=True)
    ap.add_argument('--order', default='')
    ap.add_argument('--deadline', type=float, default=0.0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--encoder', default='e1.ckpt')
    ap.add_argument('--threshold', type=float, default=0.4)
    a = ap.parse_args()
    setup(a.assets)
    import tempfile

    import yaml
    from dlm.sampler import Sampler
    from dlm.utils.benchmark_utils import generate_with_formula_filter, load_token_model, normalize_formula
    from mist.data import featurizers as F
    from mist.models.checkpoint import load_mist_checkpoint
    from mist.utils import chem_utils as CU
    from mist.utils import spectra_utils as SU

    t_start = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = yaml.safe_load(open(f'{a.assets}/frigid_src/spec2mol_benchmark_msg.yaml'))
    gen, fpc, flt = cfg['generation'], cfg['fingerprint'], cfg['formula_filter']
    mist = load_mist_checkpoint(f'{a.assets}/{a.encoder}', device=dev)
    mist.eval()
    sampler = Sampler(f'{a.assets}/DLM.ckpt')
    token_model, token_features, is_ngb = load_token_model(f'{a.assets}/token_frozen.joblib')
    feat = make_featurizer(F, tempfile.mkdtemp(prefix='frigid_empty_'))
    print(json.dumps(dict(event='loaded', seconds=round(time.time() - t_start, 1), device=str(dev))), flush=True)

    T = pd.read_parquet(a.test)
    T = T[(T.ionization_mode == 'positive') & T.adduct.isin(list(ADDUCT))]
    forms = pd.read_csv(a.formulas, sep='\t').set_index('molecule_id').formula.to_dict()
    mols = [m for m in (open(a.order).read().split() if a.order else T.molecule_id.unique()) if m in forms]
    if a.limit:
        mols = mols[:a.limit]
    by_mol = {m: g for m, g in T.groupby('molecule_id')}
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(line)['molecule_id'] for line in open(a.out)}
    with open(a.out, 'a') as fo:
        for m in mols:
            if m in done or m not in by_mol:
                continue
            if a.deadline and time.time() > a.deadline:
                print(json.dumps(dict(event='deadline', left=len(mols) - len(done))), flush=True)
                break
            t0 = time.time()
            formula = normalize_formula(forms[m])
            rec = dict(molecule_id=m, formula=formula)
            try:
                dense = CU.formula_to_dense(formula)
                if float(np.prod(dense[dense > 0] + 1)) > MAX_SUBSETS:
                    raise ValueError('formula too large for MIST annotation')
                feats = []
                for r in by_mol[m].itertuples():
                    peaks = np.column_stack((np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)))
                    try:  # all peaks above the precursor -> empty array inside MIST (42 such spectra in the E1 build)
                        spec = SU.process_spec_file({'parentmass': float(r.precursor_mz)}, [(r.spectrum_id, peaks)])
                        tree = SU.get_output_dict(r.spectrum_id, spec, formula, 'ppm', 20.0, ADDUCT[r.adduct])
                    except ValueError:
                        continue
                    feats.append(feat.featurize(Spec(r.spectrum_id, norm_instr(r.instrument_type), tree), train_mode=False))
                if not feats:
                    raise ValueError('no usable positive spectrum')
                batch = F.PeakFormula.collate_fn(feats)
                batch = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                with torch.no_grad():
                    probs, _ = mist(batch)
                p = probs.float().mean(0).cpu().numpy()
                fp = (p >= a.threshold).astype(np.float32)
                ms, sims, n_gen, n_valid, n_match, _, last_valid, _ = generate_with_formula_filter(
                    sampler=sampler, fingerprint_array=fp, target_formula=formula, target_smiles=None,
                    n_required=flt['n_required'], max_attempts=flt['max_attempts'], batch_size=gen['batch_size'],
                    softmax_temp=gen['softmax_temp'], randomness=gen['randomness'], fp_bits=fpc['bits'],
                    fp_radius=fpc['radius'], token_model=token_model, token_features=token_features, is_ngboost=is_ngb,
                    sigma_lambda=3.0)
                agg = defaultdict(list)
                for s, v in zip(ms, sims):
                    agg[s].append(v)
                preds = sorted(([s, len(v), float(np.mean(v))] for s, v in agg.items()), key=lambda x: (x[1], x[2]), reverse=True)
                rec.update(n_spectra=len(feats), preds=preds[:25], n_gen=n_gen, n_valid=n_valid, n_match=n_match,
                           fp_on=int(fp.sum()), sim1=preds[0][2] if preds else 0.0)
            except Exception as e:  # noqa: BLE001
                rec.update(error=repr(e)[:300])
            rec['s'] = round(time.time() - t0, 2)
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
            done.add(m)
    print(json.dumps(dict(event='end', molecules=len(done), seconds=round(time.time() - t_start, 1))), flush=True)


if __name__ == '__main__':
    main()
