# casmi26-denovo-v3

De novo structure decoder for the CASMI 2026 competition: FPNet logits (the fold-safe FPNet's 10,226 bits) plus a molecular formula in, SMILES out.

- `denovo_v3.pt`: weights (half precision), token list, training step 62,500 (best held-out loss).
- `denovo_zstats.npz`: per-bit mean and standard deviation of the training-set logits (the decoder's input scaling).
- `denovo_model.py`: model, input scaling and sampler.

Training data: out-of-fold logits of the competition training structures (each structure scored by the fold-safe FPNet model that never saw it; `dmitriigluzdov/casmi26-fold-safe-fpnet`, `dmitriigluzdov/casmi26-identity-disjoint-validation-folds`), and natural-product structures from COCONUT (2026-11), LIPID MAPS and HMDB 5.0 (Wishart et al., HMDB 5.0, Nucleic Acids Research 2022; HMDB is for non-commercial use). The 250 panel natural products of `dmitriigluzdov/casmi26-natural-product-panel-benchmark` were left out of all training.

Private working dataset; competition data terms apply.
