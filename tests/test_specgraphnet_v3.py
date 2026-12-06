"""Unit tests for SpecGraphNet-v3 exact m/z mass-defect sensitivity, stereo-invariance, and forward/backward."""

from __future__ import annotations

import numpy as np
import torch

from casmi.specgraphnet_v3 import (
    FP_R2_DIM,
    FP_R3_DIM,
    MAX_PEAKS,
    MAX_SPECTRA,
    SpecGraphNetV3,
    expand_mol_feat_v3_torch,
    expand_peaks_v3_torch,
    featurize_molecule_v3,
    featurize_spectrum_v3,
)


def test_stereo_invariance() -> None:
    r_enantiomer = featurize_molecule_v3("C[C@H](O)c1ccccc1")
    s_enantiomer = featurize_molecule_v3("C[C@@H](O)c1ccccc1")
    assert r_enantiomer is not None and s_enantiomer is not None
    assert r_enantiomer["inchikey14"] == s_enantiomer["inchikey14"]
    assert np.array_equal(r_enantiomer["fp_r2_u8"], s_enantiomer["fp_r2_u8"])
    assert np.array_equal(r_enantiomer["fp_r3_pack"], s_enantiomer["fp_r3_pack"])
    assert np.array_equal(r_enantiomer["fp_ap_pack"], s_enantiomer["fp_ap_pack"])
    assert np.allclose(r_enantiomer["maccs_desc_fp16"], s_enantiomer["maccs_desc_fp16"], atol=0.0)


def test_mass_defect_sensitivity() -> None:
    # Exact CO loss (27.9949 Da) vs C2H4 loss (28.0313 Da) from precursor 300.1000
    s1 = featurize_spectrum_v3([272.1051], [1.0], 300.1000, 299.0927, "[M+H]+")
    s2 = featurize_spectrum_v3([272.0687], [1.0], 300.1000, 299.0927, "[M+H]+")
    p1 = expand_peaks_v3_torch(
        torch.from_numpy(s1["peaks_mz"]).view(1, 1, MAX_PEAKS),
        torch.from_numpy(s1["peaks_it_u16"]).view(1, 1, MAX_PEAKS),
        torch.from_numpy(s1["meta"]).view(1, 1, 6),
        torch.tensor([[s1["peak_len"]]]),
    )
    p2 = expand_peaks_v3_torch(
        torch.from_numpy(s2["peaks_mz"]).view(1, 1, MAX_PEAKS),
        torch.from_numpy(s2["peaks_it_u16"]).view(1, 1, MAX_PEAKS),
        torch.from_numpy(s2["meta"]).view(1, 1, 6),
        torch.tensor([[s2["peak_len"]]]),
    )
    diff = float((p1[0, 0, 0] - p2[0, 0, 0]).abs().max())
    assert diff > 0.03, f"Expected distinct mass-defect features, got diff={diff}"


def test_forward_backward_static_shape() -> None:
    net = SpecGraphNetV3(d_model=128, nhead=4, peak_layers=2, fusion_layers=1, mol_hidden=256, mol_blocks=2)
    b = 4
    mz = torch.rand(b, MAX_SPECTRA, MAX_PEAKS) * 500.0 + 50.0
    it = torch.randint(1, 65535, (b, MAX_SPECTRA, MAX_PEAKS), dtype=torch.int32).to(torch.uint16)
    meta = torch.rand(b, MAX_SPECTRA, 6)
    add = torch.randint(0, 5, (b, MAX_SPECTRA))
    plen = torch.full((b, MAX_SPECTRA), 32, dtype=torch.long)
    sv = torch.ones((b, MAX_SPECTRA), dtype=torch.bool)
    peaks = expand_peaks_v3_torch(mz, it, meta, plen)

    r2_u8 = torch.randint(0, 3, (b, FP_R2_DIM), dtype=torch.uint8)
    r3_pk = torch.randint(0, 255, (b, FP_R3_DIM // 8), dtype=torch.uint8)
    ap_pk = torch.randint(0, 255, (b, FP_R3_DIM // 8), dtype=torch.uint8)
    md = torch.randn(b, 186)
    mfeat, r2_bin, r3_bin = expand_mol_feat_v3_torch(r2_u8, r3_pk, ap_pk, md)

    out = net(peaks, meta, add, plen, sv, mfeat)
    fhash = torch.tensor([1, 1, 2, 3], dtype=torch.long)
    losses = net.compute_losses(out, r2_bin, r3_bin, torch.zeros(b, 11), torch.zeros(b, 6), formula_hash=fhash)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_packed_equals_dense() -> None:
    torch.manual_seed(0)
    net = SpecGraphNetV3(d_model=128, nhead=4, peak_layers=2, fusion_layers=1, mol_hidden=256, mol_blocks=2)
    net.eval()
    b = 4
    counts = [1, 3, 2, 6]
    mz = torch.rand(b, MAX_SPECTRA, MAX_PEAKS) * 500.0 + 50.0
    it = torch.randint(1, 65535, (b, MAX_SPECTRA, MAX_PEAKS), dtype=torch.int32).to(torch.uint16)
    meta = torch.rand(b, MAX_SPECTRA, 6)
    add = torch.randint(0, 5, (b, MAX_SPECTRA))
    plen = torch.full((b, MAX_SPECTRA), 24, dtype=torch.long)
    sv = torch.zeros((b, MAX_SPECTRA), dtype=torch.bool)
    for i, c in enumerate(counts):
        sv[i, :c] = True
    peaks = expand_peaks_v3_torch(mz, it, meta, plen)
    out_dense = net.encode_spectra(peaks, meta, add, plen, sv)

    m_pack = 16
    p_peaks = torch.zeros((m_pack, MAX_PEAKS, 8), dtype=peaks.dtype)
    p_meta = torch.zeros((m_pack, 6), dtype=meta.dtype)
    p_add = torch.zeros((m_pack,), dtype=torch.long)
    p_plen = torch.zeros((m_pack,), dtype=torch.long)
    slot_idx = torch.full((b, MAX_SPECTRA), m_pack, dtype=torch.long)
    ptr = 0
    for i, c in enumerate(counts):
        p_peaks[ptr : ptr + c] = peaks[i, :c]
        p_meta[ptr : ptr + c] = meta[i, :c]
        p_add[ptr : ptr + c] = add[i, :c]
        p_plen[ptr : ptr + c] = plen[i, :c]
        slot_idx[i, :c] = torch.arange(ptr, ptr + c)
        ptr += c
    out_packed = net.encode_spectra_packed(p_peaks, p_meta, p_add, p_plen, slot_idx, sv)
    for key in ("z_spec", "fp_r2_logits", "fp_r3_logits", "elem_pred", "elem_bin_logits"):
        diff = float((out_dense[key] - out_packed[key]).abs().max())
        assert diff < 1e-5, f"{key} mismatch: {diff}"


def test_bucketed_equals_dense() -> None:
    torch.manual_seed(1)
    net = SpecGraphNetV3(d_model=128, nhead=4, peak_layers=2, fusion_layers=1, mol_hidden=256, mol_blocks=2)
    net.eval()
    b = 4
    lens_per_mol = [[12, 45], [31, 90, 127], [63], [18, 50, 110, 25]]
    mz = torch.rand(b, MAX_SPECTRA, 127) * 500.0 + 50.0
    it = torch.randint(1, 65535, (b, MAX_SPECTRA, 127), dtype=torch.int32).to(torch.uint16)
    meta = torch.rand(b, MAX_SPECTRA, 6)
    add = torch.randint(0, 5, (b, MAX_SPECTRA))
    plen = torch.zeros((b, MAX_SPECTRA), dtype=torch.long)
    sv = torch.zeros((b, MAX_SPECTRA), dtype=torch.bool)
    for i, ls in enumerate(lens_per_mol):
        for j, lv in enumerate(ls):
            plen[i, j] = lv
            sv[i, j] = True
    peaks = expand_peaks_v3_torch(mz, it, meta, plen)
    out_dense = net.encode_spectra(peaks, meta, add, plen, sv)

    caps = [(4, 31), (4, 63), (4, 127)]
    offsets = [0, 4, 8]
    b_pks = [torch.zeros((m, w, 8), dtype=peaks.dtype) for m, w in caps]
    b_mts = [torch.zeros((m, 6), dtype=meta.dtype) for m, _ in caps]
    b_ads = [torch.zeros((m,), dtype=torch.long) for m, _ in caps]
    b_pls = [torch.zeros((m,), dtype=torch.long) for m, _ in caps]
    ptrs = [0, 0, 0]
    slot_idx = torch.full((b, MAX_SPECTRA), 12, dtype=torch.long)
    for i, ls in enumerate(lens_per_mol):
        for j, lv in enumerate(ls):
            bi = 0 if lv <= 31 else (1 if lv <= 63 else 2)
            w = caps[bi][1]
            idx = ptrs[bi]
            b_pks[bi][idx] = peaks[i, j, :w]
            b_mts[bi][idx] = meta[i, j]
            b_ads[bi][idx] = add[i, j]
            b_pls[bi][idx] = lv
            slot_idx[i, j] = offsets[bi] + idx
            ptrs[bi] += 1
    buckets = [(b_pks[k], b_mts[k], b_ads[k], b_pls[k]) for k in range(3)]
    out_bkt = net.encode_spectra_bucketed(buckets, slot_idx, sv)
    for key in ("z_spec", "fp_r2_logits", "fp_r3_logits", "elem_pred", "elem_bin_logits"):
        diff = float((out_dense[key] - out_bkt[key]).abs().max())
        assert diff < 1e-5, f"bucketed {key} mismatch: {diff}"
