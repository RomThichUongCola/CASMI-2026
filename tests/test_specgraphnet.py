"""Unit tests for SpecGraphNet-v1 (runs locally in <5s, 0 Colab CU)."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import torch

from casmi.specgraphnet import (
    ADDUCT_VOCAB,
    ELEM_BIN_DIM,
    ELEM_DIM,
    FP_DIM,
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    MOL_FEAT_DIM,
    PEAK_RAW_DIM,
    SpecGraphNet,
    adduct_to_id,
    expand_mol_feat_torch,
    expand_peaks_torch,
    featurize_molecule,
    featurize_molecule_compact,
    featurize_spectrum,
    featurize_spectrum_compact,
)


class TestSpecGraphNet(unittest.TestCase):
    def test_adduct_aliases_and_vocab(self) -> None:
        self.assertEqual(len(ADDUCT_VOCAB), 14)
        for adduct in ("[M+CH2O2-H]-", "[M+HCOO]-", "[M+FA-H]-", "[M-H2O+H]+", "[M+H-H2O]+"):
            idx = adduct_to_id(adduct)
            self.assertGreater(idx, 0, f"Expected non-zero ID for {adduct}")
        self.assertEqual(adduct_to_id("[M+HCOO]-"), adduct_to_id("[M+CH2O2-H]-"))
        self.assertEqual(adduct_to_id("[M+H-H2O]+"), adduct_to_id("[M-H2O+H]+"))
        self.assertEqual(adduct_to_id("[UNKNOWN]+"), 0)

    def test_featurize_spectrum_and_molecule(self) -> None:
        spec = featurize_spectrum(
            mzs=[100.0, 150.5, 200.2, -5.0, float("nan")],
            intensities=[10.0, 100.0, 50.0, 20.0, 30.0],
            precursor_mz=301.1,
            neutral_mass=300.1,
            adduct="[M+HCOO]-",
            ce_ev=35.0,
            polarity="N",
        )
        self.assertEqual(spec["peaks"].shape, (MAX_PEAKS, PEAK_RAW_DIM))
        self.assertEqual(spec["meta"].shape, (META_DIM,))
        self.assertEqual(spec["peak_len"], 3)
        self.assertEqual(spec["adduct_id"], adduct_to_id("[M+CH2O2-H]-"))
        self.assertTrue(np.all(np.isfinite(spec["peaks"])))
        self.assertTrue(np.all(np.isfinite(spec["meta"])))

        mol = featurize_molecule("CC(=O)Oc1ccccc1C(=O)O")
        self.assertIsNotNone(mol)
        assert mol is not None
        self.assertEqual(mol["fp4096_bin"].shape, (FP_DIM,))
        self.assertEqual(mol["mol_feat"].shape, (MOL_FEAT_DIM,))
        self.assertEqual(mol["elem_target"].shape, (ELEM_DIM,))
        self.assertEqual(mol["elem_bin"].shape, (ELEM_BIN_DIM,))
        self.assertTrue(np.all(np.isfinite(mol["mol_feat"])))

    def test_compact_expand_parity(self) -> None:
        mzs = [100.0, 150.5, 200.2, 250.8]
        its = [10.0, 100.0, 50.0, 25.0]
        full_s = featurize_spectrum(mzs, its, 301.1, 300.1, "[M+HCOO]-", ce_ev=35.0, polarity="N")
        comp_s = featurize_spectrum_compact(mzs, its, 301.1, 300.1, "[M+HCOO]-", ce_ev=35.0, polarity="N")
        exp_peaks = expand_peaks_torch(
            torch.from_numpy(comp_s["peaks_mz_it"]).view(1, 1, MAX_PEAKS, 2),
            torch.from_numpy(comp_s["meta"]).view(1, 1, META_DIM),
            torch.tensor([[comp_s["peak_len"]]], dtype=torch.long),
        )[0, 0].numpy()
        self.assertLess(np.max(np.abs(exp_peaks - full_s["peaks"])), 1e-5)
        self.assertTrue(np.all(exp_peaks[comp_s["peak_len"] :] == 0.0))

        smi = "CC(=O)Oc1ccccc1C(=O)O"
        full_m = featurize_molecule(smi)
        comp_m = featurize_molecule_compact(smi)
        assert full_m is not None and comp_m is not None
        exp_mfeat, exp_fpbin = expand_mol_feat_torch(
            torch.from_numpy(comp_m["fp_count_u8"]).unsqueeze(0),
            torch.from_numpy(comp_m["maccs_desc_fp16"]).unsqueeze(0),
        )
        self.assertLess(np.max(np.abs(exp_mfeat[0].numpy() - full_m["mol_feat"])), 1e-3)
        self.assertTrue(np.array_equal(exp_fpbin[0].numpy(), full_m["fp4096_bin"]))

    def test_forward_backward_and_fp16_roundtrip(self) -> None:
        torch.manual_seed(42)
        model = SpecGraphNet(d_model=64, nhead=4, peak_layers=2, fusion_layers=1, mol_hidden=128, mol_blocks=1)
        b = 4
        peaks = torch.randn(b, MAX_SPECTRA, MAX_PEAKS, PEAK_RAW_DIM)
        meta = torch.randn(b, MAX_SPECTRA, META_DIM)
        adduct_id = torch.randint(0, len(ADDUCT_VOCAB), (b, MAX_SPECTRA))
        peak_len = torch.tensor([[10, 5, 0, 0], [20, 0, 0, 0], [15, 8, 12, 0], [30, 25, 10, 5]])
        spec_valid = torch.tensor(
            [
                [True, True, False, False],
                [True, False, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        )
        mol_feat = torch.randn(b, MOL_FEAT_DIM)
        fp_bin = (torch.rand(b, FP_DIM) > 0.95).float()
        elem_target = torch.rand(b, ELEM_DIM)
        elem_bin = (torch.rand(b, ELEM_BIN_DIM) > 0.5).float()

        out = model(peaks, meta, adduct_id, peak_len, spec_valid, mol_feat)
        losses = model.compute_losses(out, fp_bin, elem_target, elem_bin)
        self.assertTrue(torch.isfinite(losses["total"]))
        losses["total"].backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing grad for {name}")
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")
                self.assertGreater(param.grad.abs().sum().item(), 0.0, f"Zero grad for {name}")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "model_fp16.pt")
            fp16_sd = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
            torch.save({"state_dict": fp16_sd}, ckpt_path)
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model2 = SpecGraphNet(d_model=64, nhead=4, peak_layers=2, fusion_layers=1, mol_hidden=128, mol_blocks=1)
            model2.load_state_dict({k: v.float() for k, v in loaded["state_dict"].items()})
            model.eval()
            model2.eval()
            with torch.no_grad():
                out1 = model.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)["z_spec"]
                out2 = model2.encode_spectra(peaks, meta, adduct_id, peak_len, spec_valid)["z_spec"]
            self.assertLess((out1 - out2).abs().max().item(), 1e-2)


if __name__ == "__main__":
    unittest.main()
