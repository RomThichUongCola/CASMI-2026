import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.train_gen_bf16 import (
    adduct_id,
    bin_spectrum,
    build_vocab,
    configure_cuda_memory_limit,
    conditioning_margin_loss,
    drop_peaks,
    encode_smiles,
    gpu_allocator_fraction,
    instrument_id,
    load_dataset,
    make_model,
    metadata_vector,
    split_keys,
    tokenize_smiles,
)


class TokenizerTest(unittest.TestCase):
    def test_two_letter_elements_are_single_tokens(self):
        self.assertEqual(tokenize_smiles("ClCBrSi"), ["Cl", "C", "Br", "Si"])
        self.assertEqual(
            tokenize_smiles("[Na+].[Se]"), ["[", "Na", "+", "]", ".", "[", "Se", "]"]
        )


class SpectrumTest(unittest.TestCase):
    def test_binning_normalizes_intensities(self):
        vec, precursor = bin_spectrum([50.0, 100.0], [1.0, 3.0], 250.0)
        self.assertEqual(vec.shape, (2000,))
        self.assertAlmostEqual(float(vec.sum()), 1.0, places=5)
        self.assertAlmostEqual(precursor, 0.25, places=5)


class MetadataTest(unittest.TestCase):
    def test_test_adduct_and_instrument_are_mapped(self):
        self.assertGreater(adduct_id("[M+Na]+"), 0)
        self.assertEqual(instrument_id("Bruker timsTOF"), 1)

    def test_metadata_vector_is_finite_and_bounded(self):
        vector = metadata_vector(250.0, 249.0, 40.0, "[M+H]+")
        self.assertEqual(vector.shape, (4,))
        self.assertTrue(np.isfinite(vector).all())
        self.assertAlmostEqual(float(vector[0]), 0.249, places=5)
        self.assertAlmostEqual(float(vector[1]), 0.4, places=5)


class EncodingTest(unittest.TestCase):
    def test_encoding_adds_boundary_tokens_and_truncates_body(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        ids = encode_smiles("CCOO", stoi, maxlen=5)
        self.assertEqual(ids, [1, 3, 3, 4, 2])

    def test_vocabulary_includes_special_and_two_letter_tokens(self):
        vocab = build_vocab(["ClC", "CBr"])
        self.assertEqual(vocab["<pad>"], 0)
        self.assertIn("Cl", vocab)
        self.assertIn("Br", vocab)

    def test_vocabulary_excludes_unobserved_tokens(self):
        vocab = build_vocab(["ClC", "CBr"])
        self.assertNotIn("Sb", vocab)
        self.assertNotIn("a", vocab)


class DatasetTest(unittest.TestCase):
    def test_load_dataset_aligns_pretrained_embeddings_after_filtering(self):
        frame = pd.DataFrame(
            [
                {
                    "key": "DROP",
                    "smiles": "CC",
                    "precursor_mz": 100.0,
                    "mz": [50.0],
                    "intensity": [1.0],
                },
                {
                    "key": "KEEP",
                    "smiles": "C",
                    "precursor_mz": 100.0,
                    "mz": [50.0],
                    "intensity": [1.0],
                },
            ]
        )
        embeddings = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parquet_path = root / "train.parquet"
            embedding_path = root / "embeddings.npy"
            frame.to_parquet(parquet_path)
            np.save(embedding_path, embeddings)

            data = load_dataset(
                parquet_path,
                maxlen=3,
                embeddings_path=embedding_path,
            )

        self.assertEqual(data.keys, ["KEEP"])
        self.assertEqual(data.embeddings.dtype, np.float16)
        np.testing.assert_array_equal(data.embeddings, embeddings[[1]])


class SplitTest(unittest.TestCase):
    def test_split_is_disjoint_and_deterministic(self):
        keys = [f"K{i}" for i in range(100)]
        train_a, val_a = split_keys(keys, seed=7, val_fraction=0.2)
        train_b, val_b = split_keys(keys, seed=7, val_fraction=0.2)
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertFalse(set(train_a) & set(val_a))
        self.assertGreaterEqual(len(val_a), 2)


class ModelTest(unittest.TestCase):
    def test_decoder_logits_match_target_shape(self):
        model = make_model(vocab_size=8, n_bins=32, d_model=16, layers=1, maxlen=8)
        logits = model(
            torch.randn(2, 32),
            torch.rand(2),
            torch.randint(3, 8, (2, 7)),
        )
        self.assertEqual(tuple(logits.shape), (2, 7, 8))

    def test_metadata_conditioning_has_the_same_shape(self):
        model = make_model(vocab_size=8, n_bins=32, d_model=16, layers=1, maxlen=8)
        logits = model(
            torch.randn(2, 32),
            torch.rand(2),
            torch.randint(3, 8, (2, 7)),
            metadata=torch.zeros(2, 4),
            adduct_ids=torch.ones(2, dtype=torch.long),
            instrument_ids=torch.ones(2, dtype=torch.long),
        )
        self.assertEqual(tuple(logits.shape), (2, 7, 8))

    def test_pretrained_spectrum_embedding_changes_decoder_logits(self):
        torch.manual_seed(0)
        model = make_model(
            vocab_size=8,
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            embedding_dim=8,
        )
        model.eval()
        spectrum = torch.randn(2, 32)
        precursor = torch.rand(2)
        target = torch.randint(3, 8, (2, 7))
        first = model(
            spectrum,
            precursor,
            target,
            embeddings=torch.zeros(2, 8),
        )
        second = model(
            spectrum,
            precursor,
            target,
            embeddings=torch.ones(2, 8),
        )
        self.assertEqual(tuple(first.shape), (2, 7, 8))
        self.assertFalse(torch.allclose(first, second))

    def test_pretrained_spectrum_embedding_is_scale_invariant(self):
        torch.manual_seed(0)
        model = make_model(
            vocab_size=8,
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            embedding_dim=8,
        )
        model.eval()
        spectrum = torch.randn(2, 32)
        precursor = torch.rand(2)
        target = torch.randint(3, 8, (2, 7))
        embedding = torch.randn(2, 8)
        first = model(
            spectrum,
            precursor,
            target,
            embeddings=embedding,
        )
        second = model(
            spectrum,
            precursor,
            target,
            embeddings=embedding * 100,
        )
        self.assertTrue(torch.allclose(first, second, atol=1e-6))

    def test_dreams_only_model_ignores_binned_spectrum(self):
        torch.manual_seed(0)
        model = make_model(
            vocab_size=8,
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            embedding_dim=8,
            use_binned_spectrum=False,
        )
        model.eval()
        spectrum = torch.randn(2, 32)
        embedding = torch.randn(2, 8)
        precursor = torch.rand(2)
        target = torch.randint(3, 8, (2, 7))
        first = model(
            spectrum,
            precursor,
            target,
            embeddings=embedding,
        )
        second = model(
            torch.randn_like(spectrum),
            precursor,
            target,
            embeddings=embedding,
        )
        self.assertTrue(torch.allclose(first, second, atol=1e-6))

    def test_dreams_only_model_requires_an_embedding(self):
        model = make_model(
            vocab_size=8,
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            embedding_dim=8,
            use_binned_spectrum=False,
        )
        with self.assertRaisesRegex(ValueError, "embedding"):
            model(
                torch.randn(2, 32),
                torch.rand(2),
                torch.randint(3, 8, (2, 7)),
            )

    def test_dreams_only_model_requires_an_embedding_projection(self):
        with self.assertRaisesRegex(ValueError, "embedding_dim"):
            make_model(
                vocab_size=8,
                n_bins=32,
                d_model=16,
                layers=1,
                maxlen=8,
                use_binned_spectrum=False,
            )

    def test_decoder_conditioning_reaches_every_target_position(self):
        torch.manual_seed(0)
        model = make_model(
            vocab_size=8,
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            decoder_conditioning=True,
        )
        model.eval()
        model.enc = torch.nn.Identity()
        spectrum = torch.randn(2, 32)
        precursor = torch.full((2,), 0.5)
        target = torch.randint(3, 8, (2, 7))
        first = model(
            spectrum,
            precursor,
            target,
            metadata=torch.zeros(2, 4),
        )
        second = model(
            spectrum,
            precursor,
            target,
            metadata=torch.ones(2, 4),
        )
        self.assertFalse(torch.allclose(first, second))

    def test_post_decoder_conditioning_survives_normalized_decoder_output(self):
        class ZeroDecoder(torch.nn.Module):
            def forward(self, hidden, memory, **kwargs):
                return torch.zeros_like(hidden)

        torch.manual_seed(0)
        model = make_model(
            vocab_size=8,
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            embedding_dim=8,
            decoder_conditioning=True,
            decoder_film=True,
            use_binned_spectrum=False,
        )
        model.eval()
        model.dec = ZeroDecoder()
        spectrum = torch.zeros(2, 32)
        precursor = torch.full((2,), 0.5)
        target = torch.randint(3, 8, (2, 7))

        first = model(
            spectrum,
            precursor,
            target,
            embeddings=torch.zeros(2, 8),
        )
        second = model(
            spectrum,
            precursor,
            target,
            embeddings=torch.ones(2, 8),
        )

        self.assertFalse(torch.allclose(first, second))

    def test_drop_peaks_keeps_rows_normalized(self):
        spectra = torch.rand(4, 32)
        spectra /= spectra.sum(dim=1, keepdim=True)
        out = drop_peaks(spectra, min_keep=0.25)
        self.assertEqual(tuple(out.shape), tuple(spectra.shape))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue((out >= 0).all())


class VramLimitTest(unittest.TestCase):
    def test_vram_limit_leaves_allocator_headroom(self):
        self.assertAlmostEqual(
            gpu_allocator_fraction(limit_gib=7.5, total_gib=12.0),
            0.625,
            places=6,
        )

    def test_vram_limit_rejects_a_cap_above_device_memory(self):
        with self.assertRaisesRegex(ValueError, "total"):
            gpu_allocator_fraction(limit_gib=13.0, total_gib=12.0)

    def test_cuda_limit_uses_an_indexed_device(self):
        properties = type("Properties", (), {"total_memory": 12 * 1024**3})()
        with (
            patch(
                "scripts.train_gen_bf16.torch.cuda.current_device", return_value=0
            ),
            patch(
                "scripts.train_gen_bf16.torch.cuda.get_device_properties",
                return_value=properties,
            ),
            patch(
                "scripts.train_gen_bf16.torch.cuda.set_per_process_memory_fraction"
            ) as set_fraction,
        ):
            fraction = configure_cuda_memory_limit(limit_gib=7.5)

        self.assertAlmostEqual(fraction, 0.625, places=6)
        set_fraction.assert_called_once_with(0.625, device=0)


class ConditioningLossTest(unittest.TestCase):
    def test_margin_penalizes_a_wrong_condition_that_fits_better(self):
        loss = conditioning_margin_loss(
            torch.tensor(2.0),
            torch.tensor(1.5),
            margin=0.5,
            weight=2.0,
        )
        self.assertAlmostEqual(float(loss), 4.0, places=6)

    def test_margin_is_zero_when_the_correct_condition_wins(self):
        loss = conditioning_margin_loss(
            torch.tensor(1.0),
            torch.tensor(2.5),
            margin=0.5,
            weight=2.0,
        )
        self.assertAlmostEqual(float(loss), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
