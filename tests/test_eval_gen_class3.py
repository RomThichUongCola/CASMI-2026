import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts.eval_gen_class3 import (
    _condition,
    _exact_mass,
    beam_search,
    beam_search_batch,
    evaluate,
)
from scripts.train_gen_bf16 import ADDUCTS, INSTRUMENTS, make_model


class PrecursorConditioningTest(unittest.TestCase):
    def test_exact_mass_uses_the_neutral_molecule(self):
        self.assertAlmostEqual(_exact_mass("CCO"), 46.0418648, places=6)
        self.assertIsNone(_exact_mass("C0"))

    def test_evaluate_passes_normalized_precursor_to_beam_search(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        config = {
            "vocab": stoi,
            "d_model": 16,
            "layers": 1,
            "maxlen": 8,
            "adducts": ADDUCTS,
            "instruments": INSTRUMENTS,
        }
        model = make_model(
            vocab_size=len(stoi),
            n_bins=2000,
            d_model=config["d_model"],
            layers=config["layers"],
            maxlen=config["maxlen"],
            n_adducts=len(ADDUCTS),
            n_instruments=len(INSTRUMENTS),
        )
        frame = pd.DataFrame(
            [
                {
                    "accession": "test",
                    "key14": "AAAAAAAAAAAAAA",
                    "precursor_mz": 250.0,
                    "neutral_mass": 249.0,
                    "adduct": "[M+H]+",
                    "instrument": "QTOF",
                    "ms2_mzs": [50.0, 100.0],
                    "ms2_it": [1.0, 0.5],
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "epoch1.pt"
            proxy = root / "proxy.parquet"
            torch.save({"model": model.state_dict(), "config": config}, checkpoint)
            frame.to_parquet(proxy)

            with patch("scripts.eval_gen_class3.beam_search", return_value=[]) as beam:
                evaluate(checkpoint, proxy, beam_width=1, maxlen=4)

        precursor_argument = beam.call_args.args[2]
        self.assertAlmostEqual(precursor_argument, 0.25, places=6)

    def test_evaluate_counts_only_first_25_unique_candidates(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3}
        config = {
            "vocab": stoi,
            "d_model": 16,
            "layers": 1,
            "maxlen": 8,
            "adducts": ADDUCTS,
            "instruments": INSTRUMENTS,
        }
        model = make_model(
            vocab_size=len(stoi),
            n_bins=2000,
            d_model=config["d_model"],
            layers=config["layers"],
            maxlen=config["maxlen"],
            n_adducts=len(ADDUCTS),
            n_instruments=len(INSTRUMENTS),
        )
        frame = pd.DataFrame(
            [
                {
                    "accession": "test",
                    "key14": "KEY25",
                    "precursor_mz": 250.0,
                    "neutral_mass": 249.0,
                    "adduct": "[M+H]+",
                    "instrument": "QTOF",
                    "ms2_mzs": [50.0],
                    "ms2_it": [1.0],
                }
            ]
        )
        generated = [f"C{i}" for i in range(26)]
        keys = [f"KEY{i}" for i in range(25)] + ["KEY25"]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "epoch1.pt"
            proxy = root / "proxy.parquet"
            torch.save({"model": model.state_dict(), "config": config}, checkpoint)
            frame.to_parquet(proxy)

            with (
                patch("scripts.eval_gen_class3.beam_search", return_value=generated),
                patch("scripts.eval_gen_class3._key14", side_effect=keys),
            ):
                result = evaluate(checkpoint, proxy, beam_width=1, maxlen=4)

        self.assertEqual(result["rows"][0]["n_valid"], 25)
        self.assertIsNone(result["rows"][0]["rank"])
        self.assertEqual(result["recall25"], 0.0)

    def test_evaluate_reports_candidate_mass_error(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3}
        config = {
            "vocab": stoi,
            "d_model": 16,
            "layers": 1,
            "maxlen": 8,
            "adducts": ADDUCTS,
            "instruments": INSTRUMENTS,
        }
        model = make_model(
            vocab_size=len(stoi),
            n_bins=2000,
            d_model=config["d_model"],
            layers=config["layers"],
            maxlen=config["maxlen"],
            n_adducts=len(ADDUCTS),
            n_instruments=len(INSTRUMENTS),
        )
        frame = pd.DataFrame(
            [
                {
                    "accession": "test",
                    "key14": "KEY",
                    "precursor_mz": 47.0491,
                    "neutral_mass": 46.0419,
                    "adduct": "[M+H]+",
                    "instrument": "QTOF",
                    "ms2_mzs": [30.0],
                    "ms2_it": [1.0],
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "epoch1.pt"
            proxy = root / "proxy.parquet"
            torch.save({"model": model.state_dict(), "config": config}, checkpoint)
            frame.to_parquet(proxy)

            with (
                patch(
                    "scripts.eval_gen_class3.beam_search",
                    return_value=["CCC", "CCO"],
                ),
                patch(
                    "scripts.eval_gen_class3._key14",
                    side_effect=["OTHER", "KEY"],
                ),
            ):
                result = evaluate(checkpoint, proxy, beam_width=2, maxlen=4)

        row = result["rows"][0]
        self.assertAlmostEqual(row["min_mass_error_da"], 0.0, places=4)
        self.assertEqual(row["n_mass_within_0_1da"], 1)
        self.assertEqual(result["mass_within_0_1da"], 1)

    def test_evaluate_passes_pretrained_embedding_for_each_query(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3}
        config = {
            "vocab": stoi,
            "d_model": 16,
            "layers": 1,
            "maxlen": 8,
            "adducts": ADDUCTS,
            "instruments": INSTRUMENTS,
            "embedding_dim": 8,
        }
        model = make_model(
            vocab_size=len(stoi),
            n_bins=2000,
            d_model=config["d_model"],
            layers=config["layers"],
            maxlen=config["maxlen"],
            n_adducts=len(ADDUCTS),
            n_instruments=len(INSTRUMENTS),
            embedding_dim=config["embedding_dim"],
        )
        frame = pd.DataFrame(
            [
                {
                    "accession": "test",
                    "key14": "KEY",
                    "precursor_mz": 250.0,
                    "neutral_mass": 249.0,
                    "adduct": "[M+H]+",
                    "instrument": "QTOF",
                    "ms2_mzs": [50.0],
                    "ms2_it": [1.0],
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "epoch1.pt"
            proxy = root / "proxy.parquet"
            embeddings = root / "embeddings.npy"
            torch.save({"model": model.state_dict(), "config": config}, checkpoint)
            frame.to_parquet(proxy)
            expected = torch.ones(1, config["embedding_dim"]).numpy()
            np.save(embeddings, expected)

            with patch("scripts.eval_gen_class3.beam_search", return_value=[]) as beam:
                evaluate(
                    checkpoint,
                    proxy,
                    beam_width=1,
                    maxlen=4,
                    embeddings_path=embeddings,
                )

        embedding_argument = beam.call_args.kwargs["embedding"]
        np.testing.assert_array_equal(embedding_argument, expected[0])

    def test_beam_search_runs_with_embedding_and_decoder_conditioning(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        itos = {index: token for token, index in stoi.items()}
        model = make_model(
            vocab_size=len(stoi),
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=4,
            embedding_dim=8,
            decoder_conditioning=True,
        )

        generated = beam_search(
            model,
            np.zeros(32, dtype=np.float32),
            0.25,
            np.zeros(4, dtype=np.float32),
            "[M+H]+",
            "QTOF",
            stoi,
            itos,
            width=2,
            maxlen=2,
            device=torch.device("cpu"),
            embedding=np.zeros(8, dtype=np.float32),
        )

        self.assertIsInstance(generated, list)

    def test_batched_beam_search_matches_independent_queries(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        itos = {index: token for token, index in stoi.items()}
        torch.manual_seed(7)
        model = make_model(
            vocab_size=len(stoi),
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=8,
            decoder_conditioning=True,
        )
        spectra = [
            np.zeros(32, dtype=np.float32),
            np.linspace(0.0, 1.0, 32, dtype=np.float32),
        ]
        precursors = [0.25, 0.40]
        metadata = [
            np.asarray([0.2, 0.1, 1.0, 1.0], dtype=np.float32),
            np.asarray([0.4, 0.2, 1.0, -1.0], dtype=np.float32),
        ]
        adducts = ["[M+H]+", "[M-H]-"]
        instruments = ["QTOF", "timsTOF"]
        device = torch.device("cpu")

        independent = [
            beam_search(
                model,
                spectrum,
                precursor,
                meta,
                adduct,
                instrument,
                stoi,
                itos,
                width=3,
                maxlen=4,
                device=device,
            )
            for spectrum, precursor, meta, adduct, instrument in zip(
                spectra,
                precursors,
                metadata,
                adducts,
                instruments,
            )
        ]
        batched = beam_search_batch(
            model,
            spectra,
            precursors,
            metadata,
            adducts,
            instruments,
            stoi,
            itos,
            width=3,
            maxlen=4,
            device=device,
        )

        self.assertEqual(batched, independent)

    def test_beam_search_runs_with_decoder_film(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        itos = {index: token for token, index in stoi.items()}
        model = make_model(
            vocab_size=len(stoi),
            n_bins=32,
            d_model=16,
            layers=1,
            maxlen=4,
            embedding_dim=8,
            decoder_conditioning=True,
            decoder_film=True,
            use_binned_spectrum=False,
        )

        generated = beam_search(
            model,
            np.zeros(32, dtype=np.float32),
            0.25,
            np.zeros(4, dtype=np.float32),
            "[M+H]+",
            "QTOF",
            stoi,
            itos,
            width=2,
            maxlen=2,
            device=torch.device("cpu"),
            embedding=np.zeros(8, dtype=np.float32),
        )

        self.assertIsInstance(generated, list)

    def test_dreams_only_conditioning_ignores_binned_spectrum(self):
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
        precursor = torch.full((1,), 0.25)
        metadata = torch.zeros(1, 4)
        adduct = torch.ones(1, dtype=torch.long)
        instrument = torch.ones(1, dtype=torch.long)
        embedding = torch.randn(8)

        first, _ = _condition(
            model,
            torch.randn(1, 32),
            precursor,
            metadata,
            adduct,
            instrument,
            embedding=embedding,
        )
        second, _ = _condition(
            model,
            torch.randn(1, 32),
            precursor,
            metadata,
            adduct,
            instrument,
            embedding=embedding,
        )

        self.assertTrue(torch.allclose(first, second, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
