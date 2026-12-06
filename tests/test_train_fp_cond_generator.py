import tempfile
import unittest
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from scripts.train_fp_cond_generator import (
    FP_COND_ELEMENTS,
    FingerprintFormulaGenerator,
    beam_search_decode,
    binarize_posterior_rows,
    build_arg_parser,
    build_structure_dataset,
    calibrate_fingerprint_threshold_band,
    decode_sequence,
    density_query_band,
    encode_formula,
    evaluate_generated_candidates,
    evaluate_posterior_decoder,
    filter_formula_candidates,
    fit_generator_arrays,
    formula_descriptors,
    generate_oracle_fingerprint_candidates,
    generate_posterior_band_candidates,
    load_checkpoint,
    prepare_structure_tables,
    predict_spectrum_fingerprint_probabilities,
    rank_consensus_candidates,
    run_posterior_adaptation,
    run_spectrum_fp_calibration,
    run_oracle_evaluation,
    run_spectrum_evaluation,
    train_from_structure_artifacts,
)


class FingerprintFormulaGeneratorTest(unittest.TestCase):
    def test_encode_formula_uses_element_counts(self):
        vector = encode_formula("C6H6O")

        self.assertEqual(vector.shape, (len(FP_COND_ELEMENTS),))
        self.assertAlmostEqual(vector[FP_COND_ELEMENTS.index("C")], np.log1p(6) / 5.0)
        self.assertAlmostEqual(vector[FP_COND_ELEMENTS.index("H")], np.log1p(6) / 5.0)
        self.assertAlmostEqual(vector[FP_COND_ELEMENTS.index("O")], np.log1p(1) / 5.0)
        self.assertEqual(float(vector[FP_COND_ELEMENTS.index("N")]), 0.0)

    def test_formula_descriptors_track_composition_and_unsaturation(self):
        benzene = formula_descriptors("C6H6")
        phenol = formula_descriptors("C6H6O")

        self.assertEqual(benzene.shape, (4,))
        self.assertAlmostEqual(
            float(benzene[3]),
            float(phenol[3]),
            places=6,
        )
        self.assertGreater(float(phenol[1]), float(benzene[1]))

    def test_model_forward_returns_token_logits(self):
        model = FingerprintFormulaGenerator(
            vocab_size=12,
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=12,
            dropout=0.0,
        )
        fingerprints = torch.randint(0, 2, (3, 16), dtype=torch.float32)
        formulas = torch.rand(3, len(FP_COND_ELEMENTS))
        masses = torch.rand(3, 1)
        targets = torch.randint(0, 12, (3, 7))

        logits = model(fingerprints, formulas, masses, targets)

        self.assertEqual(tuple(logits.shape), (3, 7, 12))
        self.assertTrue(torch.isfinite(logits).all())

    def test_filter_formula_candidates_removes_wrong_formula_and_tautomer_duplicates(self):
        candidates = [
            ("Oc1ccccc1", 1.0),
            ("c1ccccc1O", 0.9),
            ("COc1ccccc1", 2.0),
            ("not-a-smiles", 3.0),
        ]
        query_fp = np.zeros(8, dtype=np.uint8)
        query_fp[:3] = 1

        filtered = filter_formula_candidates(
            candidates,
            target_formula="C6H6O",
            query_fingerprint=query_fp,
            max_candidates=5,
        )

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["formula"], "C6H6O")
        self.assertEqual(filtered[0]["smiles"], "Oc1ccccc1")

    def test_prepare_structure_tables_remove_excluded_keys_and_disjoint_split(self):
        frame = pd.DataFrame(
            {
                "key14": ["A", "B", "C", "D", "E", "F"],
                "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC"],
                "formula": ["CH4", "C2H6", "C3H8", "C4H10", "C5H12", "C6H14"],
            }
        )

        train, validation = prepare_structure_tables(
            frame,
            excluded_keys={"C"},
            seed=4,
            val_fraction=0.4,
            max_train_keys=4,
            max_validation_keys=2,
        )

        self.assertNotIn("C", set(train["key14"]) | set(validation["key14"]))
        self.assertFalse(set(train["key14"]) & set(validation["key14"]))
        self.assertTrue(train["key14"].is_unique)
        self.assertTrue(validation["key14"].is_unique)

    def test_build_structure_dataset_aligns_fingerprints_tokens_and_keys(self):
        frame = pd.DataFrame(
            {
                "key14": ["A", "B"],
                "smiles": ["C", "CCO"],
                "formula": ["CH4", "C2H6O"],
            }
        )
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}

        dataset = build_structure_dataset(
            frame,
            stoi=stoi,
            fp_bits=32,
            maxlen=16,
        )

        self.assertEqual(dataset["fingerprints"].shape, (2, 32))
        self.assertEqual(dataset["formula_vectors"].shape, (2, len(FP_COND_ELEMENTS)))
        self.assertEqual(dataset["masses"].shape, (2, 1))
        self.assertEqual(dataset["keys"], ["A", "B"])
        self.assertEqual(dataset["sequences"][0][0], stoi["<bos>"])
        self.assertEqual(dataset["sequences"][0][-1], stoi["<eos>"])

    def test_fit_generator_arrays_writes_checkpoint_and_report(self):
        rng = np.random.default_rng(2)
        fingerprints = (rng.random((8, 16)) > 0.5).astype(np.float32)
        formulas = rng.random((8, len(FP_COND_ELEMENTS))).astype(np.float32)
        masses = rng.random((8, 1)).astype(np.float32)
        sequences = [[1, 3 + (index % 3), 4 + (index % 2), 2] for index in range(8)]
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "N": 4, "O": 5}

        with tempfile.TemporaryDirectory() as directory:
            report = fit_generator_arrays(
                fingerprints[:6],
                formulas[:6],
                masses[:6],
                sequences[:6],
                fingerprints[6:],
                formulas[6:],
                masses[6:],
                sequences[6:],
                stoi=stoi,
                output_dir=Path(directory),
                epochs=1,
                batch_size=2,
                fp_bits=16,
                d_model=32,
                layers=1,
                heads=4,
                maxlen=8,
                dropout=0.0,
                lr=1e-3,
                weight_decay=0.0,
                seed=3,
                device=torch.device("cpu"),
                vram_limit_gib=0.0,
                log_every=0,
            )
            last = torch.load(
                Path(directory) / "last.pt",
                map_location="cpu",
                weights_only=True,
            )
            report_exists = (Path(directory) / "report.json").is_file()

        self.assertTrue(report_exists)
        self.assertEqual(last["config"]["fp_bits"], 16)
        self.assertTrue(np.isfinite(report["epochs"][0]["train_loss"]))

    def test_fit_generator_arrays_can_start_from_checkpoint(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        base = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        fingerprints = np.zeros((4, 16), dtype=np.float32)
        formulas = np.zeros((4, len(FP_COND_ELEMENTS)), dtype=np.float32)
        masses = np.full((4, 1), 0.032, dtype=np.float32)
        sequences = [[1, 3, 4, 2]] * 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial.pt"
            torch.save({"model": base.state_dict(), "config": {}}, initial)

            report = fit_generator_arrays(
                fingerprints,
                formulas,
                masses,
                sequences,
                fingerprints,
                formulas,
                masses,
                sequences,
                stoi=stoi,
                output_dir=root / "out",
                epochs=1,
                batch_size=2,
                fp_bits=16,
                d_model=32,
                layers=1,
                heads=4,
                maxlen=8,
                dropout=0.0,
                lr=0.0,
                weight_decay=0.0,
                seed=3,
                device=torch.device("cpu"),
                vram_limit_gib=0.0,
                log_every=0,
                initial_checkpoint=initial,
            )
            trained = torch.load(
                root / "out" / "last.pt",
                map_location="cpu",
                weights_only=True,
            )

        self.assertTrue(np.isfinite(report["epochs"][0]["train_loss"]))
        torch.testing.assert_close(
            trained["model"]["out.bias"],
            base.state_dict()["out.bias"],
        )

    def test_fit_generator_arrays_accepts_posterior_adaptation_inputs(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        base = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        fingerprints = np.zeros((4, 16), dtype=np.float32)
        posteriors = np.full((4, 16), 0.75, dtype=np.float32)
        formulas = np.zeros((4, len(FP_COND_ELEMENTS)), dtype=np.float32)
        masses = np.full((4, 1), 0.032, dtype=np.float32)
        sequences = [[1, 3, 4, 2]] * 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial.pt"
            torch.save({"model": base.state_dict(), "config": {}}, initial)

            report = fit_generator_arrays(
                fingerprints,
                formulas,
                masses,
                sequences,
                fingerprints,
                formulas,
                masses,
                sequences,
                stoi=stoi,
                output_dir=root / "out",
                epochs=1,
                batch_size=2,
                fp_bits=16,
                d_model=32,
                layers=1,
                heads=4,
                maxlen=8,
                dropout=0.0,
                lr=0.0,
                weight_decay=0.0,
                seed=3,
                device=torch.device("cpu"),
                vram_limit_gib=0.0,
                log_every=0,
                initial_checkpoint=initial,
                train_posteriors=posteriors,
                validation_posteriors=posteriors,
                posterior_threshold_low=0.4,
                posterior_threshold_high=0.6,
                oracle_probability=0.0,
            )

        self.assertEqual(
            report["config"]["adaptation"]["oracle_probability"],
            0.0,
        )
        self.assertTrue(np.isfinite(report["epochs"][0]["train_loss"]))

    def test_beam_search_returns_bos_prefixed_descending_scores(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )

        beams = beam_search_decode(
            model,
            np.zeros(16, dtype=np.float32),
            encode_formula("CH4O"),
            np.asarray([0.032], dtype=np.float32),
            stoi=stoi,
            beam_width=3,
            maxlen=8,
            device=torch.device("cpu"),
        )

        self.assertLessEqual(len(beams), 3)
        self.assertTrue(beams)
        self.assertTrue(all(sequence[0] == stoi["<bos>"] for sequence, _ in beams))
        scores = [score for _, score in beams]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_beam_search_never_emits_pad_or_bos_after_prefix(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        model.out.bias.data[stoi["<pad>"]] = 10.0
        model.out.bias.data[stoi["<bos>"]] = 10.0

        beams = beam_search_decode(
            model,
            np.zeros(16, dtype=np.float32),
            encode_formula("CH4O"),
            np.asarray([0.032], dtype=np.float32),
            stoi=stoi,
            beam_width=3,
            maxlen=8,
            device=torch.device("cpu"),
        )

        self.assertTrue(beams)
        for sequence, _ in beams:
            self.assertTrue(
                all(
                    token not in {stoi["<pad>"], stoi["<bos>"]}
                    for token in sequence[1:]
                )
            )

    def test_decode_sequence_stops_at_eos_and_removes_special_tokens(self):
        itos = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "C", 4: "O"}

        smiles = decode_sequence([1, 3, 4, 2, 3, 0], itos)

        self.assertEqual(smiles, "CO")

    def test_calibrate_fingerprint_threshold_band_matches_target_density(self):
        posterior = np.tile(
            np.asarray([0.90, 0.80, 0.60, 0.40, 0.20, 0.10], dtype=np.float32),
            (100, 1),
        )
        truth = np.tile(
            np.asarray([1, 1, 1, 0, 0, 0], dtype=np.float32),
            (100, 1),
        )

        band = calibrate_fingerprint_threshold_band(
            posterior,
            truth,
            density_ratio_band=(0.85, 1.25),
        )

        self.assertLessEqual(band["threshold_low"], band["threshold_high"])
        self.assertLessEqual(
            band["threshold_low"],
            band["density_match_threshold"],
        )
        self.assertLessEqual(
            band["density_match_threshold"],
            band["threshold_high"],
        )
        active = (posterior > band["density_match_threshold"]).sum(axis=1)
        self.assertAlmostEqual(float(active.mean()), 3.0, delta=0.1)

    def test_density_query_band_uses_more_active_bits_at_low_threshold(self):
        posterior = np.asarray([0.9, 0.7, 0.5, 0.3, 0.1], dtype=np.float32)

        band = density_query_band(
            posterior,
            threshold_low=0.2,
            threshold_high=0.8,
            num_queries=4,
        )

        self.assertEqual(band.shape, (4, len(posterior)))
        self.assertGreater(band[0].sum(), band[-1].sum())

    def test_binarize_posterior_rows_uses_per_row_thresholds(self):
        posterior = np.asarray(
            [[0.9, 0.4, 0.1], [0.1, 0.6, 0.8]],
            dtype=np.float32,
        )

        binary = binarize_posterior_rows(
            posterior,
            np.asarray([0.5, 0.7], dtype=np.float32),
        )

        expected = np.asarray(
            [[1, 0, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(binary, expected)

    def test_rank_consensus_candidates_prioritizes_repeated_formula_match(self):
        candidate_lists = [
            [("CO", 0.0), ("Oc1ccccc1", -1.0)],
            [("c1ccccc1O", -2.0)],
        ]

        ranked = rank_consensus_candidates(
            candidate_lists,
            target_formula="C6H6O",
            reference_fingerprints=np.zeros((1, 2048), dtype=np.uint8),
            max_candidates=25,
        )

        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["key"], "ISWSIDIOOBJBQZ")
        self.assertEqual(ranked[0]["frequency"], 2)

    def test_generate_posterior_band_candidates_returns_one_list_per_threshold(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        posterior = np.linspace(0.95, 0.05, 16, dtype=np.float32)

        candidate_lists = generate_posterior_band_candidates(
            model,
            posterior,
            encode_formula("CH4O"),
            np.asarray([0.032], dtype=np.float32),
            stoi=stoi,
            threshold_low=0.2,
            threshold_high=0.8,
            num_queries=4,
            beam_width=3,
            maxlen=8,
            device=torch.device("cpu"),
        )

        self.assertEqual(len(candidate_lists), 4)
        self.assertTrue(
            all(
                isinstance(smiles, str) and isinstance(score, float)
                for candidates in candidate_lists
                for smiles, score in candidates
            )
        )

    def test_evaluate_posterior_decoder_returns_consensus_metrics(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        queries = pd.DataFrame(
            {
                "key14": ["ISWSIDIOOBJBQZ"],
                "formula": ["C6H6O"],
                "neutral_mass": [94.0418648],
            }
        )

        result = evaluate_posterior_decoder(
            model,
            queries,
            np.linspace(0.95, 0.05, 16, dtype=np.float32)[None, :],
            stoi=stoi,
            threshold_low=0.2,
            threshold_high=0.8,
            num_queries=2,
            beam_width=2,
            maxlen=8,
            device=torch.device("cpu"),
        )

        self.assertEqual(result["n"], 1)
        self.assertEqual(result["rows"][0]["key14"], "ISWSIDIOOBJBQZ")
        self.assertIn("recall25", result)
        self.assertIn("mrr", result)

    def test_predict_spectrum_fingerprint_probabilities_aligns_query_rows(self):
        from scripts.train_spectrum_fp_predictor import SpectrumFingerprintModel

        model = SpectrumFingerprintModel(
            embedding_dim=4,
            fp_bits=16,
            hidden_dim=32,
            dropout=0.0,
        )
        query = pd.DataFrame(
            {
                "key14": ["ISWSIDIOOBJBQZ"],
                "ms2_mzs": [[50.0, 94.0]],
                "ms2_it": [[0.5, 1.0]],
                "precursor_mz": [95.0],
                "neutral_mass": [94.0418648],
                "adduct": ["[M+H]+"],
                "collision_energy_ev": [[20.0]],
                "instrument": ["QTOF"],
            }
        )

        probabilities = predict_spectrum_fingerprint_probabilities(
            model,
            {"max_peaks": 8},
            query,
            np.ones((1, 4), dtype=np.float32),
            device=torch.device("cpu"),
        )

        self.assertEqual(probabilities.shape, (1, 16))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0.0) & (probabilities <= 1.0)).all())

    def test_predict_spectrum_fingerprint_probabilities_batches_large_inputs(self):
        class RecordingModel:
            def __init__(self):
                self.batch_sizes = []

            def eval(self):
                return self

            def __call__(self, peaks, mask, metadata, embeddings):
                self.batch_sizes.append(len(peaks))
                base = (
                    peaks[:, 0, :].sum(dim=1, keepdim=True)
                    + metadata[:, :1]
                    + embeddings[:, :1]
                )
                return torch.cat(
                    [base + index * 0.01 for index in range(16)],
                    dim=1,
                )

        model = RecordingModel()
        query = pd.DataFrame(
            {
                "ms2_mzs": [[50.0], [60.0], [70.0], [80.0], [90.0]],
                "ms2_it": [[1.0]] * 5,
                "precursor_mz": [100.0, 110.0, 120.0, 130.0, 140.0],
                "neutral_mass": [99.0, 109.0, 119.0, 129.0, 139.0],
            }
        )

        probabilities = predict_spectrum_fingerprint_probabilities(
            model,
            {"max_peaks": 4},
            query,
            np.ones((5, 4), dtype=np.float32),
            device=torch.device("cpu"),
            batch_size=2,
        )

        self.assertEqual(model.batch_sizes, [2, 2, 1])
        self.assertEqual(probabilities.shape, (5, 16))

    def test_spectrum_evaluation_writes_formula_oracle_report(self):
        from scripts.train_spectrum_fp_predictor import SpectrumFingerprintModel

        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        decoder = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        spectrum_model = SpectrumFingerprintModel(
            embedding_dim=4,
            fp_bits=16,
            hidden_dim=32,
            dropout=0.0,
        )
        query = pd.DataFrame(
            {
                "key14": ["ISWSIDIOOBJBQZ"],
                "formula": ["C6H6O"],
                "neutral_mass": [94.0418648],
                "ms2_mzs": [[50.0, 94.0]],
                "ms2_it": [[0.5, 1.0]],
                "precursor_mz": [95.0],
                "adduct": ["[M+H]+"],
                "collision_energy_ev": [[20.0]],
                "instrument": ["QTOF"],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            decoder_path = root / "decoder.pt"
            spectrum_path = root / "spectrum.pt"
            query_path = root / "queries.parquet"
            embeddings_path = root / "embeddings.npy"
            output_path = root / "spectrum_eval.json"
            torch.save(
                {
                    "model": decoder.state_dict(),
                    "stoi": stoi,
                    "config": {
                        "fp_bits": 16,
                        "formula_dim": len(FP_COND_ELEMENTS),
                        "d_model": 32,
                        "layers": 1,
                        "heads": 4,
                        "maxlen": 8,
                        "dropout": 0.0,
                    },
                },
                decoder_path,
            )
            torch.save(
                {
                    "model": spectrum_model.state_dict(),
                    "config": {
                        "embedding_dim": 4,
                        "fp_bits": 16,
                        "hidden_dim": 32,
                        "dropout": 0.0,
                        "max_peaks": 8,
                    },
                },
                spectrum_path,
            )
            query.to_parquet(query_path, index=False)
            np.save(embeddings_path, np.ones((1, 4), dtype=np.float32))

            result = run_spectrum_evaluation(
                decoder_checkpoint_path=decoder_path,
                spectrum_checkpoint_path=spectrum_path,
                query_path=query_path,
                embeddings_path=embeddings_path,
                output_path=output_path,
                threshold_low=0.2,
                threshold_high=0.8,
                num_queries=2,
                beam_width=2,
                maxlen=8,
                fp_bits=16,
                limit=0,
                device=torch.device("cpu"),
            )

            self.assertTrue(output_path.is_file())
            self.assertEqual(result["n"], 1)
            self.assertTrue(result["oracle_formula"])
            self.assertFalse(result["oracle_fingerprint"])
            self.assertEqual(result["formula_source"], "oracle")
            self.assertEqual(result["fingerprint_source"], "spectrum_posterior")

    def test_spectrum_fp_calibration_excludes_query_keys_and_writes_band(self):
        from scripts.train_spectrum_fp_predictor import SpectrumFingerprintModel

        spectrum_model = SpectrumFingerprintModel(
            embedding_dim=4,
            fp_bits=16,
            hidden_dim=32,
            dropout=0.0,
        )
        query = pd.DataFrame(
            {
                "key": ["KEEP", "DROP"],
                "smiles": ["Oc1ccccc1", "CCO"],
                "ms2_mzs": [[50.0, 94.0], [31.0, 46.0]],
                "ms2_it": [[0.5, 1.0], [0.7, 1.0]],
                "precursor_mz": [95.0, 47.0],
                "neutral_mass": [94.0418648, 46.0418648],
                "adduct": ["[M+H]+", "[M+H]+"],
                "collision_energy_ev": [[20.0], [20.0]],
                "instrument": ["timsTOF", "timsTOF"],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spectrum_path = root / "spectrum.pt"
            query_path = root / "queries.parquet"
            embeddings_path = root / "embeddings.npy"
            output_path = root / "calibration.json"
            torch.save(
                {
                    "model": spectrum_model.state_dict(),
                    "config": {
                        "embedding_dim": 4,
                        "fp_bits": 16,
                        "hidden_dim": 32,
                        "dropout": 0.0,
                        "max_peaks": 8,
                    },
                },
                spectrum_path,
            )
            query.to_parquet(query_path, index=False)
            np.save(embeddings_path, np.ones((2, 4), dtype=np.float32))

            result = run_spectrum_fp_calibration(
                spectrum_checkpoint_path=spectrum_path,
                query_path=query_path,
                embeddings_path=embeddings_path,
                output_path=output_path,
                excluded_keys={"DROP"},
                instrument="timsTOF",
                max_rows=10,
                seed=3,
                fp_bits=16,
                device=torch.device("cpu"),
            )

            self.assertTrue(output_path.is_file())
            self.assertEqual(result["calibration_rows"], 1)
            self.assertEqual(result["excluded_keys"], 1)
            self.assertLessEqual(
                result["threshold_low"],
                result["threshold_high"],
            )

    def test_spectrum_fp_calibration_accepts_mz_intensity_schema(self):
        from scripts.train_spectrum_fp_predictor import SpectrumFingerprintModel

        spectrum_model = SpectrumFingerprintModel(
            embedding_dim=4,
            fp_bits=16,
            hidden_dim=32,
            dropout=0.0,
        )
        query = pd.DataFrame(
            {
                "key": ["KEEP"],
                "smiles": ["Oc1ccccc1"],
                "mz": [[50.0, 94.0]],
                "intensity": [[0.5, 1.0]],
                "precursor_mz": [95.0],
                "neutral_mass": [94.0418648],
                "adduct": ["[M+H]+"],
                "collision_energy_ev": [[20.0]],
                "instrument": ["timsTOF"],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spectrum_path = root / "spectrum.pt"
            query_path = root / "queries.parquet"
            embeddings_path = root / "embeddings.npy"
            output_path = root / "calibration.json"
            torch.save(
                {
                    "model": spectrum_model.state_dict(),
                    "config": {
                        "embedding_dim": 4,
                        "fp_bits": 16,
                        "hidden_dim": 32,
                        "dropout": 0.0,
                        "max_peaks": 8,
                    },
                },
                spectrum_path,
            )
            query.to_parquet(query_path, index=False)
            np.save(embeddings_path, np.ones((1, 4), dtype=np.float32))

            result = run_spectrum_fp_calibration(
                spectrum_checkpoint_path=spectrum_path,
                query_path=query_path,
                embeddings_path=embeddings_path,
                output_path=output_path,
                excluded_keys=set(),
                instrument="timsTOF",
                max_rows=10,
                seed=3,
                fp_bits=16,
                device=torch.device("cpu"),
            )

            self.assertEqual(result["calibration_rows"], 1)

    def test_posterior_adaptation_writes_adapted_checkpoint(self):
        from scripts.train_spectrum_fp_predictor import SpectrumFingerprintModel

        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        decoder = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        spectrum_model = SpectrumFingerprintModel(
            embedding_dim=4,
            fp_bits=16,
            hidden_dim=32,
            dropout=0.0,
        )
        structures = pd.DataFrame(
            {
                "key14": ["K1", "K2", "K3", "K4"],
                "smiles": ["C", "CO", "CCO", "CCCO"],
                "formula": ["CH4", "CH4O", "C2H6O", "C3H8O"],
            }
        )
        spectra = pd.DataFrame(
            {
                "key": ["K1", "K2", "K3", "K4"],
                "mz": [[15.0], [31.0], [45.0], [59.0]],
                "intensity": [[1.0], [1.0], [1.0], [1.0]],
                "precursor_mz": [16.0, 32.0, 46.0, 60.0],
                "neutral_mass": [15.0, 31.0, 45.0, 59.0],
                "adduct": ["[M+H]+"] * 4,
                "collision_energy_ev": [[20.0]] * 4,
                "instrument": ["timsTOF"] * 4,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            structures_path = root / "structures.parquet"
            spectra_path = root / "spectra.parquet"
            train_keys_path = root / "train_keys.parquet"
            validation_keys_path = root / "validation_keys.parquet"
            embeddings_path = root / "embeddings.npy"
            decoder_path = root / "decoder.pt"
            spectrum_path = root / "spectrum.pt"
            structures.to_parquet(structures_path, index=False)
            spectra.to_parquet(spectra_path, index=False)
            pd.DataFrame({"key14": ["K1", "K2"]}).to_parquet(
                train_keys_path,
                index=False,
            )
            pd.DataFrame({"key14": ["K3", "K4"]}).to_parquet(
                validation_keys_path,
                index=False,
            )
            np.save(embeddings_path, np.ones((4, 4), dtype=np.float32))
            torch.save(
                {
                    "model": decoder.state_dict(),
                    "stoi": stoi,
                    "config": {
                        "fp_bits": 16,
                        "formula_dim": len(FP_COND_ELEMENTS),
                        "d_model": 32,
                        "layers": 1,
                        "heads": 4,
                        "maxlen": 8,
                        "dropout": 0.0,
                    },
                },
                decoder_path,
            )
            torch.save(
                {
                    "model": spectrum_model.state_dict(),
                    "config": {
                        "embedding_dim": 4,
                        "fp_bits": 16,
                        "hidden_dim": 32,
                        "dropout": 0.0,
                        "max_peaks": 8,
                    },
                },
                spectrum_path,
            )

            report = run_posterior_adaptation(
                structures_path=structures_path,
                train_keys_path=train_keys_path,
                validation_keys_path=validation_keys_path,
                spectrum_table_path=spectra_path,
                spectrum_embeddings_path=embeddings_path,
                spectrum_checkpoint_path=spectrum_path,
                decoder_checkpoint_path=decoder_path,
                output_dir=root / "adapted",
                threshold_low=0.4,
                threshold_high=0.6,
                epochs=1,
                batch_size=2,
                lr=0.0,
                weight_decay=0.0,
                oracle_probability=0.0,
                seed=3,
                vram_limit_gib=0.0,
                log_every=0,
                device=torch.device("cpu"),
            )

            self.assertTrue((root / "adapted" / "last.pt").is_file())
            self.assertEqual(report["train_rows"], 2)
            self.assertEqual(report["validation_rows"], 2)
            self.assertEqual(report["config"]["adaptation"]["oracle_probability"], 0.0)

    def test_evaluate_generated_candidates_filters_formula_and_deduplicates(self):
        queries = pd.DataFrame(
            {
                "key14": ["ISWSIDIOOBJBQZ", "LFQSCWFLJHTTHZ"],
                "smiles": ["Oc1ccccc1", "CCO"],
                "formula": ["C6H6O", "C2H6O"],
                "neutral_mass": [94.0418648, 46.0418648],
            }
        )
        generated = {
            "ISWSIDIOOBJBQZ": [
                ("not-a-smiles", 3.0),
                ("CO", 2.0),
                ("c1ccccc1O", 0.5),
                ("Oc1ccccc1", 1.0),
            ],
            "LFQSCWFLJHTTHZ": [("CO", 1.0)],
        }

        result = evaluate_generated_candidates(
            queries,
            generated,
            max_candidates=25,
        )

        self.assertEqual(result["n"], 2)
        self.assertEqual(result["generated_ok"], 1)
        self.assertEqual(result["recall25"], 0.5)
        self.assertEqual(result["top1"], 0.5)
        self.assertEqual(result["mrr"], 0.5)
        self.assertEqual(result["rows"][0]["rank"], 1)
        self.assertEqual(result["rows"][0]["n_valid"], 1)
        self.assertIsNone(result["rows"][1]["rank"])

    def test_checkpoint_round_trip_preserves_logits(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        fingerprints = torch.rand(2, 16)
        formulas = torch.rand(2, len(FP_COND_ELEMENTS))
        masses = torch.rand(2, 1)
        targets = torch.randint(0, len(stoi), (2, 5))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {
                        "fp_bits": 16,
                        "formula_dim": len(FP_COND_ELEMENTS),
                        "d_model": 32,
                        "layers": 1,
                        "heads": 4,
                        "maxlen": 8,
                        "dropout": 0.0,
                    },
                },
                path,
            )
            loaded, loaded_stoi, config = load_checkpoint(
                path,
                stoi=stoi,
                device=torch.device("cpu"),
            )

        expected = model(fingerprints, formulas, masses, targets)
        actual = loaded(fingerprints, formulas, masses, targets)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(loaded_stoi, stoi)
        self.assertEqual(config["fp_bits"], 16)

    def test_parser_accepts_train_subcommand(self):
        args = build_arg_parser().parse_args(
            [
                "train",
                "--structures",
                "structures.parquet",
                "--out",
                "run",
            ]
        )

        self.assertEqual(args.command, "train")
        self.assertEqual(str(args.structures), "structures.parquet")
        self.assertEqual(str(args.out), "run")

    def test_parser_accepts_oracle_evaluation_subcommand(self):
        args = build_arg_parser().parse_args(
            [
                "eval-oracle",
                "--checkpoint",
                "run/last.pt",
                "--queries",
                "queries.parquet",
                "--out",
                "oracle.json",
            ]
        )

        self.assertEqual(args.command, "eval-oracle")
        self.assertEqual(str(args.checkpoint), "run/last.pt")
        self.assertEqual(str(args.queries), "queries.parquet")

    def test_script_help_runs_without_package_context(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "train_fp_cond_generator.py"),
                "--help",
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("train", result.stdout)

    def test_oracle_fingerprint_generation_returns_decoded_candidates(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        queries = pd.DataFrame(
            {
                "key14": ["ISWSIDIOOBJBQZ"],
                "smiles": ["Oc1ccccc1"],
                "formula": ["C6H6O"],
                "neutral_mass": [94.0418648],
            }
        )

        generated = generate_oracle_fingerprint_candidates(
            model,
            queries,
            stoi=stoi,
            beam_width=3,
            maxlen=8,
            fp_bits=16,
            device=torch.device("cpu"),
        )

        self.assertEqual(set(generated), {"ISWSIDIOOBJBQZ"})
        self.assertTrue(generated["ISWSIDIOOBJBQZ"])
        self.assertTrue(
            all(
                isinstance(smiles, str) and isinstance(score, float)
                for smiles, score in generated["ISWSIDIOOBJBQZ"]
            )
        )

    def test_oracle_evaluation_writes_labeled_report(self):
        stoi = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "C": 3, "O": 4}
        model = FingerprintFormulaGenerator(
            vocab_size=len(stoi),
            fp_bits=16,
            formula_dim=len(FP_COND_ELEMENTS),
            d_model=32,
            layers=1,
            heads=4,
            maxlen=8,
            dropout=0.0,
        )
        queries = pd.DataFrame(
            {
                "key14": ["ISWSIDIOOBJBQZ"],
                "smiles": ["Oc1ccccc1"],
                "formula": ["C6H6O"],
                "neutral_mass": [94.0418648],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "last.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": {
                        "fp_bits": 16,
                        "formula_dim": len(FP_COND_ELEMENTS),
                        "d_model": 32,
                        "layers": 1,
                        "heads": 4,
                        "maxlen": 8,
                        "dropout": 0.0,
                    },
                },
                checkpoint,
            )
            (root / "vocab.json").write_text(
                __import__("json").dumps(stoi),
                encoding="utf-8",
            )
            query_path = root / "queries.parquet"
            queries.to_parquet(query_path, index=False)
            output = root / "oracle.json"

            result = run_oracle_evaluation(
                checkpoint_path=checkpoint,
                queries_path=query_path,
                output_path=output,
                beam_width=3,
                maxlen=8,
                fp_bits=16,
                limit=0,
                device=torch.device("cpu"),
            )

            self.assertTrue(output.is_file())
            self.assertEqual(result["n"], 1)
            self.assertTrue(result["oracle_formula"])
            self.assertTrue(result["oracle_fingerprint"])
            self.assertEqual(result["formula_source"], "oracle")
            self.assertEqual(result["fingerprint_source"], "oracle_morgan_r2")

    def test_train_from_structure_artifacts_writes_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = pd.DataFrame(
                {
                    "key14": [f"K{index:02d}" for index in range(12)],
                    "smiles": ["C" * (index + 1) for index in range(12)],
                    "formula": [
                        f"C{index + 1}H{2 * (index + 1) + 2}"
                        for index in range(12)
                    ],
                }
            )
            train_path = root / "structures.parquet"
            frame.to_parquet(train_path, index=False)
            output = root / "run"

            report = train_from_structure_artifacts(
                structures_path=train_path,
                output_dir=output,
                excluded_keys={"K00"},
                epochs=1,
                batch_size=2,
                fp_bits=16,
                d_model=32,
                layers=1,
                heads=4,
                maxlen=16,
                dropout=0.0,
                lr=1e-3,
                weight_decay=0.0,
                seed=5,
                val_fraction=0.34,
                max_train_keys=6,
                max_validation_keys=2,
                vram_limit_gib=0.0,
                log_every=0,
                device=torch.device("cpu"),
            )

            self.assertTrue((output / "last.pt").is_file())
            self.assertTrue((output / "report.json").is_file())
            self.assertTrue((output / "train_keys.parquet").is_file())
            self.assertTrue((output / "validation_keys.parquet").is_file())
            self.assertEqual(report["excluded_keys"], 1)


if __name__ == "__main__":
    unittest.main()
