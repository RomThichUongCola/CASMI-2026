import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.train_dreams_adapter import (
    DreaMSRetrievalAdapter,
    apply_adapter,
    export_adapted_embeddings,
    fit_adapter_arrays,
    load_query_keys,
    pairwise_tanimoto,
    prepare_training_tables,
    retrieval_fingerprint_metrics,
    select_one_row_per_key,
    structural_alignment_loss,
    train_from_artifacts,
)


class DreaMSRetrievalAdapterTest(unittest.TestCase):
    def test_adapter_initializes_as_normalized_identity(self):
        model = DreaMSRetrievalAdapter(
            embedding_dim=4,
            hidden_dim=8,
            dropout=0.0,
        )
        values = torch.tensor(
            [
                [3.0, 4.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        )

        output = model(values)

        torch.testing.assert_close(
            output,
            F.normalize(values, dim=-1),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_pairwise_tanimoto_uses_intersection_over_union(self):
        fingerprints = torch.tensor(
            [
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )

        values = pairwise_tanimoto(fingerprints)

        expected = torch.tensor(
            [
                [1.0, 1.0 / 3.0, 1.0],
                [1.0 / 3.0, 1.0, 1.0 / 3.0],
                [1.0, 1.0 / 3.0, 1.0],
            ]
        )
        torch.testing.assert_close(values, expected, atol=1e-6, rtol=1e-6)

    def test_structural_loss_prefers_geometry_matching_fingerprint_targets(self):
        fingerprints = torch.tensor(
            [
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        correct = torch.tensor(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        wrong = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ]
        )

        correct_loss = structural_alignment_loss(correct, fingerprints)
        wrong_loss = structural_alignment_loss(wrong, fingerprints)

        self.assertLess(float(correct_loss), float(wrong_loss))

    def test_select_one_row_per_key_is_deterministic_and_unique(self):
        frame = pd.DataFrame(
            {
                "key": ["B", "A", "B", "C", "A"],
                "smiles": ["b1", "a1", "b2", "c1", "a2"],
            }
        )

        first = select_one_row_per_key(frame, seed=7)
        second = select_one_row_per_key(frame, seed=7)

        self.assertEqual(first["key"].tolist(), second["key"].tolist())
        self.assertEqual(len(first), first["key"].nunique())
        self.assertEqual(set(first["key"]), {"A", "B", "C"})

    def test_load_query_keys_ignores_gallery_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            path.write_text(
                json.dumps(
                    {
                        "query_keys": ["Q2", "Q1"],
                        "gallery_keys": ["G1", "G2"],
                    }
                ),
                encoding="utf-8",
            )

            keys = load_query_keys([path])

        self.assertEqual(keys, {"Q1", "Q2"})

    def test_retrieval_metric_ignores_same_key_and_scores_structure_similarity(self):
        query_embeddings = np.asarray([[1.0, 0.0]], dtype=np.float32)
        gallery_embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        query_fingerprints = np.asarray([[1, 1, 0]], dtype=np.uint8)
        gallery_fingerprints = np.asarray(
            [
                [1, 1, 0],
                [1, 1, 0],
                [0, 0, 1],
            ],
            dtype=np.uint8,
        )

        metrics = retrieval_fingerprint_metrics(
            query_embeddings,
            gallery_embeddings,
            query_fingerprints,
            gallery_fingerprints,
            query_keys=["Q"],
            gallery_keys=["Q", "G_SIMILAR", "G_FAR"],
            k=1,
        )

        self.assertAlmostEqual(metrics["top1_mean_tanimoto"], 1.0)
        self.assertAlmostEqual(metrics["topk_mean_tanimoto"], 1.0)

    def test_exported_embeddings_are_chunked_float16_and_not_mutated(self):
        model = DreaMSRetrievalAdapter(
            embedding_dim=4,
            hidden_dim=8,
            dropout=0.0,
        )
        values = np.asarray(
            [
                [3.0, 4.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        before = values.copy()

        adapted = apply_adapter(
            model,
            values,
            batch_size=2,
            device=torch.device("cpu"),
        )

        np.testing.assert_allclose(adapted, F.normalize(torch.from_numpy(values), dim=-1).numpy())
        np.testing.assert_array_equal(values, before)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "adapted.npy"
            export_adapted_embeddings(
                model,
                values,
                output,
                batch_size=2,
                device=torch.device("cpu"),
            )
            loaded = np.load(output)

        self.assertEqual(loaded.shape, values.shape)
        self.assertEqual(loaded.dtype, np.float16)

    def test_prepare_training_tables_removes_excluded_and_disjoint_keys(self):
        frame = pd.DataFrame(
            {
                "key": ["A", "A", "B", "C", "D", "E", "F"],
                "smiles": ["C", "C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC"],
                "instrument": ["timsTOF"] * 7,
            }
        )
        embeddings = np.arange(len(frame) * 4, dtype=np.float32).reshape(-1, 4)

        train, validation, gallery = prepare_training_tables(
            frame,
            excluded_keys={"C"},
            seed=3,
            val_fraction=0.4,
            max_train_keys=4,
            max_val_keys=2,
            max_gallery_keys=3,
        )

        self.assertNotIn("C", set(train["key"]) | set(validation["key"]))
        self.assertFalse(set(train["key"]) & set(validation["key"]))
        self.assertFalse(set(gallery["key"]) & set(validation["key"]))
        self.assertTrue(set(gallery["key"]).issubset(set(train["key"])))
        self.assertTrue(train["key"].is_unique)
        self.assertTrue(validation["key"].is_unique)
        for table in (train, validation, gallery):
            self.assertTrue(table["_source_index"].between(0, len(embeddings) - 1).all())

    def test_fit_adapter_arrays_writes_checkpoint_and_retrieval_report(self):
        train_embeddings = np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.9, 0.1, 0.0],
            ],
            dtype=np.float32,
        )
        train_fingerprints = np.asarray(
            [
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [0, 0, 1, 1],
                [0, 0, 1, 1],
            ],
            dtype=np.uint8,
        )
        validation_embeddings = train_embeddings[:2].copy()
        validation_fingerprints = train_fingerprints[:2].copy()
        gallery_embeddings = train_embeddings[2:].copy()
        gallery_fingerprints = train_fingerprints[2:].copy()

        with tempfile.TemporaryDirectory() as directory:
            report = fit_adapter_arrays(
                train_embeddings,
                train_fingerprints,
                validation_embeddings,
                validation_fingerprints,
                ["V1", "V2"],
                gallery_embeddings,
                gallery_fingerprints,
                ["G1", "G2"],
                output_dir=Path(directory),
                epochs=1,
                batch_size=2,
                hidden_dim=8,
                dropout=0.0,
                lr=1e-3,
                weight_decay=0.0,
                seed=5,
                device=torch.device("cpu"),
                vram_limit_gib=0.0,
                log_every=0,
            )
            checkpoint = torch.load(
                Path(directory) / "last.pt",
                map_location="cpu",
                weights_only=True,
            )

        self.assertTrue(np.isfinite(report["epochs"][0]["train_loss"]))
        self.assertIn("baseline", report)
        self.assertIn("best", report)
        self.assertEqual(checkpoint["config"]["embedding_dim"], 4)
        self.assertEqual(report["epochs"][0]["epoch"], 1)

    def test_no_improvement_checkpoint_keeps_initialized_identity(self):
        train_embeddings = np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        train_fingerprints = np.asarray(
            [
                [1, 0, 0],
                [1, 0, 0],
            ],
            dtype=np.uint8,
        )

        with tempfile.TemporaryDirectory() as directory:
            report = fit_adapter_arrays(
                train_embeddings,
                train_fingerprints,
                train_embeddings[:1],
                train_fingerprints[:1],
                ["V"],
                train_embeddings[1:],
                train_fingerprints[1:],
                ["G"],
                output_dir=Path(directory),
                epochs=1,
                batch_size=2,
                hidden_dim=8,
                dropout=0.0,
                lr=1e-2,
                weight_decay=0.0,
                seed=9,
                device=torch.device("cpu"),
                vram_limit_gib=0.0,
                log_every=0,
            )
            checkpoint = torch.load(
                Path(directory) / "best.pt",
                map_location="cpu",
                weights_only=True,
            )

        model = DreaMSRetrievalAdapter(
            embedding_dim=4,
            hidden_dim=8,
            dropout=0.0,
        )
        model.load_state_dict(checkpoint["model"])
        output = model(torch.from_numpy(train_embeddings))
        torch.testing.assert_close(
            output,
            F.normalize(torch.from_numpy(train_embeddings), dim=-1),
        )
        self.assertFalse(report["best"]["improved"])

    def test_train_from_artifacts_exports_source_and_extra_embeddings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = pd.DataFrame(
                {
                    "key": [f"K{index:02d}" for index in range(12)],
                    "smiles": ["C" * (index + 1) for index in range(12)],
                    "instrument": ["timsTOF"] * 12,
                }
            )
            train_path = root / "train.parquet"
            embeddings_path = root / "dreams.npy"
            exclusion_path = root / "exclude.json"
            output_dir = root / "run"
            extra_input = root / "extra.npy"
            extra_output = root / "extra_adapted.npy"
            all_output = root / "all_adapted.npy"
            frame.to_parquet(train_path, index=False)
            embeddings = np.random.default_rng(4).normal(
                size=(len(frame), 8)
            ).astype(np.float32)
            np.save(embeddings_path, embeddings)
            np.save(extra_input, embeddings[:3])
            exclusion_path.write_text(
                json.dumps({"query_keys": ["K00"]}),
                encoding="utf-8",
            )

            report = train_from_artifacts(
                train_path=train_path,
                embeddings_path=embeddings_path,
                output_dir=output_dir,
                exclude_query_paths=[exclusion_path],
                epochs=1,
                batch_size=2,
                hidden_dim=8,
                dropout=0.0,
                lr=1e-3,
                weight_decay=0.0,
                seed=8,
                val_fraction=0.34,
                max_train_keys=6,
                max_val_keys=2,
                max_gallery_keys=4,
                vram_limit_gib=0.0,
                log_every=0,
                device=torch.device("cpu"),
                export_source_path=all_output,
                apply_inputs=[(extra_input, extra_output)],
            )

            self.assertTrue((output_dir / "best.pt").is_file())
            self.assertTrue((output_dir / "report.json").is_file())
            self.assertEqual(np.load(all_output).shape, embeddings.shape)
            self.assertEqual(np.load(extra_output).shape, embeddings[:3].shape)
            self.assertEqual(report["excluded_query_keys"], 1)


if __name__ == "__main__":
    unittest.main()
