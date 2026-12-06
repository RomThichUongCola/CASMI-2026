from pathlib import Path
import tarfile
import tempfile
import unittest

import pandas as pd

from kaggle.overlays.c3_runtime_expanded import (
    build_runtime_commands,
    load_runtime_module,
    materialize_runtime_assets,
    top1_change_count,
)


class C3RuntimeExpandedOverlayTest(unittest.TestCase):
    def test_commands_use_live_test_and_generated_only_channel(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for relative in (
                "assets/gallery.parquet",
                "assets/gallery_adapted.npy",
                "assets/DreaMS_embedding_model_torchscript.pt",
                "assets/dreams_adapter_120k_v1.pt",
                "assets/fragment_vocabulary_top200.json",
                "package/scripts/build_c3_test_query_table.py",
                "package/scripts/eval_timstof_analog_editing.py",
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n", encoding="utf-8")

            query_command, generate_command, paths = build_runtime_commands(
                root,
                test_path=root / "test.parquet",
                work_dir=root / "work",
                python="/usr/bin/python3",
            )

            self.assertEqual(query_command[0], "/usr/bin/python3")
            self.assertIn("--device", query_command)
            self.assertEqual(
                query_command[query_command.index("--device") + 1],
                "cpu",
            )
            self.assertIn("--query-key-column", generate_command)
            self.assertEqual(
                generate_command[generate_command.index("--query-key-column") + 1],
                "molecule_id",
            )
            self.assertIn("--generated-only", generate_command)
            self.assertEqual(
                generate_command[
                    generate_command.index("--gallery-instrument") + 1
                ],
                "all",
            )
            self.assertIn("--max-queries", generate_command)
            self.assertEqual(
                generate_command[generate_command.index("--max-queries") + 1],
                "0",
            )
            self.assertEqual(paths["report"], root / "work/runtime_report.json")

    def test_missing_asset_fails_before_starting_a_child_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                build_runtime_commands(
                    root,
                    test_path=root / "test.parquet",
                    work_dir=root / "work",
                    python="/usr/bin/python3",
                )

    def test_runtime_module_is_loaded_from_the_attached_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            module_path = (
                root / "package/src/casmi/c3_runtime_overlay.py"
            )
            module_path.parent.mkdir(parents=True)
            module_path.write_text("VALUE = 7\n", encoding="utf-8")

            module = load_runtime_module(root)

            self.assertEqual(module.VALUE, 7)

    def test_top1_change_count_compares_only_the_first_candidate(self):
        before = pd.DataFrame(
            {
                "molecule_id": ["m1", "m2", "m3"],
                "smiles": ["CC;CCC", "CCO;CCN", "CC"],
            }
        )
        after = pd.DataFrame(
            {
                "molecule_id": ["m1", "m2", "m3"],
                "smiles": ["CC;CCN", "CCN;CCO", "CC;CCC"],
            }
        )

        self.assertEqual(top1_change_count(before, after), 1)

    def test_tarred_dataset_directories_are_materialized_safely(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input"
            source.mkdir()
            with tarfile.open(source / "assets.tar", "w") as archive:
                payload = root / "gallery.parquet"
                payload.write_text("gallery\n", encoding="utf-8")
                archive.add(payload, arcname="assets/gallery.parquet")
            with tarfile.open(source / "package.tar", "w") as archive:
                payload = root / "runtime.py"
                payload.write_text("VALUE = 1\n", encoding="utf-8")
                archive.add(
                    payload,
                    arcname="package/src/casmi/c3_runtime_overlay.py",
                )

            materialized = materialize_runtime_assets(
                source,
                root / "work",
            )

            self.assertTrue(
                (materialized / "assets/gallery.parquet").is_file()
            )
            self.assertTrue(
                (
                    materialized
                    / "package/src/casmi/c3_runtime_overlay.py"
                ).is_file()
            )

    def test_kaggle_autoextracted_archives_with_extra_level_are_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input"
            asset = source / "assets/assets/gallery.parquet"
            asset.parent.mkdir(parents=True)
            asset.write_text("gallery\n", encoding="utf-8")
            module = (
                source
                / "package/package/src/casmi/c3_runtime_overlay.py"
            )
            module.parent.mkdir(parents=True)
            module.write_text("VALUE = 1\n", encoding="utf-8")

            materialized = materialize_runtime_assets(
                source,
                root / "work",
            )

            self.assertTrue(
                (materialized / "assets/gallery.parquet").is_file()
            )
            self.assertTrue(
                (
                    materialized
                    / "package/src/casmi/c3_runtime_overlay.py"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
