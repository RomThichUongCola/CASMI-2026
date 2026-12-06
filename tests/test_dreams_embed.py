from __future__ import annotations

import unittest

import torch

from scripts.dreams_embed import align_backbone_state_dict


class AlignBackboneStateDictTests(unittest.TestCase):
    def test_strips_known_checkpoint_prefixes(self) -> None:
        aligned, missing, unexpected = align_backbone_state_dict(
            {
                "backbone.layer.weight": torch.ones(2, 2),
                "model.backbone.layer.bias": torch.zeros(2),
            },
            {
                "layer.weight": torch.zeros(2, 2),
                "layer.bias": torch.zeros(2),
            },
        )
        self.assertEqual(set(aligned), {"layer.weight", "layer.bias"})
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, [])

    def test_reports_unknown_tensors(self) -> None:
        aligned, missing, unexpected = align_backbone_state_dict(
            {"other.weight": torch.ones(1)},
            {"layer.weight": torch.ones(1)},
        )
        self.assertEqual(aligned, {})
        self.assertEqual(missing, ["layer.weight"])
        self.assertEqual(unexpected, ["other.weight"])

    def test_reports_shape_mismatch(self) -> None:
        aligned, missing, unexpected = align_backbone_state_dict(
            {"layer.weight": torch.ones(2)},
            {"layer.weight": torch.ones(3)},
        )
        self.assertEqual(aligned, {})
        self.assertEqual(missing, ["layer.weight"])
        self.assertEqual(unexpected, ["layer.weight"])


if __name__ == "__main__":
    unittest.main()
