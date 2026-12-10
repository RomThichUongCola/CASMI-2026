import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline_sim.stages.s02_overlay_cells import OVERLAY_CELL_ORDER


class TestS02OverlayCells(unittest.TestCase):
    def test_registered(self):
        from pipeline_sim.registry import names

        self.assertIn("s02_overlay_cells", names())

    def test_overlay_cell_order(self):
        assert OVERLAY_CELL_ORDER == [33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44]


if __name__ == "__main__":
    unittest.main()
