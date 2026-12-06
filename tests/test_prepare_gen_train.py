import unittest

from scripts.prepare_gen_train import (
    collision_energy_mean,
    formula_exact_mass,
    normalize_adduct,
    normalize_instrument,
    trim_peaks,
)


class TrimPeaksTest(unittest.TestCase):
    def test_keeps_strongest_peaks_and_restores_mz_order(self):
        mz, intensity = trim_peaks(
            [100.0, 50.0, 200.0],
            [1.0, 5.0, 2.0],
            max_peaks=2,
        )
        self.assertEqual(mz.tolist(), [50.0, 200.0])
        self.assertEqual(intensity.tolist(), [5.0, 2.0])

    def test_filters_peaks_above_precursor_and_low_intensity(self):
        mz, intensity = trim_peaks(
            [50.0, 100.0, 120.0],
            [0.01, 1.0, 0.5],
            max_peaks=10,
            precursor_mz=100.0,
            intensity_floor=0.02,
        )
        self.assertEqual(mz.tolist(), [100.0])
        self.assertEqual(intensity.tolist(), [1.0])


class MetadataTest(unittest.TestCase):
    def test_adduct_aliases_and_instrument_normalization(self):
        self.assertEqual(normalize_adduct("[M+H-H2O]+"), "[M-H2O+H]+")
        self.assertEqual(normalize_instrument("Bruker timsTOF"), "timsTOF")
        self.assertEqual(normalize_instrument("LC-ESI-QTOF"), "QTOF")

    def test_collision_energy_accepts_lists(self):
        self.assertAlmostEqual(collision_energy_mean("[20, 40, 60]"), 40.0)
        self.assertEqual(collision_energy_mean(None), 0.0)

    def test_formula_exact_mass(self):
        self.assertAlmostEqual(formula_exact_mass("C6H12O6"), 180.0633881, places=6)
        self.assertTrue(formula_exact_mass("not-a-formula") != formula_exact_mass("C"))


if __name__ == "__main__":
    unittest.main()
