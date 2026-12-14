import unittest

from experiment.compare_seeds import exact_mcnemar, flag


class PairedTests(unittest.TestCase):
    def test_exact_tails(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(5, 0), 0.0625)
        self.assertEqual(exact_mcnemar(1, 5), exact_mcnemar(5, 1))
        self.assertAlmostEqual(exact_mcnemar(17, 14), 0.72010013)

    def test_missing_prediction_flag(self):
        with self.assertRaises(ValueError):
            flag("")
