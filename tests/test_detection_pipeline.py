"""Regression tests without FITS data or Gaia/network requests."""
import unittest
from unittest.mock import patch

import numpy as np

from sda import detection_pipeline as pipeline
from sda import kernel
from sda import psf_fit


class MatchingTests(unittest.TestCase):
    def assertMatchesOracle(self, gabor, fft, radius):
        self.assertEqual(
            pipeline.match_candidates(gabor, fft, radius),
            pipeline.match_candidates(gabor, fft, radius, method="brute-force"),
        )

    def test_inclusive_radius_order_duplicates_and_many_to_one(self):
        radius = 2.0
        gabor = [(0., 0.), (0., 2.), (0., -2.), (0., 2.),
                 (0., np.nextafter(2., np.inf)), (2., 2.)]
        fft = [(0., 0.), (0., 0.)]
        self.assertEqual(
            pipeline.match_candidates(gabor, fft, radius),
            gabor[:4],
        )
        self.assertMatchesOracle(gabor, fft, radius)
        self.assertMatchesOracle([(3., 4.), (3., 4.0000001)], fft, 5.)

    def test_zero_radius_and_empty_catalogs(self):
        for gabor, fft in [([], []), ([(1., 2.)], []), ([], [(1., 2.)]),
                           ([(1., 2.), (1., 2.000001)], [(1., 2.)])]:
            self.assertMatchesOracle(gabor, fft, 0.)

    def test_nonfinite_coordinates(self):
        gabor = [(1., 2.), (np.nan, 0.), (0., np.inf)]
        fft = [(np.nan, 1.), (1., 2.), (np.inf, 0.)]
        self.assertMatchesOracle(gabor, fft, 2.)

    def test_randomized_equivalence(self):
        rng = np.random.default_rng(851)
        gabor, fft = rng.uniform(0, 100, (167, 2)), rng.uniform(0, 100, (233, 2))
        for radius in (0., 0.5, 2., 10., 100.):
            with self.subTest(radius=radius):
                self.assertMatchesOracle(gabor, fft, radius)

    def test_negative_radius_and_unknown_method(self):
        self.assertMatchesOracle([(1., 2.)], [(1., 2.)], -1.)
        with self.assertRaises(ValueError):
            pipeline.match_candidates([], [], method="unknown")


class FittingTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:31, :31]
        self.image = kernel.twoD_Moffat(
            (x, y), 100., 15.2, 14.7, 2.2, 1.7, 3.0, 0.2, 10.
        ).reshape(31, 31)

    def test_fit_diagnostics_preserve_parameters(self):
        original = psf_fit.moffat_psf(self.image, 15., 15.)
        info = {}
        observed = psf_fit.moffat_psf(self.image, 15., 15., diagnostics=info)
        self.assertIsNotNone(original)
        np.testing.assert_array_equal(original, observed)
        np.testing.assert_allclose(observed[:2], [15.2, 14.7], atol=1e-6)
        self.assertEqual(info["status"], "converged")
        self.assertGreater(info["nfev"], 0)
        self.assertIn(info["ier"], (1, 2, 3, 4))
        self.assertTrue(info["covariance_finite"])

    def test_fit_failure_and_empty_cutout(self):
        for error in (RuntimeError("solver failed"), ValueError("invalid input")):
            info = {}
            with patch("sda.psf_fit.optimize.curve_fit", side_effect=error):
                self.assertIsNone(psf_fit.moffat_psf(self.image, 15., 15.,
                                                    diagnostics=info))
            self.assertEqual(info["status"], type(error).__name__)
            self.assertEqual(info["message"], str(error))
            self.assertNotIn("nfev", info)
        info = {}
        self.assertIsNone(psf_fit.moffat_psf(self.image, 100., 100.,
                                            diagnostics=info))
        self.assertEqual(info["status"], "empty_cutout")

    def test_attempt_rows_link_to_matching_order(self):
        candidates = [(15., 15.), (100., 100.), (14., 15.)]
        original = pipeline.fit_candidates(self.image, candidates)
        rows = []
        observed = pipeline.fit_candidates(self.image, candidates, diagnostics=rows)
        np.testing.assert_array_equal(original, observed)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(observed), 2)
        self.assertEqual([r["candidate_index"] for r in rows], [0, 1, 2])
        self.assertEqual([(r["y"], r["x"]) for r in rows], candidates)
        self.assertEqual([r["status"] for r in rows],
                         ["converged", "empty_cutout", "converged"])
        self.assertTrue(all(r["elapsed_seconds"] >= 0 for r in rows))
        np.testing.assert_array_equal(pipeline.deduplicate(original),
                                      pipeline.deduplicate(observed))

    def test_no_candidates(self):
        rows = []
        self.assertEqual(pipeline.fit_candidates(self.image, [], rows), [])
        self.assertEqual(rows, [])

    def test_default_and_reduced_budgets_preserve_easy_fit(self):
        control = psf_fit.moffat_psf(self.image, 15., 15.)
        self.assertIsNotNone(control)
        for budget in (10000, 1000, 500, 250):
            with self.subTest(budget=budget):
                info = {}
                result = psf_fit.moffat_psf(self.image, 15., 15.,
                                            diagnostics=info, max_nfev=budget)
                np.testing.assert_array_equal(control, result)
                self.assertEqual(info["status"], "converged")
                self.assertLessEqual(info["nfev"], budget)

    def test_too_small_budget_records_failure(self):
        rows = []
        result = pipeline.fit_candidates(self.image, [(15., 15.)], rows,
                                         max_nfev=1)
        self.assertEqual(result, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "RuntimeError")
        self.assertIn("maximum number of function evaluations", rows[0]["message"])
        self.assertNotIn("nfev", rows[0])

    def test_budget_forwarded_with_and_without_diagnostics(self):
        for diagnostics in (None, []):
            with self.subTest(diagnostics=diagnostics):
                with patch("sda.psf_fit.optimize.curve_fit",
                           wraps=psf_fit.optimize.curve_fit) as solver:
                    pipeline.fit_candidates(self.image, [(15., 15.)],
                                            diagnostics, max_nfev=500)
                    self.assertEqual(solver.call_args.kwargs["maxfev"], 500)
        with patch("sda.psf_fit.optimize.curve_fit",
                   wraps=psf_fit.optimize.curve_fit) as solver:
            pipeline.fit_candidates(self.image, [(15., 15.)])
            self.assertEqual(solver.call_args.kwargs["maxfev"], 10000)

    def test_invalid_fit_budgets(self):
        for budget in (0, -1, 1.5, True, None):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                psf_fit.moffat_psf(self.image, 15., 15., max_nfev=budget)


if __name__ == "__main__":
    unittest.main()
