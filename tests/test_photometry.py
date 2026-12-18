"""Offline calibration algebra, validation and catalog-population tests."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.expected_stars import (build_queries, eligible_v, g_query_limit,
                            inside_image, validate_query_count)
from sda.photometry import FLUX_BASIS, exposure_seconds, instrumental_magnitude, require_integrated_counts
from research.photometry import (
    catalog_count,
    gaia_to_johnson_v,
    legacy_calibration,
    limiting_magnitude,
    summarize_zero_point,
)
from research.sig_lim import load_calibration


class PhotometryTests(unittest.TestCase):
    def test_rate_and_magnitude_consistency(self):
        self.assertAlmostEqual(instrumental_magnitude(300, 30), -2.5)
        self.assertAlmostEqual(instrumental_magnitude(600, 60), -2.5)

    def test_exposure_required_and_override(self):
        self.assertEqual(exposure_seconds({"EXPTIME": 30}), (30.0, "EXPTIME"))
        self.assertEqual(exposure_seconds({"EXPTIME": 0, "EXPOSURE": 10}), (10., "EXPOSURE"))
        self.assertEqual(exposure_seconds({}, 2), (2., "override"))
        for header in ({}, {"EXPTIME": 0}, {"EXPTIME": float("nan")}):
            with self.assertRaises(ValueError):
                exposure_seconds(header)
        with self.assertRaises(ValueError):
            exposure_seconds({}, -1)

    def test_rate_bunit_rejected(self):
        for unit in ("ADU/s", "electron / sec", "count s-1", "electron s**-1"):
            with self.subTest(unit=unit), self.assertRaises(ValueError):
                require_integrated_counts({"BUNIT": unit})
        require_integrated_counts({"BUNIT": "ADU"})

    def test_30_second_correction(self):
        a = limiting_magnitude(20.81898, 1, 12, 23.2, 1)
        b = limiting_magnitude(20.81898, 30, 12, 23.2, 1)
        self.assertAlmostEqual(b["limiting_magnitude"] - a["limiting_magnitude"],
                               2.5 * np.log10(30))
        self.assertAlmostEqual(a["limiting_flux_counts"], b["limiting_flux_counts"])
        self.assertAlmostEqual(b["limiting_flux_counts_per_second"], a["limiting_flux_counts"] / 30)

    def test_threshold_and_noise_area(self):
        a = limiting_magnitude(20, 30, 10, 50, 1)
        b = limiting_magnitude(20, 30, 10, 50, 5)
        self.assertAlmostEqual(a["limiting_magnitude"] - b["limiting_magnitude"], 2.5*np.log10(5))
        c = limiting_magnitude(20, 30, 10, 200, 1)
        self.assertAlmostEqual(a["limiting_magnitude"] - c["limiting_magnitude"], 2.5*np.log10(2))

    def test_conditional_uncertainty_propagation(self):
        row = limiting_magnitude(20, 30, 10, 50, 5, 0.1, sigma_error=1,
                                 area_error=10, systematic_mag=.2)
        self.assertAlmostEqual(row["conditional_uncertainty_mag"],
                               np.sqrt(.1**2+.2**2+2*(2.5/np.log(10)*.1)**2))
        conditional = limiting_magnitude(20, 30, 10, 50, 5, 0.1)
        self.assertEqual(conditional["uncertainty_components_mag"], {"zero_point_random_mag": 0.1})

    def test_invalid_flux_and_snr(self):
        for flux in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                instrumental_magnitude(flux, 30)
        for bad in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                limiting_magnitude(20, 30, 10, 50, bad)

    def test_bootstrap_median_reproducible(self):
        values = [19.9, 20, 20.1, 20.2]
        a = summarize_zero_point(values, repeats=100)
        b = summarize_zero_point(values, repeats=100)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["zero_point"], 20.05)
        self.assertGreater(a["zero_point_random_error_mag"], 0)

    def test_legacy_csv_algebra_and_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cal.csv"
            g = np.array([15., 16., 17.])
            c = np.array([.5, 1.0, 2.0])
            v = gaia_to_johnson_v(g, c)
            zp = np.array([20.0, 20.1, 20.2])
            inst = v - zp
            flux = 30 * 10**(-0.4 * inst)
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["flux", "instrumental_mag", "V_gaia", "zero_point", "gaia_G", "BP_RP"])
                writer.writerows(zip(flux, inst, v, zp, g, c))
            result = legacy_calibration(path, 30, 4)
            self.assertAlmostEqual(result["zero_point"], 20.1)
            self.assertFalse(result["image_identity_verified"])
            with self.assertRaises(ValueError):
                legacy_calibration(path, 1, 4)

    def test_fresh_calibration_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps(dict(flux_basis=FLUX_BASIS,
                calibration_model="median_no_color_term", color_min=0, color_max=3,
                image_sha256="abc", exposure_seconds=30)))
            self.assertTrue(load_calibration(path, "abc", 30)["image_identity_verified"])
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_calibration(path, "other", 30)
            with self.assertRaisesRegex(ValueError, "exposure"):
                load_calibration(path, "abc", 1)


class CatalogTests(unittest.TestCase):
    def test_g_query_depth_covers_all_eligible_colors(self):
        color = np.linspace(0., 3., 10001)
        self.assertTrue(np.all(gaia_to_johnson_v(0., color) > 0.))
        self.assertAlmostEqual(g_query_limit(17.8, .02, 0.), 17.82)
        self.assertAlmostEqual(g_query_limit(17.8, .02), 18.82)
        with self.assertRaises(ValueError):
            g_query_limit(17.8, .02, -1)

    def test_count_and_data_queries_have_identical_predicates(self):
        count, rows = build_queries(359.6, 61.2, .4, 18.8200000001, 50000)
        self.assertIn("SELECT COUNT(*)", count)
        self.assertIn("SELECT TOP 50001", rows)
        self.assertEqual(count.split("FROM", 1)[1], rows.split("FROM", 1)[1])
        self.assertIn("phot_g_mean_mag <= 18.820000001", rows)

    def test_silent_archive_cap_rejected(self):
        validate_query_count(12000, 12000, 50000)
        validate_query_count(50000, 50000, 50000)
        with self.assertRaisesRegex(RuntimeError, "Incomplete Gaia result"):
            validate_query_count(55000, 50000, 100000)
        with self.assertRaisesRegex(RuntimeError, "exceeds safety limit"):
            validate_query_count(50001, None, 50000)
        with self.assertRaisesRegex(RuntimeError, "Incomplete Gaia result"):
            validate_query_count(12000, 11999, 50000)

    def test_shared_color_domain(self):
        v, color, finite, eligible = eligible_v(
            [15., 15., 15., 15., 15.], [16., 18., np.nan, 14., 15.], [15., 15., 15., 15., 15.])
        np.testing.assert_array_equal(eligible, [True, True, False, False, True])
        np.testing.assert_array_equal(finite, [True, True, False, True, True])
        self.assertAlmostEqual(v[0], gaia_to_johnson_v(15, 1))
        self.assertTrue(np.isnan(v[3]))

    def test_footprint_bounds_and_edge_margin(self):
        x = np.array([0., 1., 9., 10., -1., np.nan])
        y = np.full(x.shape, 2.)
        np.testing.assert_array_equal(inside_image(x, y, 10, 10, 0),
                                      [True, True, True, False, False, False])
        np.testing.assert_array_equal(inside_image(x, y, 10, 10, 1),
                                      [False, True, False, False, False, False])

    def test_catalog_counts_at_shifted_limits(self):
        result = catalog_count([14., 15., 16., 17., np.nan, 18.], 16, 1)
        self.assertEqual((result["count_brighter"], result["count_central"],
                          result["count_fainter"]), (2, 3, 4))


if __name__ == "__main__":
    unittest.main()
