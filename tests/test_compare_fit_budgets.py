"""Test exact catalog regression checks using small temporary run exports."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from research.compare_fit_budgets import compare_runs, load_run


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make_run(self, name, budget=10000, edge_margin=0, shift=False,
                 successful=0, invalid_index=False, covariance="True"):
        directory = self.root / name
        directory.mkdir()
        points = [["x", "y"], ["1.0", "2.0"], ["3.0", "4.0"]]
        fit = [["x", "y", "amplitude", "alpha_x", "alpha_y", "beta", "theta", "offset"],
               ["1.1" if shift else "1.0", "2.0", "5.0", "2.0", "2.0", "3.0", "0.0", "1.0"]]
        for file in ("gabor", "fft", "matched", "fitted", "final"):
            with (directory / f"{file}.csv").open("w", newline="") as handle:
                csv.writer(handle).writerows(fit if file in ("fitted", "final") else points)
        with (directory / "fit_diagnostics.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["candidate_index", "x", "y", "elapsed_seconds",
                             "status", "nfev", "ier", "covariance_finite", "message"])
            for i, (x, y) in enumerate(points[1:]):
                row = [i if not invalid_index else 99, x, y, 0.1]
                row += (["converged", 12, 2, covariance, "ok"] if i == successful
                        else ["RuntimeError", "", "", "", "budget exceeded"])
                writer.writerow(row)
        metadata = dict(config=dict(input="ref/ref.fits", output=name, no_show=True,
                                    fit_max_nfev=budget, edge_margin=edge_margin),
                        counts=dict(gabor=2, fft=2, matched=2, fitted=1, final=1),
                        versions=dict(numpy="test", scipy="test"),
                        stage_seconds=dict(fitting=0.2), compute_seconds=0.3)
        (directory / "run.json").write_text(json.dumps(metadata))
        return directory

    def test_identical_catalogs_with_different_budgets(self):
        control = load_run(self.make_run("control"))
        experiment = load_run(self.make_run("experiment", budget=250))
        self.assertEqual(compare_runs(control, experiment), [])
        self.assertEqual(experiment["max_successful_nfev"], 12)
        self.assertAlmostEqual(experiment["failed_seconds"], 0.1)

    def test_equal_counts_do_not_hide_shifted_parameters(self):
        control = load_run(self.make_run("control"))
        experiment = load_run(self.make_run("shifted", budget=250, shift=True))
        self.assertTrue(any("fitted.csv differs" in d for d in compare_runs(control, experiment)))
        self.assertTrue(any("final.csv differs" in d for d in compare_runs(control, experiment)))

    def test_detect_lost_and_gained_candidates(self):
        control = load_run(self.make_run("control"))
        experiment = load_run(self.make_run("swapped", budget=250, successful=1))
        differences = compare_runs(control, experiment)
        self.assertTrue(any("formerly successful fits lost" in d for d in differences))
        self.assertTrue(any("new successful fits" in d for d in differences))

    def test_detect_non_budget_configuration_change(self):
        control = load_run(self.make_run("control"))
        experiment = load_run(self.make_run("edge", budget=250, edge_margin=8))
        self.assertIn("non-budget configuration differs", compare_runs(control, experiment))

    def test_reject_misaligned_fit_diagnostics(self):
        with self.assertRaisesRegex(ValueError, "does not match candidate"):
            load_run(self.make_run("bad", invalid_index=True))

    def test_detect_changed_covariance_flag(self):
        control = load_run(self.make_run("control"))
        experiment = load_run(self.make_run("cov", budget=250, covariance="False"))
        self.assertTrue(any("covariance flags changed" in d
                            for d in compare_runs(control, experiment)))


if __name__ == "__main__":
    unittest.main()
