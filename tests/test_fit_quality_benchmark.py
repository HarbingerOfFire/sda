"""Regression tests for position-only and bounded-retry semantics."""
import unittest
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fit_quality_benchmark import (main,POSITION_ARMS,anchor_stats,dedup_rows,
    fixed_cohort,nearest_gabor,positions_for,retry_failures,verify_lineage)


def seed(i,x,y=10.):
    return dict(candidate_index=i,x=x,y=y,origin="fft",origin_index=i)


def fit(i,x,y=10.,amplitude=10.):
    return dict(candidate_index=i,x=x,y=y,amplitude=amplitude,
                alpha_x=1.,alpha_y=1.,beta=2.5,theta=0.,offset=0.)


class PositionTests(unittest.TestCase):
    def test_inclusive_automatic_gate_and_no_gaia_input(self):
        cohort=[(seed(0,10.),fit(0,10.5)),(seed(1,20.),fit(1,20.6))]
        rows=positions_for(cohort,"gate_0p5")
        self.assertEqual([a["position_origin"] for a in rows],["fit","seed"])
        self.assertEqual([a["x"] for a in rows],[10.5,20.])
        self.assertTrue(all("amplitude" not in a for a in rows))

    def test_fixed_footprint_excludes_both_types_of_boundary_crossing(self):
        seeds=[seed(0,.5),seed(1,5.),seed(2,20.)]
        final=[fit(0,2.),fit(1,.5),fit(2,21.)]
        cohort=fixed_cohort(seeds,final,100,100,1)
        self.assertEqual(len(cohort),1)
        for arm in POSITION_ARMS:
            rows=positions_for(cohort,arm)
            self.assertEqual([a["candidate_index"] for a in rows],[2])

    def test_different_position_arms_keep_original_order_and_ids(self):
        cohort=[(seed(1,10.),fit(1,10.8)),(seed(0,20.),fit(0,23.))]
        for arm in POSITION_ARMS:
            self.assertEqual([a["candidate_index"] for a in positions_for(cohort,arm)],[1,0])
        self.assertEqual([a["position_origin"] for a in positions_for(cohort,"gate_1")],
                         ["fit","seed"])

    def test_gabor_support_inclusive_radius_and_empty_list(self):
        s=[seed(0,10.),seed(1,20.)]
        self.assertEqual(nearest_gabor(s,np.array([[12.,10.]]),2.),[(2.,True),(8.,False)])
        self.assertEqual(nearest_gabor(s,np.empty((0,2)),2.),[(None,False),(None,False)])

    def test_raw_anchor_comparison_freezes_unambiguous_seed_pairs(self):
        cohort=[(seed(0,10.),fit(0,10.25)),(seed(1,20.),fit(1,25.))]
        arms={a:positions_for(cohort,a) for a in POSITION_ARMS}
        stats=anchor_stats(arms,cohort,{"selected":{0:(3,True),1:(4,False)}},
                           {3:np.array([10.25,10.]),4:np.array([20.,10.])},200)
        self.assertEqual(stats[0]["anchors"],1)
        self.assertEqual(stats[0]["median_sep_px"],0.)
        self.assertEqual(stats[1]["median_sep_px"],.25)
        self.assertAlmostEqual(stats[1]["paired_improvement_median"],-.25)
        self.assertEqual(stats[1]["worsened"],1)


class LineageTests(unittest.TestCase):
    def test_dedup_preserves_identity_and_amplitude_order(self):
        rows=[fit(0,10.,amplitude=1.),fit(1,10.1,amplitude=2.),fit(2,30.,amplitude=3.)]
        self.assertEqual([r["candidate_index"] for r in dedup_rows(rows)],[2,1])

    def test_verify_lineage_rejects_changed_final_or_attempt(self):
        seeds=[seed(0,10.),seed(1,30.)]
        attempts=[dict(candidate_index=i,x=s["x"],y=s["y"],status="converged",nfev=10)
                  for i,s in enumerate(seeds)]
        fitted=[fit(0,10.),fit(1,30.)];final=dedup_rows(fitted)
        verify_lineage(seeds,attempts,fitted,final)
        with self.assertRaisesRegex(ValueError,"deduplication"):
            verify_lineage(seeds,attempts,fitted,final[::-1])
        with self.assertRaisesRegex(ValueError,"identity"):
            verify_lineage(seeds,attempts[::-1],fitted,final)

    def test_retry_only_original_budget_exhaustions_and_all_three_caps(self):
        seeds=[seed(0,10.),seed(1,20.),seed(2,30.)]
        message="Optimal parameters not found: The maximum number of function evaluations is exceeded."
        attempts=[dict(candidate_index=0,status="RuntimeError",message=message),
                  dict(candidate_index=1,status="converged",message=""),
                  dict(candidate_index=2,status="ValueError",message="bad input")]
        calls=[]
        def fake(image,x,y,*,diagnostics,max_nfev):
            calls.append((x,max_nfev))
            if max_nfev==500:
                diagnostics.update(status="RuntimeError",message=message)
                return None
            diagnostics.update(status="converged",message="",nfev=600,covariance_finite=True)
            return (x,y,10.,1.,1.,2.5,0.,0.)
        with patch("fit_quality_benchmark.moffat_psf",side_effect=fake):
            failed,records,results=retry_failures(None,seeds,attempts,500)
        self.assertEqual(failed,[0])
        self.assertEqual(calls,[(10.,500),(10.,1000),(10.,2000)])
        self.assertEqual(len(records),3)
        self.assertEqual(results[1000],results[2000])
        self.assertEqual(results[1000][0]["candidate_index"],0)

    def test_retry_aborts_if_control_no_longer_fails(self):
        s=[seed(0,10.)];a=[dict(candidate_index=0,status="RuntimeError",
                              message="maximum number of function evaluations")]
        def fake(image,x,y,*,diagnostics,max_nfev):
            diagnostics.update(status="converged",message="")
            return (x,y,10.,1.,1.,2.5,0.,0.)
        with patch("fit_quality_benchmark.moffat_psf",side_effect=fake):
            with self.assertRaisesRegex(ValueError,"did not reproduce"):
                retry_failures(None,s,a,500)


class EndToEndTests(unittest.TestCase):
    def test_pr8_to_pr9_full_synthetic_replay(self):
        import test_selection_benchmark as fixture_module
        from selection_benchmark import main as pr8_main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args,image,fits=fixture_module.EndToEndTests().fixture(root)
            p8=root/"pr8";p9=root/"pr9"
            with patch.dict(sys.modules,{"gradient_median":SimpleNamespace(
                 gradient_median=lambda _: (image,{}))}),contextlib.redirect_stdout(io.StringIO()):
                pr8_main(args+["--input",str(fits),"--output",str(p8)])
                main(args+["--pr8",str(p8),"--input",str(fits),"--output",str(p9)])
            report=json.loads((p9/"fit_quality_benchmark.json").read_text())
            self.assertTrue(report["retry_completed"])
            self.assertEqual(report["fixed_cohort_count"],2)
            self.assertTrue((p9/"retry_1000.csv").exists())
            self.assertTrue((p9/"retry_2000.csv").exists())


if __name__=="__main__":
    unittest.main()
