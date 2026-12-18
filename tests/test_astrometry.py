"""Regression tests for offline astrometric diagnostics."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.astrometry import (bootstrap_median, controls, offset_validation,
                        rematch_translation, split_anchors, transitions,
                        translate_reference, validate_inputs)
from research.crossmatch import STAGES, write_csv
from research.photometry import image_sha256


class OffsetTests(unittest.TestCase):
    def test_split_disjoint_exhaustive_and_order_independent(self):
        ids = ["9", "21", "5", "333", "18"]
        raw = dict.fromkeys(range(5))
        train, test = split_anchors(raw, ids, 851)
        self.assertEqual(train & test, set())
        self.assertEqual(train | test, set(raw))
        self.assertEqual((train,test), split_anchors(dict.fromkeys(reversed(raw)), ids, 851))

    def test_known_translation_and_heldout_improvement(self):
        train = np.tile([.4,.7], (20,1))
        heldout = np.tile([.5,.6], (15,1))
        result, shift = offset_validation(train,heldout,200,851)
        np.testing.assert_allclose(shift,[-.4,-.7])
        self.assertAlmostEqual(result["test_median_after"], np.sqrt(.02))
        self.assertAlmostEqual(result["train_bias_dx_ci_low"], .4)
        self.assertGreater(result["test_improvement_ci_low"], 0)
        # The heldout values never affect the learned translation.
        _, different = offset_validation(train,heldout+5,200,851)
        np.testing.assert_array_equal(shift,different)

    def test_insufficient_training_or_holdout_is_unavailable(self):
        for n,k in [(0,20),(20,0),(9,10),(10,9)]:
            result, shift = offset_validation(np.zeros((n,2)), np.zeros((k,2)),200,1)
            self.assertIsNone(shift)
            self.assertIsNone(result["test_median_after"])

    def test_bootstrap_reproducible_and_pair_resampling(self):
        x = np.column_stack((np.arange(30),2*np.arange(30)))
        a = bootstrap_median(x,250,77)
        np.testing.assert_array_equal(a,bootstrap_median(x,250,77))
        np.testing.assert_allclose(a[:,1],2*a[:,0])


class ControlTests(unittest.TestCase):
    def test_toroidal_displacement_inside_common_region(self):
        g = np.array([[2.,2.],[17.,7.],[6.,13.]])
        shifted = translate_reference(g,3.,-2.,20,16,2)
        np.testing.assert_allclose(shifted,[[5.,12.],[4.,5.],[9.,11.]])
        np.testing.assert_allclose(translate_reference(shifted,-3.,2.,20,16,2),g)

    def test_displacements_far_from_matching_radius(self):
        shifts = list(controls(2,2048,2048,0))
        self.assertEqual(len(shifts),16)
        for scale,angle,dx,dy in shifts:
            self.assertAlmostEqual(np.hypot(dx,dy),2*scale)
        with self.assertRaisesRegex(ValueError,"too small"):
            list(controls(2,60,60,0))

    def test_rematch_identical_detection_pool_and_heldout_counts(self):
        d = np.array([[.1,5.],[11.,10.],[21.,20.]])
        g = np.array([[.1,5.],[10.,10.],[20.,20.]])
        result = rematch_translation(d,g,np.array([True,True,False]),{1,2},
                                      [-1,0],.5,40,40,0)
        self.assertEqual(result["common_detections"],2)
        self.assertEqual(result["excluded_detections"],1)
        self.assertEqual(result["before_associations"],0)
        self.assertEqual(result["after_associations"],2)
        self.assertEqual(result["after_bright"],1)
        self.assertEqual(result["test_recovered_after"],2)

    def test_recovery_transitions_count_identities_not_net_counts(self):
        states = dict(gabor={0,1},fft={0,1,2},matched={1,3},fitted={1,3},final={1})
        rows = list(transitions(states,np.array([True,True,True,False])))
        row = next(r for r in rows if r["from_stage"]=="fft" and
                   r["to_stage"]=="matched" and r["subset"]=="all")
        self.assertEqual((row["retained"],row["lost"],row["gained"]),(1,2,1))
        for row in rows:
            self.assertEqual(row["retained"]+row["lost"],row["from_recovered"])
            self.assertEqual(row["retained"]+row["gained"],row["to_recovered"])


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.d,self.g,self.c,self.x = [root/s for s in ["d","g","c","x"]]
        for p in (self.d,self.g,self.c,self.x):
            p.mkdir()
        self.l = root/"limits.json"
        def save(path, data):
            path.write_text(json.dumps(data))
        self.save = save
        image = dict(image_sha256="abc",image_shape=[200,200])
        save(self.l,dict(**image,selected=dict(limiting_magnitude=15.,
                                              conditional_uncertainty_mag=.5,snr=5.)))
        save(self.d/"run.json",dict(**image,config=dict(edge_margin=0),
                                   counts=dict.fromkeys(STAGES,2)))
        save(self.g/"expected_stars.json",dict(image_sha256="abc",gaia_release="DR3",
            query_g_ceiling_mag=17.,query_count_verified=True,query_expected=2,query_returned=2,
            edge_margin_pixels=0,footprint_sources_with_g=2,eligible_sources=2,snr=5.,
            central_limit=15.,brighter_limit=14.5,fainter_limit=15.5,
            count_brighter=1,count_central=1,count_fainter=1))
        self.g_rows=[dict(source_id="9007199254740993",x_pix=20,y_pix=20,V_est=14,
                          eligible_color=True,brighter_than_limit=True),
                     dict(source_id="9007199254740994",x_pix=40,y_pix=40,V_est=16,
                          eligible_color=True,brighter_than_limit=False)]
        write_csv(self.g/"gaia_footprint.csv",list(self.g_rows[0]),self.g_rows)
        self.cal_rows=[dict(source_id=self.g_rows[0]["source_id"],x_pixel=20.2,y_pixel=20.3)]
        self.cal_path=self.c/"jc_v_calibration_stars.csv"
        write_csv(self.cal_path,list(self.cal_rows[0]),self.cal_rows)
        self.cal_meta=dict(**image,calibration_stars=1,
                           calibration_csv_sha256=image_sha256(self.cal_path))
        save(self.c/"calibration.json",self.cal_meta)
        for stage in STAGES:
            (self.x/stage).mkdir()
            write_csv(self.d/(stage+".csv"),["x","y"],[dict(x=20.3,y=20.2),dict(x=40.1,y=40.4)])
            write_csv(self.x/stage/"matches.csv",["detection_index","source_id"],
                      [dict(detection_index=i,source_id=r["source_id"]) for i,r in enumerate(self.g_rows)])
        self.cross=dict(**image,detection_image_provenance="verified_same_fits_fingerprint",
            gaia_catalog_sha256=image_sha256(self.g/"gaia_footprint.csv"),
            detection_run_sha256=image_sha256(self.d/"run.json"),
            detection_catalog_sha256={s:image_sha256(self.d/(s+".csv")) for s in STAGES},
            match_strategy="max_cardinality_minimum_total_distance",common_edge_margin_pixels=0,
            primary_radius_pixels=2.,bright_limit=14.5,magnitude_limit=15.,faint_limit=15.5)
        save(self.x/"crossmatch.json",self.cross)

    def load(self):
        return validate_inputs(self.d,self.g,self.l,self.c,self.x)

    def test_verified_input_and_large_source_ids(self):
        data = self.load()
        self.assertEqual(data[4], [r["source_id"] for r in self.g_rows])
        self.assertEqual(len(data[9]),1)
        self.assertEqual(data[-1],1)

    def test_reject_modified_calibration_csv(self):
        self.cal_path.write_text(self.cal_path.read_text()+"\n")
        with self.assertRaisesRegex(ValueError,"Calibration CSV fingerprint"):
            self.load()

    def test_reject_calibration_for_other_image(self):
        self.save(self.c/"calibration.json",dict(self.cal_meta,image_sha256="wrong"))
        with self.assertRaisesRegex(ValueError,"FITS provenance"):
            self.load()

    def test_reject_modified_detection_catalog(self):
        (self.d/"gabor.csv").write_text("x,y\n20,20\n40,40\n")
        with self.assertRaisesRegex(ValueError,"gabor input fingerprint"):
            self.load()

    def test_reject_modified_association_id(self):
        write_csv(self.x/"gabor"/"matches.csv",["detection_index","source_id"],
                  [dict(detection_index=0,source_id=self.g_rows[1]["source_id"]),
                   dict(detection_index=1,source_id=self.g_rows[0]["source_id"])])
        with self.assertRaisesRegex(ValueError,"saved/recomputed associations"):
            self.load()


if __name__ == "__main__":
    unittest.main()
