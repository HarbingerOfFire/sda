"""Offline scientific association and denominator regression tests."""
import itertools
import unittest

import numpy as np

from research.crossmatch import (extent_and_provenance, gaia_arrays, inside,
                        magnitude_bins, one_to_one, summarize)


class AssignmentTests(unittest.TestCase):
    def test_maximum_cardinality_beats_greedy(self):
        d = [[0., 0.], [1.5, 0.]]
        g = [[.5, 0.], [-.9, 0.]]
        pairs, dd, gd = one_to_one(d, g, 1.)
        self.assertEqual(pairs, [(0,1), (1,0)])
        np.testing.assert_array_equal(dd, [2,1])
        np.testing.assert_array_equal(gd, [2,1])

    def test_minimum_distance_among_full_assignments(self):
        d = [[0., 0.], [1., 0.]]
        g = [[.9, 0.], [.1, 0.]]
        self.assertEqual(one_to_one(d, g, 2.)[0], [(0,1),(1,0)])

    def test_exact_match_and_inclusive_radius(self):
        d = [[0., 0.], [3., 4.], [0., np.nextafter(5., np.inf)]]
        g = [[0., 0.], [0., 0.]]
        pairs, dd, gd = one_to_one(d, g, 5.)
        self.assertEqual(len(pairs), 2)
        self.assertEqual({i for i,j in pairs}, {0,1})
        self.assertEqual(len({j for i,j in pairs}), 2)
        np.testing.assert_array_equal(dd,[2,2,0])
        np.testing.assert_array_equal(gd,[2,2])

    def test_no_duplicate_reference_assignments(self):
        pairs, dd, gd = one_to_one([[0.,0.],[.1,0.],[.2,0.]], [[0.,0.]], 1.)
        self.assertEqual(pairs, [(0,0)])
        self.assertEqual(gd.tolist(), [3])

    def test_empty_and_no_neighbors(self):
        for d,g in [([],[]), ([[0.,0.]],[]), ([],[[0.,0.]]), ([[0.,0.]],[[5.,5.]])]:
            pairs, dd, gd = one_to_one(d,g,1.)
            self.assertEqual(pairs, [])
            self.assertEqual(dd.tolist(), [0]*len(d))
            self.assertEqual(gd.tolist(), [0]*len(g))
        for r in (0,-1,np.nan,np.inf):
            with self.assertRaises(ValueError):
                one_to_one([],[],r)

    def test_random_small_graph_objective_against_exhaustive_oracle(self):
        rng = np.random.default_rng(851)
        for _ in range(15):
            d,g = rng.uniform(0,4,(4,2)),rng.uniform(0,4,(4,2))
            radius = 1.9
            dist = np.linalg.norm(d[:,None,:]-g[None,:,:],axis=2)
            best = (0, 0.)
            for assignment in itertools.product(range(-1,len(g)),repeat=len(d)):
                assigned = [(i,j) for i,j in enumerate(assignment) if j>=0]
                if len({j for i,j in assigned}) != len(assigned):
                    continue
                if any(dist[i,j]>radius for i,j in assigned):
                    continue
                key = (-len(assigned),sum(dist[i,j] for i,j in assigned))
                best = min(best,key)
            pairs, _, _ = one_to_one(d,g,radius)
            self.assertEqual(-len(pairs),best[0])
            self.assertAlmostEqual(sum(dist[i,j] for i,j in pairs),best[1])


class EvaluationTests(unittest.TestCase):
    def test_all_catalog_associations_not_just_bright(self):
        d = np.array([[1.,1.],[2.,2.],[3.,3.],[9.,9.]])
        g = np.array([[1.,1.],[2.,2.],[3.,3.],[5.,5.]])
        v = np.array([15.,18.,np.nan,16.])
        eligible = np.isfinite(v)
        meta = dict(central_limit=17.,brighter_limit=15.5,fainter_limit=18.)
        p,dd,gd=one_to_one(d,g,.5)
        result,assoc=summarize(d,g,v,eligible,meta,p,dd,gd)
        self.assertEqual(result["matched"],3)
        self.assertEqual(result["matched_bright"],1)
        self.assertEqual(result["matched_fainter_eligible"],1)
        self.assertEqual(result["matched_ineligible"],1)
        self.assertEqual(result["bright_catalog"],2)
        self.assertEqual(result["association_fraction"],.75)
        self.assertEqual(result["bright_catalog_recovery"],.5)
        self.assertEqual(result["fainter_recovery"],2/3)
        self.assertEqual(result["brighter_recovery"],1.)
        bins=magnitude_bins(v,eligible,assoc,17.)
        self.assertEqual(sum(r["eligible_bright_sources"] for r in bins),2)
        self.assertEqual(sum(r["recovered"] for r in bins),1)

    def test_empty_denominator_is_undefined(self):
        d,g=np.empty((0,2)),np.empty((0,2))
        result,_=summarize(d,g,np.array([]),np.array([],dtype=bool),
            dict(central_limit=17.,brighter_limit=16.,fainter_limit=18.),[],[],[])
        self.assertIsNone(result["association_fraction"])
        self.assertIsNone(result["bright_catalog_recovery"])
        self.assertIsNone(result["median_separation_px"])

    def test_common_footprint(self):
        xy=np.array([[0.,2.],[1.,2.],[9.,2.],[10.,2.],[np.nan,2.]])
        np.testing.assert_array_equal(inside(xy,10,10,1),[False,True,False,False,False])

    def test_provenance_verification_and_legacy_opt_in(self):
        gaia=dict(query_count_verified=True,query_expected=4,query_returned=4,
                  gaia_release="DR3",query_g_ceiling_mag=18.,image_sha256="abc",
                  central_limit=17.,brighter_limit=16.9,fainter_limit=17.1,snr=5.)
        limits=dict(image_sha256="abc",image_shape=[10,20],image_path="ref/ref.fits",
                    selected=dict(limiting_magnitude=17.,conditional_uncertainty_mag=.1,snr=5.))
        run=dict(config={"input":"ref/ref.fits"},image_sha256="abc",image_shape=[10,20])
        self.assertEqual(extent_and_provenance(run,gaia,limits,False),
                         (20,10,"verified_same_fits_fingerprint"))
        with self.assertRaisesRegex(ValueError,"fingerprints differ"):
            extent_and_provenance(dict(run,image_sha256="other"),gaia,limits,False)
        with self.assertRaisesRegex(ValueError,"not count-verified"):
            extent_and_provenance(run,dict(gaia,query_count_verified=False),limits,False)
        legacy=dict(config={"input":"ref/ref.fits"})
        with self.assertRaisesRegex(ValueError,"Historical detection"):
            extent_and_provenance(legacy,gaia,limits,False)
        self.assertEqual(extent_and_provenance(legacy,gaia,limits,True)[2],
                         "legacy_same_path_assumed")

    def test_gaia_ids_as_strings_and_count_validation(self):
        rows=[dict(source_id="2011955409528678528",x_pix="1",y_pix="2",
                   eligible_color="True",V_est="15",brighter_than_limit="True"),
              dict(source_id="2011955409528678529",x_pix="2",y_pix="3",
                   eligible_color="False",V_est="",brighter_than_limit="False")]
        meta=dict(footprint_sources_with_g=2,edge_margin_pixels=0,eligible_sources=1,
                  brighter_limit=14.,central_limit=15.,fainter_limit=16.,
                  count_brighter=0,count_central=1,count_fainter=1)
        xy,v,eligible=gaia_arrays(rows,meta,10,10)
        self.assertEqual(eligible.tolist(),[True,False])
        self.assertTrue(np.isnan(v[1]))
        with self.assertRaisesRegex(ValueError,"unique"):
            gaia_arrays([rows[0],rows[0]],meta,10,10)
        with self.assertRaisesRegex(ValueError,"central magnitude"):
            gaia_arrays(rows,dict(meta,count_central=0),10,10)


if __name__ == "__main__":
    unittest.main()
