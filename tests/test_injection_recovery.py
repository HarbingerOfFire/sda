import unittest
import numpy as np
from research.injection_recovery import (inject_stamp, place_batch, score, wilson,
    summaries, replay, compare_rows, STAGES, synthetic_control)
from sda._preprocessing import preprocessing
from sda._quality import quality
from sda._raw import circle_weights
from scipy.ndimage import sobel,median_filter

CAL=dict(aperture_radius_pixels=4.,exposure_seconds=30.,zero_point=20.818984791870342,
         zero_point_random_error_mag=.0025)
CONFIG=dict(gabor_orientations=18,gabor_threshold=.5,fft_threshold=3.,psf_fwhm=3.,
    psf_beta=3.,psf_size=15,match_radius=2.,matching_method="kdtree",edge_margin=0,
    fit_max_nfev=500)


def star(x,y,mag=14.5):
    return dict(x=x,y=y,v_true=mag,fwhm_major=3.,fwhm_minor=2.5,beta=2.7,theta=.4)


def detection(i,x,y,snr=10.):
    return dict(candidate_index=i,x=x,y=y,aperture_complete=True,aperture_flux_counts=100.,
                aperture_flux_error_conditional=100/snr,v_model=17.,v_error_conditional=.1)


def tagged(i,x,y,snr=10.):
    a=detection(i,x,y,snr);return dict(a,**quality(a))


class QualityTests(unittest.TestCase):
    def test_quality_thresholds_inclusive_and_monotone(self):
        for n in (.1,3,5,10,100):
            r=quality(detection(1,0,0,n))
            self.assertAlmostEqual(r["conditional_snr"],n)
            self.assertEqual([r["pass_snr3"],r["pass_snr5"],r["pass_snr10"]],
                              [n>=3,n>=5,n>=10])

    def test_missing_invalid_uncertainty_never_passes(self):
        for v in (None,"",0.,-1.,float("nan"),float("inf")):
            a=detection(0,1,1);a["aperture_flux_error_conditional"]=v
            self.assertFalse(quality(a)["pass_snr3"])
        a=detection(0,1,1);a["aperture_complete"]=False
        self.assertEqual(quality(a)["quality_flag"],"incomplete_aperture")
        a=detection(0,1,1);a["v_model"]=None
        self.assertEqual(quality(a)["quality_flag"],"uncertainty_unavailable")

    def test_baseline_rejects_shifted_or_changed_identity(self):
        a=detection(0,1,1)
        compare_rows([a],[dict(a)],("x","y"),("candidate_index",))
        with self.assertRaises(ValueError):
            compare_rows([a],[dict(a,x=1.1)],("x","y"),("candidate_index",))
        with self.assertRaises(ValueError):
            compare_rows([a],[dict(a,candidate_index=2)],("x","y"),("candidate_index",))


class InjectionTests(unittest.TestCase):
    def test_noiseless_elliptical_injection_correct_aperture_normalization(self):
        src=star(55.23,60.81,17.8)
        sl,a,stats=inject_stamp(src,(128,128),4.,30.,CAL["zero_point"])
        yy,xx=np.mgrid[sl[0],sl[1]]
        flux=np.sum(a*circle_weights(xx,yy,src["x"],src["y"],4.))
        self.assertAlmostEqual(flux,30*10**(.4*(CAL["zero_point"]-17.8)),places=9)
        self.assertAlmostEqual(flux,stats["true_aperture_counts"],places=9)
        self.assertGreater(stats["injected_stamp_counts"],flux)
        self.assertLess(stats["quadrature_relative_error"],1e-3)

    def test_preprocessing_matches_original_pixel_operations(self):
        a=np.random.default_rng(1).normal(size=(40,50))
        expected=median_filter(np.hypot(sobel(a,axis=0,mode="mirror"),
            sobel(a,axis=1,mode="mirror")),size=7,mode="mirror")
        np.testing.assert_array_equal(preprocessing(a),expected)

    def test_balanced_sparse_placement_deterministic_and_nonmutating(self):
        image=np.full((320,320),500.)
        rows=[dict(x=float(x),y=float(y)) for x in range(45,280,60) for y in range(45,280,60)]
        stages={k:rows for k in STAGES}
        a,t=place_batch(image,stages,np.empty((0,2)),CAL,0,np.random.default_rng(4),1,
                        magnitudes=(15.5,))
        b,u=place_batch(image,stages,np.empty((0,2)),CAL,0,np.random.default_rng(4),1,
                        magnitudes=(15.5,))
        np.testing.assert_array_equal(a,b);self.assertEqual(t,u)
        np.testing.assert_array_equal(image,np.full(image.shape,500.))
        self.assertEqual(len(t),4)
        self.assertEqual(len({(r["crowd"],r["profile"]) for r in t}),4)
        for i,r in enumerate(t):
            self.assertGreaterEqual(r["nearest_control_px"],12 if r["crowd"]=="isolated" else 4.1)
            for q in t[:i]:
                self.assertGreater(max(abs(r["x"]-q["x"]),abs(r["y"]-q["y"])),52)
        self.assertAlmostEqual(float((a-image).sum()),sum(r["injected_stamp_counts"] for r in t),places=7)

    def test_no_silent_placement_exclusions(self):
        image=np.full((50,50),500.)
        with self.assertRaises(ValueError):
            place_batch(image,{k:[] for k in STAGES},np.empty((0,2)),CAL,0,np.random.default_rng(0))


class ScoringTests(unittest.TestCase):
    def truth(self,x,y):
        return dict(x=x,y=y,true_aperture_counts=100.,v_true=17.,trial=0,
                    crowd="isolated",profile="circular")

    def test_existing_control_never_awarded_injection_credit(self):
        base=[tagged(0,10,10,1)]
        altered=[tagged(1,10.1,10,10),tagged(2,40,40,6),tagged(3,90,90,4)]
        truth=[self.truth(10,10),self.truth(40,40)]
        out,delta=score(truth,base,altered,"raw",0)
        self.assertEqual([r["recovered"] for r in out],[False,True])
        self.assertEqual(delta["new_unattributed"],1)
        out,delta=score(truth,base,altered,"raw_snr5",0)
        self.assertEqual([r["recovered"] for r in out],[False,True])
        self.assertEqual(delta["promoted_control"],1)
        self.assertEqual(delta["new_unattributed"],0)
        out,_=score(truth,base,altered,"raw_snr10",0)
        self.assertFalse(any(r["recovered"] for r in out))

    def test_one_detection_cannot_recover_two_truths(self):
        out,delta=score([self.truth(10,10),self.truth(10.5,10)],[],
                        [tagged(1,10.1,10)],"raw",0)
        self.assertEqual(sum(r["recovered"] for r in out),1)
        self.assertEqual(delta["injection_recovered"],1)

    def test_wilson_boundary_and_nested_summary(self):
        self.assertEqual(wilson(0,0),(None,None))
        lo,hi=wilson(0,20);self.assertEqual(lo,0.);self.assertGreater(hi,0)
        lo,hi=wilson(20,20);self.assertAlmostEqual(hi,1.);self.assertLess(lo,1.)
        result=[]
        for trial in range(2):
            for stage in STAGES:
                truth=dict(self.truth(40,40),trial=trial)
                out,_=score([truth],[],[tagged(1,40,40)] if trial==0 else [],stage,trial)
                result.extend(out)
        rows,conv=summaries(result,2)
        pooled=next(r for r in rows if r["stage"]=="raw" and r["v_true"] is None)
        self.assertEqual(pooled["recovery"],.5)
        full=next(r for r in conv if r["stage"]=="raw" and r["v_true"] is None)
        self.assertEqual(full["absolute_change"],.5)


class ReplayTests(unittest.TestCase):
    def test_actual_pipeline_with_injected_pixels(self):
        rng=np.random.default_rng(1101);image=rng.normal(500,13.4,(256,256))
        for x in range(35,225,46):
            for y in range(35,225,46):
                src=dict(star(x+.17,y+.23,13.5),fwhm_minor=3.,beta=3.)
                sl,a,_=inject_stamp(src,image.shape,4.,30.,CAL["zero_point"])
                image[sl]+=a
        base,_=replay(image,CONFIG,0,CAL,13.4,None)
        altered,truth=place_batch(image,base,np.empty((0,2)),CAL,0,rng,1,magnitudes=(15.5,))
        stages,_=replay(altered,CONFIG,0,CAL,13.4,None)
        outcomes=[]
        for name in ("raw","raw_snr3","raw_snr5","raw_snr10"):
            out,d=score(truth,base["raw"],stages["raw"],name,0)
            outcomes.append({r["injection_id"] for r in out if r["recovered"]})
            self.assertEqual(d["injected_count"],d["retained_control"]+d["promoted_control"]+d["new_count"])
        self.assertTrue(outcomes[0])
        self.assertTrue(all(b<=a for a,b in zip(outcomes,outcomes[1:])))


if __name__=="__main__":
    unittest.main()
