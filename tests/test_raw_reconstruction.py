"""Numerical raw-photometry and reconstruction regressions."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from raw_reconstruction import (alpha_from_fwhm, aperture_inside, aperture_model_flux,
    background_map,circle_weights,fit_source,main,photometry,pixel_profile,render,residual_stats)
from photometry import image_sha256,FLUX_BASIS


class NumericalTests(unittest.TestCase):
    def test_exact_fractional_circle_area_and_symmetry(self):
        yy,xx=np.mgrid[-8:9,-8:9]
        for x,y in [(0.,0.),(.2,.3),(.5,.5),(-.43,.21)]:
            a=circle_weights(xx,yy,x,y,4.)
            self.assertAlmostEqual(a.sum(),np.pi*16,places=10)
            self.assertTrue(np.all((a>=0)&(a<=1)))
            np.testing.assert_allclose(a,circle_weights(yy,xx,y,x,4.),atol=1e-12)

    def test_integrated_model_flux_and_aperture_not_total(self):
        p=np.array([100.,3.,50.23,49.84,20.])
        a=aperture_model_flux(p,4.,3)
        b=aperture_model_flux(p,4.,5)
        total=100*np.pi*alpha_from_fwhm(3.)**2/2
        self.assertLess(a,total)
        self.assertLess(abs(a-b)/a,1e-3)
        row=photometry(p,np.eye(5)*.0001,4.,30.,20.,.01,100,100)
        self.assertAlmostEqual(row["v_model"],20.-2.5*np.log10(a/30))
        self.assertGreater(row["v_error_conditional"],.01)

    def test_incomplete_aperture_not_calibrated(self):
        p=np.array([100.,3.,.1,50.,0.])
        row=photometry(p,None,4.,30.,20.,.01,100,100)
        self.assertFalse(row["aperture_complete"])
        self.assertIsNone(row["v_model"])
        self.assertTrue(aperture_inside(3.5,3.5,4,10,10))

    def test_background_mask_and_interpolation(self):
        yy,xx=np.mgrid[:128,:128]
        image=np.full(xx.shape,500.)
        image[63:66,63:66]+=1000
        bg,mask,tiles=background_map(image,[dict(x=64.,y=64.)],tile=32)
        np.testing.assert_allclose(bg,500.)
        self.assertFalse(mask[64,64])
        self.assertEqual(len(tiles),16)

    def test_render_only_stellar_flux_and_residual(self):
        models=[dict(amplitude=100.,fwhm_px=3.,x=50.4,y=49.6,local_offset=30.)]
        a=render((100,100),models)
        self.assertAlmostEqual(a.sum(),models[0]["rendered_flux_counts"])
        self.assertLess(a.sum(),100*np.pi*alpha_from_fwhm(3.)**2/2)
        bg=np.ones(a.shape)*500
        rows=residual_stats(bg+a,bg,a,np.ones(a.shape,dtype=bool))
        self.assertAlmostEqual(rows[1]["rms"],0.,places=12)
        self.assertGreater(rows[0]["rms"],0.)


class FitTests(unittest.TestCase):
    def test_noiseless_source_recovers_flux_width_and_centroid(self):
        yy,xx=np.mgrid[:80,:80]
        truth=np.array([350.,3.4,39.8,41.15,2.])
        image=truth[0]*pixel_profile(xx,yy,*truth[[2,3,1]])+truth[4]
        q=dict(x=40.,y=41.);s=dict(x=40.,y=41.)
        status,p,cov=fit_source(image,q,s,cKDTree([[40,41]]),0,10.)
        self.assertEqual(status["status"],"accepted")
        np.testing.assert_allclose(p,truth,rtol=1e-4,atol=1e-4)
        self.assertIsNotNone(cov)

    def test_radial_guard_and_no_core_or_saturation(self):
        yy,xx=np.mgrid[:80,:80]
        image=200*pixel_profile(xx,yy,41.2,41.2,3.)
        q=s=dict(x=40.,y=40.)
        t=cKDTree([[40,40]])
        status,p,_=fit_source(image,q,s,t,0,10.)
        if p is not None:self.assertLessEqual(np.hypot(p[2]-40,p[3]-40),1+1e-10)
        mask=np.zeros(image.shape,dtype=bool);mask[40,40]=True
        status,p,_=fit_source(image,q,s,t,0,10.,saturated=mask)
        self.assertEqual(status["status"],"saturation_flag")
        self.assertIsNone(p)

    def test_duplicate_proposals_do_not_share_pixels(self):
        image=np.ones((40,40))
        t=cKDTree([[20,20],[20,20]])
        results=[fit_source(image,dict(x=20.,y=20.),dict(x=20.,y=20.),t,i,1.)[0]
                 for i in (0,1)]
        self.assertEqual(sum(r["n_pixels"] for r in results),225)
        self.assertIn("insufficient_pixels",[r["status"] for r in results])


class EndToEndTests(unittest.TestCase):
    def test_synthetic_full_reference_chain(self):
        import test_selection_benchmark as fixture_module
        from selection_benchmark import main as pr8_main
        from fit_quality_benchmark import main as pr9_main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args,image,fits=fixture_module.EndToEndTests().fixture(root)
            cal=root/"c"/"calibration.json";caldata=json.loads(cal.read_text())
            csvpath=root/"c"/"jc_v_calibration_stars.csv"
            from crossmatch import read_csv,write_csv
            rows=read_csv(csvpath)
            for row in rows:row.update(flux=500.,V_gaia=14.)
            write_csv(csvpath,list(rows[0]),rows)
            caldata.update(calibration_csv_sha256=image_sha256(csvpath),flux_basis=FLUX_BASIS,
                exposure_source="EXPTIME",exposure_seconds=30.,aperture_radius_pixels=4.,
                zero_point=20.,zero_point_random_error_mag=.01)
            cal.write_text(json.dumps(caldata))
            limits=root/"limits.json";data=json.loads(limits.read_text());data["background_sigma"]=5.
            limits.write_text(json.dumps(data))
            p8=root/"pr8";p9=root/"pr9";p10=root/"pr10"
            fake=SimpleNamespace(gradient_median=lambda _: (image,{}))
            with patch.dict(sys.modules,{"gradient_median":fake,
                            "util":SimpleNamespace(get_first_img=lambda _: (image,{"EXPTIME":30.}))}),                    contextlib.redirect_stdout(io.StringIO()):
                pr8_main(args+["--input",str(fits),"--output",str(p8)])
                pr9_main(args+["--pr8",str(p8),"--input",str(fits),"--output",str(p9)])
                # FITS I/O only is stubbed; raw fit, photometry/render and evaluation execute.
                with patch("raw_reconstruction.save_images"):
                    main(args+["--pr8",str(p8),"--pr9",str(p9),"--input",str(fits),"--output",str(p10)])
            report=json.loads((p10/"tables"/"raw_reconstruction.json").read_text())
            self.assertEqual(report["proposals"],2)
            self.assertEqual(report["accepted"],2)
            self.assertEqual(report["calibrated_model_apertures"],2)
            self.assertTrue((p10/"tables"/"stage_summary.csv").exists())


if __name__=="__main__":
    unittest.main()
