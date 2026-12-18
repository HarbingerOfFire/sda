"""Public package regressions; no network or original astronomy data needed."""
import importlib.util
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sda import DetectionConfig, PhotometricCalibration, detect_stars, detect_fits, Star
from sda._raw import pixel_profile


class LibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y,x=np.mgrid[:192,:192]
        rng=np.random.default_rng(1221)
        cls.image=rng.normal(500,10,(192,192))
        for cy in (35.,80.,125.,160.):
            for cx in (35.,80.,125.,160.):
                cls.image+=600*pixel_profile(x,y,cx+.23,cy+.15,3.)
        cls.cfg=DetectionConfig(background_sigma=10.)
        cls.cal=PhotometricCalibration(30.,20.8,.003)
        cls.uncalibrated=detect_stars(cls.image,config=cls.cfg)
        cls.calibrated=detect_stars(cls.image,config=cls.cfg,calibration=cls.cal)
        cls.rate_only=detect_stars(cls.image,config=cls.cfg,exposure_seconds=30.)

    def test_public_catalog_and_raw_photometry_without_zp(self):
        r=self.uncalibrated
        self.assertGreater(len(r),0)
        self.assertEqual(r.positions.shape,(len(r),2))
        self.assertEqual(r.background_sigma_source,"explicit")
        self.assertTrue(all(isinstance(s,Star) and s.conditional_snr>=3 for s in r.stars))
        self.assertTrue(all(s.v_model is None and s.v_error_conditional is None
                            and s.aperture_flux_counts_per_second is None for s in r.models))
        self.assertTrue(all(s.aperture_flux_counts>0 for s in r.stars))
        self.assertEqual(len(r.fit_attempts),len(r.proposals))
        self.assertFalse(r.background.flags.writeable)

    def test_optional_calibration_does_not_change_positions_or_selection(self):
        a,b,c=self.uncalibrated,self.calibrated,self.rate_only
        np.testing.assert_array_equal(a.positions,b.positions)
        np.testing.assert_array_equal(a.positions,c.positions)
        self.assertEqual([x.candidate_index for x in a.models],[x.candidate_index for x in b.models])
        for u,v,w in zip(a.stars,b.stars,c.stars):
            self.assertEqual(u.aperture_flux_counts,v.aperture_flux_counts)
            self.assertAlmostEqual(v.v_model,20.8-2.5*np.log10(v.aperture_flux_counts/30.))
            self.assertGreater(v.v_error_conditional,0.)
            self.assertAlmostEqual(w.aperture_flux_counts_per_second,w.aperture_flux_counts/30.)
            self.assertIsNone(w.v_model)
            self.assertIsNone(w.v_error_conditional)

    def test_reconstruction_background_once_and_no_catalog_mutation(self):
        r=self.uncalibrated
        rows=r.to_rows()
        stellar=r.reconstruct(include_background=False)
        np.testing.assert_allclose(r.reconstruct(),stellar+r.background,rtol=0,atol=0)
        self.assertEqual(stellar.shape,self.image.shape)
        self.assertTrue(np.all(stellar>=0))
        self.assertEqual(rows,r.to_rows())
        rows[0]["x"]=-100.
        self.assertNotEqual(r.stars[0].x,-100.)

    def test_auto_background_and_blank_image(self):
        a=detect_stars(np.ones((40,40))*100)
        self.assertEqual(len(a),0)
        self.assertEqual(a.positions.shape,(0,2))
        np.testing.assert_array_equal(a.reconstruct(),np.ones((40,40))*100)
        self.assertIsNone(a.background_sigma)
        r=detect_stars(self.image)
        self.assertEqual(r.background_sigma_source,"background_mad")
        self.assertTrue(5<r.background_sigma<20)

    def test_config_and_input_validation(self):
        for kw in ({"minimum_snr":-1},{"background_sigma":0},{"fit_max_nfev":True},
                   {"psf_size":14},{"fft_threshold":float("nan")},{"edge_margin":-1}):
            with self.assertRaises(ValueError):DetectionConfig(**kw)
        for a in (np.zeros(20),np.zeros((5,5)),np.ones((20,20))*np.nan,
                  np.ones((20,20),dtype=complex),np.ones((20,20),dtype=bool)):
            with self.assertRaises(ValueError):detect_stars(a)
        with self.assertRaises(ValueError):
            detect_stars(self.image,config=DetectionConfig(edge_margin=100))
        with self.assertRaises(ValueError):
            detect_stars(self.image,calibration=PhotometricCalibration(30,20,.1,3))
        with self.assertRaises(ValueError):
            detect_stars(self.image,calibration=self.cal,exposure_seconds=10.)

    def test_quality_selection_is_explicit(self):
        cfg=DetectionConfig(background_sigma=10.,minimum_snr=None)
        all_result=detect_stars(self.image,config=cfg)
        self.assertEqual(all_result.stars,all_result.models)
        self.assertEqual([s.candidate_index for s in self.uncalibrated.stars],
                         [s.candidate_index for s in all_result.models if s.pass_snr3])

    def test_input_is_not_modified(self):
        image=self.image.copy()
        detect_stars(image,config=self.cfg)
        np.testing.assert_array_equal(image,self.image)

    def test_research_imports_share_canonical_code(self):
        from research import raw_reconstruction, injection_recovery, photometry, io
        from sda import photometry as core_photometry
        from sda._raw import fit_models
        from sda._pipeline import run_pipeline
        from sda._fits import read_image
        self.assertIs(photometry.instrumental_magnitude,core_photometry.instrumental_magnitude)
        self.assertIs(raw_reconstruction.fit_models,fit_models)
        self.assertIs(injection_recovery.run_pipeline,run_pipeline)
        self.assertIs(io.read_image,read_image)

    @unittest.skipUnless(importlib.util.find_spec("astropy"),"optional FITS dependency not installed")
    def test_real_fits_wrapper(self):
        from astropy.io import fits
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"stars.fits";header=fits.Header()
            header["EXPTIME"]=30.;header["SATURATE"]=65000.
            fits.HDUList([fits.PrimaryHDU(),fits.ImageHDU(self.image,header=header,name="SCI")]).writeto(p)
            r=detect_fits(p,hdu="SCI",config=self.cfg,calibration=self.cal)
            np.testing.assert_array_equal(r.positions,self.calibrated.positions)
            self.assertEqual(r.config.saturation_level,65000.)
            self.assertEqual(r.exposure_seconds,30.)
            with self.assertRaises(ValueError):detect_fits(p,hdu=0)
            with self.assertRaises(ValueError):detect_fits(p,calibration=PhotometricCalibration(10,20,.01))


if __name__=="__main__":
    unittest.main()
