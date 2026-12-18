"""Scientific and identity-preserving regressions for the selection experiment."""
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

from crossmatch import inside,one_to_one,points,read_csv,write_csv
from photometry import image_sha256
from selection_benchmark import (STRATEGIES,FIT_FIELDS,ATTEMPT_FIELDS,
    select_candidates,fit_selection,check_control_seeds,check_control_fits,
    evaluate_catalog,identity_changes,main)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.g=np.array([[5.,2.],[5.,2.],[20.,10.],[12.,1.]])
        self.f=np.array([[6.,2.],[10.,1.],[25.,10.]])
    def choose(self,strategy,method="kdtree"):
        return select_candidates(self.g,self.f,2.,method,strategy)

    def test_control_preserves_gabor_order_duplicates_inclusive_radius(self):
        rows=self.choose("intersection")
        self.assertEqual([r["origin_index"] for r in rows],[0,1,3])
        self.assertEqual([r["candidate_index"] for r in rows],[0,1,2])
        self.assertTrue(all(r["origin"]=="gabor" for r in rows))
        self.assertEqual(rows,self.choose("intersection","brute-force"))

    def test_fft_only_exact_origin_order(self):
        rows=self.choose("fft_only")
        np.testing.assert_array_equal(points(rows),self.f)
        self.assertEqual([r["origin_index"] for r in rows],[0,1,2])

    def test_union_preserves_duplicates_and_both_origins(self):
        rows=self.choose("union_all")
        np.testing.assert_array_equal(points(rows),np.concatenate([self.f,self.g]))
        self.assertEqual([r["origin"] for r in rows],["fft"]*3+["gabor"]*4)

    def test_supplement_only_gabor_without_fft_neighbor(self):
        rows=self.choose("fft_supplemented")
        np.testing.assert_array_equal(points(rows),np.vstack([self.f,self.g[2]]))
        self.assertEqual(rows[-1]["origin_index"],2)
        self.assertEqual(rows,self.choose("fft_supplemented","brute-force"))

    def test_empty_catalogs_and_zero_radius(self):
        for strategy in STRATEGIES:
            self.assertEqual(select_candidates([],[],0,"kdtree",strategy),[])
        self.assertEqual(len(select_candidates(self.g,[],0,"kdtree","fft_supplemented")),4)
        self.assertEqual(len(select_candidates([],self.f,0,"kdtree","intersection")),0)
        self.assertEqual(len(select_candidates(self.g,self.g,0,"kdtree","intersection")),4)

    def test_invalid_arguments_rejected(self):
        for args in [([np.nan,0],[],1,"kdtree","intersection"),
                     ([],[],np.inf,"kdtree","intersection"),
                     ([],[],1,"unknown","fft_only"),
                     ([],[],1,"kdtree","bad")]:
            with self.assertRaises(ValueError):
                select_candidates(*args)

    def test_control_seed_order_failure(self):
        seeds=self.choose("intersection")
        check_control_seeds(seeds,seeds)
        with self.assertRaisesRegex(ValueError,"seed catalog differs"):
            check_control_seeds(seeds,seeds[::-1])


def synthetic_image():
    yy,xx=np.mgrid[:200,:200]
    return (10+400*(1+((xx-20.2)**2+(yy-20.3)**2)/4)**-2.5
            +300*(1+((xx-50.3)**2+(yy-50.1)**2)/4)**-2.5)


class FitTests(unittest.TestCase):
    def test_actual_fit_and_dedup_keep_selection_lineage(self):
        seeds=select_candidates([[20.2,20.3],[50.3,50.1]],
                               [[20.2,20.3],[50.3,50.1]],2,"kdtree","union_all")
        fitted,final,attempts,_,_=fit_selection(synthetic_image(),seeds,500)
        self.assertEqual(len(attempts),4)
        self.assertEqual([r["candidate_index"] for r in fitted],[0,1,2,3])
        self.assertEqual(len(final),2)
        self.assertEqual({r["candidate_index"] for r in final},{0,1})

    def test_control_fit_rejects_changed_parameters_or_status(self):
        a={k:1. for k in FIT_FIELDS}
        actual=dict(fitted=[a],final=[a])
        attempts=[dict(candidate_index=0,x=1.,y=2.,status="converged")]
        check_control_fits(actual,actual,attempts,attempts)
        with self.assertRaisesRegex(ValueError,"parameters differ"):
            check_control_fits(actual,dict(fitted=[a],final=[dict(a,theta=1.1)]),
                               attempts,attempts)
        with self.assertRaisesRegex(ValueError,"statuses"):
            check_control_fits(actual,actual,attempts,[dict(attempts[0],status="RuntimeError")])

    def test_evaluation_common_frame_and_candidate_indices(self):
        d=[dict(x=.5,y=10,candidate_index=7),dict(x=20,y=20,candidate_index=9),
           dict(x=40,y=40,candidate_index=3)]
        g=np.array([[20.,20.],[40.,40.]])
        v=np.array([14.,18.]);eligible=np.array([True,True]);bright=v<=15
        meta=dict(central_limit=15,brighter_limit=14.5,fainter_limit=15.5)
        result,sweep,matches,bins,null,chance,assoc=evaluate_catalog(
            "fft_only","selected",d,g,["9007199254740993","9007199254740994"],
            v,eligible,bright,meta,100,100,1,2.,[1.,2.,3.],[(10,0,g+20)])
        self.assertEqual(result["excluded_detections"],1)
        self.assertEqual(result["matched_bright"],1)
        self.assertEqual(result["matched_fainter_eligible"],1)
        self.assertEqual([r["candidate_index"] for r in matches],[9,3])
        self.assertEqual(matches[0]["source_id"],"9007199254740993")
        self.assertEqual(assoc,{0,1})
        self.assertEqual(len(sweep),3)

    def test_paired_source_changes(self):
        rows=list(identity_changes({0,1},{1,2,3},np.array([True,True,False,True])))
        self.assertEqual((rows[0]["retained"],rows[0]["lost"],rows[0]["gained"]),(1,1,2))
        self.assertEqual((rows[1]["retained"],rows[1]["lost"],rows[1]["gained"]),(1,1,1))


class EndToEndTests(unittest.TestCase):
    def fixture(self,root):
        d,g,c,x=[root/s for s in ("d","g","c","x")]
        for p in (d,g,c,x):p.mkdir()
        fits=root/"synthetic.fits"
        fits.write_bytes(b"synthetic-image-fixture")
        image=synthetic_image()
        geom=dict(image_sha256=image_sha256(fits),image_shape=list(image.shape))
        def save(path,obj):path.write_text(json.dumps(obj))
        l=root/"limits.json"
        save(l,dict(**geom,selected=dict(limiting_magnitude=15.,
                                         conditional_uncertainty_mag=.5,snr=5.)))
        gaia=[dict(source_id="9007199254740993",x_pix=20.2,y_pix=20.3,V_est=14,
                   eligible_color=True,brighter_than_limit=True),
              dict(source_id="9007199254740994",x_pix=50.3,y_pix=50.1,V_est=16,
                   eligible_color=True,brighter_than_limit=False)]
        write_csv(g/"gaia_footprint.csv",list(gaia[0]),gaia)
        save(g/"expected_stars.json",dict(image_sha256=geom["image_sha256"],gaia_release="DR3",
            query_g_ceiling_mag=17.,query_count_verified=True,query_expected=2,query_returned=2,
            edge_margin_pixels=0,footprint_sources_with_g=2,eligible_sources=2,snr=5.,
            central_limit=15.,brighter_limit=14.5,fainter_limit=15.5,
            count_brighter=1,count_central=1,count_fainter=1))
        cal=[dict(source_id=r["source_id"],x_pixel=r["x_pix"],y_pixel=r["y_pix"]) for r in gaia]
        write_csv(c/"jc_v_calibration_stars.csv",list(cal[0]),cal)
        save(c/"calibration.json",dict(**geom,calibration_stars=2,
              calibration_csv_sha256=image_sha256(c/"jc_v_calibration_stars.csv")))
        gabor=[dict(x=20.2,y=20.3),dict(x=50.3,y=50.1)]
        fft=[dict(x=20.1,y=20.2),dict(x=50.4,y=50.2)]
        seeds=select_candidates(points(gabor),points(fft),2,"kdtree","intersection")
        fitted,final,attempts,_,_=fit_selection(image,seeds,500)
        stages=dict(gabor=gabor,fft=fft,matched=seeds,fitted=fitted,final=final)
        for stage,rows in stages.items():
            fields=FIT_FIELDS if stage in ("fitted","final") else ("x","y")
            write_csv(d/(stage+".csv"),fields,[{k:r[k] for k in fields} for r in rows])
            (x/stage).mkdir()
            xy=points(rows);keep=inside(xy,200,200,0);idx=np.flatnonzero(keep)
            pairs,_,_=one_to_one(xy[keep],points(gaia,"x_pix","y_pix"),2)
            write_csv(x/stage/"matches.csv",["detection_index","source_id"],
                [dict(detection_index=int(idx[i]),source_id=gaia[j]["source_id"]) for i,j in pairs])
        write_csv(d/"fit_diagnostics.csv",ATTEMPT_FIELDS,
                  [{k:a.get(k) for k in ATTEMPT_FIELDS} for a in attempts])
        save(d/"run.json",dict(**geom,config=dict(edge_margin=0,match_radius=2.,
                                                matching_method="kdtree",fit_max_nfev=500),
                               counts={s:len(rows) for s,rows in stages.items()}))
        save(x/"crossmatch.json",dict(**geom,detection_image_provenance="verified_same_fits_fingerprint",
            gaia_catalog_sha256=image_sha256(g/"gaia_footprint.csv"),
            detection_run_sha256=image_sha256(d/"run.json"),
            detection_catalog_sha256={s:image_sha256(d/(s+".csv")) for s in stages},
            match_strategy="max_cardinality_minimum_total_distance",common_edge_margin_pixels=0,
            primary_radius_pixels=2.,radius_sweep_pixels=[1.,2.,3.],
            bright_limit=14.5,magnitude_limit=15.,faint_limit=15.5))
        args=["--detections",str(d),"--gaia",str(g),"--limits",str(l),
              "--calibration",str(c),"--crossmatch",str(x)]
        return args,image,fits

    def test_complete_full_replay_on_synthetic_preprocessed_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);args,image,fits=self.fixture(root)
            out=root/"result"
            # Stub only FITS preprocessing; actual fit, dedup and evaluation.
            with patch.dict(sys.modules,{"gradient_median":SimpleNamespace(
                 gradient_median=lambda _: (image,{}))}),contextlib.redirect_stdout(io.StringIO()):
                main(args+["--input",str(fits),"--output",str(out)])
            report=json.loads((out/"selection_benchmark.json").read_text())
            self.assertTrue(report["control_full_fit_verified"])
            self.assertEqual(len(read_csv(out/"stage_summary.csv")),12)
            self.assertEqual(len(read_csv(out/"chance_controls.csv")),192)
            self.assertEqual(len(read_csv(out/"union_all"/"fit_diagnostics.csv")),4)
            self.assertEqual(len(read_csv(out/"union_all"/"final.csv")),2)

    def test_prefit_does_not_claim_full_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);args,_,_=self.fixture(root);out=root/"prefit"
            with contextlib.redirect_stdout(io.StringIO()):
                main(args+["--prefit-only","--output",str(out)])
            report=json.loads((out/"selection_benchmark.json").read_text())
            self.assertFalse(report["control_full_fit_verified"])
            self.assertEqual(len(read_csv(out/"stage_summary.csv")),4)
            self.assertFalse((out/"intersection"/"final.csv").exists())


if __name__=="__main__":
    unittest.main()
