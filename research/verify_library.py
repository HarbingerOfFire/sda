"""Owner-side same-image public-API regression against verified PR6/10/11."""
import argparse
from dataclasses import asdict, fields
import json
from pathlib import Path

import numpy as np

from sda import DetectionConfig, PhotometricCalibration, detect_fits, __version__, __release_tag__
from sda.photometry import FLUX_BASIS
from research.photometry import image_sha256
from research.injection_recovery import compare_rows
from research.crossmatch import read_csv, write_csv


from sda._coordinates import require


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("input","detections","calibration","pr10","pr11","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args(argv)
    try:
        require(not a.output.exists(),"Output already exists")
        meta=json.loads((a.pr11/"injection_recovery.json").read_text())
        require(meta["complete"] is True and meta["baseline_verified"] is True,
                "PR11 is not a completed verified baseline")
        t=a.pr10/"tables"
        checks=[a.input,a.detections/"run.json",a.detections/"gabor.csv",
                a.detections/"fft.csv",a.calibration,t/"raw_reconstruction.json",
                t/"raw_models.csv",t/"raw_fit_attempts.csv"]
        md=meta["input_sha256"]
        for path in checks:
            matches=[v for k,v in md.items() if k.replace("\\","/").split("/")[-1]==path.name]
            require(len(matches)==1 and matches[0]==image_sha256(path),f"Input fingerprint differs: {path}")
        rawmeta=json.loads((t/"raw_reconstruction.json").read_text())
        cal=json.loads(a.calibration.read_text())
        require(cal["flux_basis"]==FLUX_BASIS,"Incompatible zero-point flux basis")
        current=meta["original_detector_config"]
        accepted={f.name for f in fields(DetectionConfig)}
        cfg=DetectionConfig(**{k:v for k,v in current.items() if k in accepted},
              aperture_radius_pixels=cal["aperture_radius_pixels"],
              background_sigma=meta["background_sigma"],
              saturation_level=meta["saturation_level"],minimum_snr=3.)
        calibration=PhotometricCalibration(cal["exposure_seconds"],cal["zero_point"],
                         cal["zero_point_random_error_mag"],cal["aperture_radius_pixels"])
        r=detect_fits(a.input,config=cfg,calibration=calibration,
                      exposure_seconds=calibration.exposure_seconds)
        def rows(xy):return [{"x":float(x),"y":float(y)} for x,y in xy]
        compare_rows(rows(r.gabor_candidates),read_csv(a.detections/"gabor.csv"),("x","y"))
        compare_rows(rows(r.fft_candidates),read_csv(a.detections/"fft.csv"),("x","y"))
        actual_attempts=[asdict(x) for x in r.fit_attempts]
        old_attempts=read_csv(t/"raw_fit_attempts.csv")
        compare_rows(actual_attempts,old_attempts,
            ("proposal_x","proposal_y","seed_x","seed_y","nearest_proposal_px","local_resid_rms"),
            ("candidate_index","status","method","gabor_supported","covariance_available","n_pixels","attempts","nfev"))
        actual=r.to_rows(include_all=True)
        numeric=("x","y","amplitude","fwhm_px","beta","local_offset","shift_from_seed_px",
                 "total_model_flux_counts","aperture_flux_counts","aperture_flux_error_conditional",
                 "aperture_flux_counts_per_second","v_model","v_error_conditional","aperture_flux_5x_counts")
        ids=("candidate_index","method","gabor_supported","aperture_complete")
        compare_rows(actual,read_csv(t/"raw_models.csv"),numeric,ids)
        flags=read_csv(a.pr11/"reference_quality_flags.csv")
        # PR11's archived replay did not include the three PR10-only fields.
        compare_rows(actual,flags,tuple(k for k in numeric if k not in
                    ("beta","shift_from_seed_px"))+("conditional_snr",),
                    ("candidate_index","method","aperture_complete","quality_flag",
                     "pass_snr3","pass_snr5","pass_snr10"))
        expected=[int(row["candidate_index"]) for row in flags if row["pass_snr3"]=="True"]
        require([x.candidate_index for x in r.stars]==expected,"Selected quality identities differ")
        counts=dict(gabor=len(r.gabor_candidates),fft=len(r.fft_candidates),gate1=len(r.proposals),
                    raw=len(r.models),raw_snr3=len(r.stars),
                    raw_snr5=sum(x.pass_snr5 for x in r.models),raw_snr10=sum(x.pass_snr10 for x in r.models))
        require(all(v==meta["baseline_counts"][k] for k,v in counts.items()),"Baseline count differs")
        # All-model reconstruction uses exactly PR10's original rendering scope.
        stellar=r.reconstruct(include_background=False,include_all=True)
        require(np.isclose(stellar.sum(),rawmeta["stellar_rendered_flux_counts"],rtol=1e-8,atol=1e-8),
                "Full numerical model rendered flux differs")
        # PR12 default reconstruction is a selected catalog; not PR10 all models.
        selected=r.reconstruct(include_background=False)
        a.output.mkdir(parents=True,exist_ok=False)
        catalog=r.to_rows()
        if catalog:write_csv(a.output/"stars.csv",list(catalog[0]),catalog)
        report=dict(verified=True,package_version=__version__,release_tag=__release_tag__,
                    image_sha256=image_sha256(a.input),
                    config=asdict(cfg),calibration=asdict(calibration),counts=counts,
                    total_model_stellar_counts=float(stellar.sum()),
                    selected_stellar_counts=float(selected.sum()),
                    background_sigma=r.background_sigma,
                    input_sha256={str(f):image_sha256(f) for f in checks+
                        [a.pr11/"injection_recovery.json",a.pr11/"reference_quality_flags.csv"]})
        (a.output/"library_regression.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("Library API reproduces PR6/10/11 ordered catalogs, attempts, quality flags and rendered flux.")
        print("Counts:",counts)
        print(f"Selected catalog: {a.output/'stars.csv'}")
    except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
        p.exit(1,f"Library regression failed: {exc}\n")


if __name__=="__main__":
    main()
