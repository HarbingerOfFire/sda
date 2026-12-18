"""Shared array-to-catalog implementation; no FITS, network, or CLI dependencies."""
import numpy as np

from ._preprocessing import preprocessing
from .detection_pipeline import detect_gabor, detect_fft, exclude_boundary
from ._selection import select_candidates, fit_selection, fixed_cohort, positions_for
from ._raw import fit_models
from ._quality import quality_catalog, SNR_THRESHOLDS


def run_pipeline(image, config, margin, aperture_radius, sigma=None, saturation=None,
                 exptime=None, zp=None, zp_error=None, include_legacy=False):
    h,w=image.shape
    grad=preprocessing(image)
    ga=exclude_boundary(detect_gabor(grad,config["gabor_orientations"],
        config["gabor_threshold"]),image.shape,config["edge_margin"])
    ft=exclude_boundary(detect_fft(grad,config["psf_fwhm"],config["psf_beta"],
        config["psf_size"],config["fft_threshold"]),image.shape,config["edge_margin"])
    g=np.asarray(ga,dtype=float).reshape(-1,2)[:,::-1]
    f=np.asarray(ft,dtype=float).reshape(-1,2)[:,::-1]
    stages={name:[dict(candidate_index=i,x=float(x),y=float(y))
                  for i,(x,y) in enumerate(xy)] for name,xy in (("gabor",g),("fft",f))}
    budget=config["fit_max_nfev"]
    if include_legacy:
        legacy_seeds=select_candidates(g,f,config["match_radius"],config["matching_method"],"intersection")
        _,legacy,_,_,_=fit_selection(grad,legacy_seeds,budget)
        stages["intersection"]=legacy
    seeds=select_candidates(g,f,config["match_radius"],config["matching_method"],"fft_only")
    _,final,_,_,_=fit_selection(grad,seeds,budget)
    proposals=positions_for(fixed_cohort(seeds,final,w,h,margin),"gate_1")
    stages["gate1"]=proposals
    del grad
    models,attempts,bg,_,_,noise=fit_models(
        image,proposals,seeds,g,config["match_radius"],budget,aperture_radius,
        sigma=sigma,saturation=saturation,exptime=exptime,zp=zp,zp_error=zp_error)
    stages["raw"]=quality_catalog(models,require_magnitude=zp is not None)
    if include_legacy:
        for t in SNR_THRESHOLDS:
            name=f"raw_snr{int(t)}"
            stages[name]=[r for r in stages["raw"] if r[f"pass_snr{int(t)}"]]
    return stages,attempts,bg,noise
