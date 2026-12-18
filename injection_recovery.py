"""Experimental full-pipeline injection/recovery with paired original-image control.

No production defaults are changed. Injected truth is used only for placement
and evaluation, never to seed detection, fit a PSF, or select a candidate.
"""
import argparse
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.ndimage import median_filter, sobel
from scipy.spatial import cKDTree

from astrometry import controls, load_json, require, translate_reference, bootstrap_median
from crossmatch import one_to_one, points, read_csv
from detection_pipeline import detect_gabor, detect_fft, exclude_boundary
from fit_quality_benchmark import fixed_cohort, positions_for
from photometry import image_sha256, exposure_seconds, require_integrated_counts, positive, FLUX_BASIS
from raw_reconstruction import (BETA, FIT_FIELDS, alpha_from_fwhm, background_map,
    circle_weights, fit_source, photometry, read_verified, stamp)
from selection_benchmark import select_candidates, fit_selection, write_table, evaluate_catalog

MAGNITUDES = (14.5, 15.5, 16.5, 17., 17.8, 18.3)
CROWDS = ("isolated", "near_neighbor")
PROFILES = ("circular", "elliptical")
RADIUS = 2.
INJECT_RADIUS = 25
STAGES = ("gabor", "fft", "intersection", "gate1", "raw", "raw_snr3", "raw_snr5", "raw_snr10")
SNR_THRESHOLDS = (3., 5., 10.)


def optional_float(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def quality(row):
    """Conditional photometric SNR, not a probability that a source is real."""
    flux = optional_float(row.get("aperture_flux_counts"))
    err = optional_float(row.get("aperture_flux_error_conditional"))
    complete = row.get("aperture_complete") in (True, "True")
    mag = optional_float(row.get("v_model"))
    magerr = optional_float(row.get("v_error_conditional"))
    snr = None
    if complete and flux is not None and flux > 0 and err is not None and err > 0:
        snr = optional_float(flux / err)
    usable = snr is not None and mag is not None and magerr is not None and magerr >= 0
    if not complete:
        flag = "incomplete_aperture"
    elif not usable:
        flag = "uncertainty_unavailable"
    elif snr < 3:
        flag = "snr_below_3"
    elif snr < 5:
        flag = "snr_3_to_5"
    elif snr < 10:
        flag = "snr_5_to_10"
    else:
        flag = "snr_at_least_10"
    return dict(conditional_snr=snr, quality_flag=flag,
                **{f"pass_snr{int(t)}":bool(usable and snr >= t) for t in SNR_THRESHOLDS})


def quality_catalog(models):
    return [dict(row, **quality(row)) for row in models]


def preprocessing(image):
    # Exact gradient_median operations on the raw float array; verify the
    # unmodified-image outputs against the saved detector before injections.
    a = np.asarray(image, dtype=np.float64)
    return median_filter(np.hypot(sobel(a, axis=0, mode="mirror"),
                                 sobel(a, axis=1, mode="mirror")),
                         size=7, mode="mirror")


def replay(image, config, margin, cal, sigma, saturation):
    """Rerun original intersection and the experimental FFT->gate1->raw chain."""
    h,w = image.shape
    grad = preprocessing(image)
    ga = exclude_boundary(detect_gabor(grad, config["gabor_orientations"],
        config["gabor_threshold"]), image.shape, config["edge_margin"])
    ft = exclude_boundary(detect_fft(grad, config["psf_fwhm"], config["psf_beta"],
        config["psf_size"], config["fft_threshold"]), image.shape, config["edge_margin"])
    g = np.asarray(ga, dtype=float).reshape(-1,2)[:,::-1]
    f = np.asarray(ft, dtype=float).reshape(-1,2)[:,::-1]
    stages = {name:[dict(candidate_index=i,x=float(x),y=float(y))
                    for i,(x,y) in enumerate(xy)] for name,xy in (("gabor",g),("fft",f))}
    budget = config["fit_max_nfev"]
    legacy_seeds = select_candidates(g,f,config["match_radius"],config["matching_method"],"intersection")
    _,legacy,_,_,_ = fit_selection(grad,legacy_seeds,budget)
    stages["intersection"] = legacy
    seeds = select_candidates(g,f,config["match_radius"],config["matching_method"],"fft_only")
    _,final,_,_,_ = fit_selection(grad,seeds,budget)
    proposals = positions_for(fixed_cohort(seeds,final,w,h,margin),"gate_1")
    stages["gate1"] = proposals
    del grad
    models=[]; attempts=[]
    if proposals:
        bg,_,_=background_map(image,proposals)
        residual=image-bg
        tree=cKDTree(points(proposals))
        saturated=None if saturation is None else image>=saturation
        for i,q in enumerate(proposals):
            j=q["candidate_index"];s=seeds[j]
            status,fit,cov=fit_source(residual,q,s,tree,i,sigma,budget,saturated=saturated)
            attempts.append(dict(candidate_index=j,status=status["status"]))
            if fit is not None:
                models.append(dict(candidate_index=j,**dict(zip(FIT_FIELDS,map(float,fit))),
                    method=status["method"],**photometry(fit,cov,cal["aperture_radius_pixels"],
                      cal["exposure_seconds"],cal["zero_point"],cal["zero_point_random_error_mag"],w,h)))
    stages["raw"]=quality_catalog(models)
    for t in SNR_THRESHOLDS:
        name=f"raw_snr{int(t)}"
        stages[name]=[r for r in stages["raw"] if r[f"pass_snr{int(t)}"]]
    return stages,attempts


def compare_rows(actual, saved, numeric, identities=()):
    require(len(actual)==len(saved),"Baseline row count differs")
    for key in identities:
        require([str(r[key]) for r in actual]==[str(r[key]) for r in saved],
                f"Baseline {key} identities differ")
    for key in numeric:
        a=np.array([np.nan if optional_float(r.get(key)) is None else float(r[key]) for r in actual])
        b=np.array([np.nan if optional_float(r.get(key)) is None else float(r[key]) for r in saved])
        require(np.allclose(a,b,rtol=1e-8,atol=1e-8,equal_nan=True),f"Baseline {key} differs")


def verify_baseline(stages,attempts,detections,pr9,tables):
    for stage in ("gabor","fft"):
        compare_rows(stages[stage],read_csv(detections/(stage+".csv")),("x","y"))
    compare_rows(stages["intersection"],read_csv(detections/"final.csv"),
                 ("x","y","amplitude","alpha_x","alpha_y","beta","theta","offset"))
    compare_rows(stages["gate1"],read_csv(pr9/"gate_1.csv"),("x","y"),("candidate_index","position_origin"))
    compare_rows(attempts,read_csv(tables/"raw_fit_attempts.csv"),(),("candidate_index","status"))
    compare_rows(stages["raw"],read_csv(tables/"raw_models.csv"),
        (*FIT_FIELDS,"aperture_flux_counts","aperture_flux_error_conditional","v_model","v_error_conditional"),
        ("candidate_index","method","aperture_complete"))


def integrated_profile(xx,yy,x,y,fmajor,fminor,beta,theta,oversample):
    """Elliptical rotated injection profile, independent of circular fitter."""
    a=alpha_from_fwhm(fmajor,beta);b=alpha_from_fwhm(fminor,beta)
    offs=(np.arange(oversample)+.5)/oversample-.5
    dx=xx[...,None,None]-x+offs[None,:]
    dy=yy[...,None,None]-y+offs[:,None]
    c,s=np.cos(theta),np.sin(theta)
    return np.mean((1+((c*dx+s*dy)/a)**2+((-s*dx+c*dy)/b)**2)**(-beta),axis=(-1,-2))


def inject_stamp(source,shape,aperture,exptime,zp):
    """Normalize to noiseless aperture counts; total counts are NOT ZP flux."""
    x,y=source["x"],source["y"]
    sl,xx,yy=stamp(x,y,shape[1],shape[0],INJECT_RADIUS)
    params=(x,y,source["fwhm_major"],source["fwhm_minor"],source["beta"],source["theta"])
    weights=circle_weights(xx,yy,x,y,aperture)
    p=integrated_profile(xx,yy,*params,11)
    q=integrated_profile(xx,yy,*params,7)
    desired=exptime*10**(.4*(zp-source["v_true"]))
    norm=float(np.sum(p*weights));other=float(np.sum(q*weights))
    model=p*(desired/norm)
    return sl,model,dict(true_aperture_counts=float(desired),
                         injected_stamp_counts=float(model.sum()),
                         quadrature_relative_error=abs(other-norm)/norm)


def place_batch(image,stages,gaia_xy,cal,trial,rng,per_cell=3,gain=None,saturation=None,
                magnitudes=MAGNITUDES,footprint_margin=0):
    """Sparse balanced placements; fail rather than silently drop a stratum.

    Avoid all control-stage positions within 4.1 px (two disjoint 2px match
    disks) and known Gaia projected positions within 3.5 px. Isolated requires
    12 px from any control position; near_neighbor requires a real baseline
    raw-fit neighbor at 4.5–8 px. 52 px Chebyshev injection separation avoids square stamp overlap.
    """
    h,w=image.shape
    margin=max(INJECT_RADIUS+2,footprint_margin+RADIUS)
    require(min(h,w)>2*margin,"Image too small for full injection stamps")
    pool=np.vstack([points(stages[k]) for k in ("gabor","fft","intersection","gate1","raw")])
    raw=points(stages["raw"])
    require(len(raw)>0,"Crowded placement requires original raw models")
    pool_tree=cKDTree(pool);raw_tree=cKDTree(raw)
    gt=cKDTree(gaia_xy) if len(gaia_xy) else None
    batch=image.copy();truth=[]
    cells=list(product(magnitudes,CROWDS,PROFILES,range(per_cell)))
    rng.shuffle(cells)
    for ident,(mag,crowd,profile,_) in enumerate(cells):
        for _attempt in range(10000):
            if crowd=="isolated":
                x=rng.uniform(margin,w-margin);y=rng.uniform(margin,h-margin)
            else:
                bx,by=raw[rng.integers(len(raw))]
                ang=rng.uniform(0,2*np.pi);dist=rng.uniform(4.5,8.)
                x=bx+dist*np.cos(ang);y=by+dist*np.sin(ang)
            if not (margin<=x<w-margin and margin<=y<h-margin):continue
            d=float(pool_tree.query([x,y])[0])
            near=float(raw_tree.query([x,y])[0])
            if d < (12. if crowd=="isolated" else 4.1):continue
            if crowd=="near_neighbor" and not 4.5<=near<=8.:continue
            if gt is not None and gt.query([x,y])[0]<3.5:continue
            if any(max(abs(x-r["x"]),abs(y-r["y"]))<=52 for r in truth):continue
            sl,_,_=stamp(x,y,w,h,INJECT_RADIUS)
            if not np.isfinite(image[sl]).all():continue
            width=rng.uniform(2.5,3.5)
            # Deliberately mismatched profile for half of trials; rotate and
            # vary beta, with geometric-mean FWHM independent of ellipticity.
            ratio=1. if profile=="circular" else rng.uniform(1.2,1.5)
            beta=BETA if profile=="circular" else rng.uniform(2.3,4.)
            row=dict(trial=trial,injection_id=ident,x=float(x),y=float(y),
                v_true=float(mag),crowd=crowd,profile=profile,
                fwhm_major=float(width*np.sqrt(ratio)),fwhm_minor=float(width/np.sqrt(ratio)),
                beta=float(beta),theta=float(rng.uniform(0,np.pi)),nearest_control_px=d,
                nearest_raw_px=near)
            sl,model,stats=inject_stamp(row,image.shape,cal["aperture_radius_pixels"],
                                       cal["exposure_seconds"],cal["zero_point"])
            if saturation is not None and np.any(image[sl]+model>=saturation):continue
            added=model if gain is None else rng.poisson(model*gain)/gain
            if saturation is not None and np.any(image[sl]+added>=saturation):continue
            batch[sl]+=added
            truth.append(dict(row,**stats,realized_stamp_counts=float(added.sum())))
            break
        else:
            raise ValueError(f"Unable to place trial {trial} {mag}/{crowd}/{profile}; no silent exclusions")
    return batch,truth


def score(truth,base,altered,stage,trial,radius=RADIUS):
    """Attribute only new points after one-to-one matching to original control.

    Existing detections are matched first (same radius) and cannot receive
    injection credit. New points unmatched to truth are changes, NOT known
    false positives (real sky sources may be promoted by filtering).
    """
    # Freeze raw associations across all SNR arms. A control source promoted
    # above a threshold cannot be reclassified as a new injection detection.
    flag="pass_snr"+stage.removeprefix("raw_snr") if stage.startswith("raw_snr") else None
    passes=lambda r: flag is None or r[flag]
    existing,_,_=one_to_one(points(altered),points(base),radius)
    used={i for i,_ in existing}
    new=[row for i,row in enumerate(altered) if i not in used]
    matches,_,_=one_to_one(points(new),points(truth),radius)
    assigned={j:i for i,j in matches}
    outcomes=[]
    for j,t in enumerate(truth):
        det=new[assigned[j]] if j in assigned and passes(new[assigned[j]]) else None
        row=dict(t,stage=stage,recovered=det is not None,candidate_index=None,
                 dx_px=None,dy_px=None,separation_px=None,flux_ratio=None,
                 v_residual=None,conditional_flux_error=None,
                 conditional_flux_pull=None,conditional_snr=None)
        if det is not None:
            dx=float(det["x"]-t["x"]);dy=float(det["y"]-t["y"])
            row.update(candidate_index=det["candidate_index"],dx_px=dx,dy_px=dy,
                       separation_px=float(np.hypot(dx,dy)))
            flux=optional_float(det.get("aperture_flux_counts"))
            err=optional_float(det.get("aperture_flux_error_conditional"))
            vm=optional_float(det.get("v_model"))
            row.update(flux_ratio=None if flux is None else flux/t["true_aperture_counts"],
                       v_residual=None if vm is None else vm-t["v_true"],
                       conditional_flux_error=err,conditional_snr=det.get("conditional_snr"),
                       conditional_flux_pull=(flux-t["true_aperture_counts"])/err
                            if flux is not None and err is not None and err>0 else None)
        outcomes.append(row)
    control_count=sum(passes(r) for r in base)
    injected_count=sum(passes(r) for r in altered)
    retained=sum(passes(altered[i]) and passes(base[j]) for i,j in existing)
    promoted=sum(passes(altered[i]) and not passes(base[j]) for i,j in existing)
    new_count=sum(passes(r) for r in new)
    recovered=sum(r["recovered"] for r in outcomes)
    changes=dict(trial=trial,stage=stage,control_count=control_count,injected_count=injected_count,
                 retained_control=retained,lost_control=control_count-retained,
                 promoted_control=promoted,new_count=new_count,injection_recovered=recovered,
                 new_unattributed=new_count-recovered)
    return outcomes,changes


def wilson(k,n):
    if n==0:return None,None
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0.,float(center-half)),min(1.,float(center+half))


def stat(rows):
    n=len(rows);hit=[r for r in rows if r["recovered"]];k=len(hit)
    lo,hi=wilson(k,n)
    def vals(key):return np.array([r[key] for r in hit if r[key] is not None],dtype=float)
    sep=vals("separation_px");ratio=vals("flux_ratio");vm=vals("v_residual");pull=vals("conditional_flux_pull")
    med=lambda a:float(np.median(a)) if len(a) else None
    return dict(injected=n,recovered=k,recovery=k/n if n else None,
                wilson95_low=lo,wilson95_high=hi,median_separation_px=med(sep),
                p90_separation_px=float(np.percentile(sep,90)) if len(sep) else None,
                flux_measured=len(ratio),median_flux_ratio=med(ratio),
                median_abs_fractional_flux_error=med(np.abs(ratio-1)),
                median_v_residual=med(vm),conditional_pulls=len(pull),
                conditional_within_1sigma=float(np.mean(np.abs(pull)<=1)) if len(pull) else None)


def summaries(outcomes,trials):
    """Magnitude, magnitude/crowding, magnitude/profile and pooled summaries."""
    rows=[];convergence=[]
    for stage in STAGES:
        stage_rows=[r for r in outcomes if r["stage"]==stage]
        mags=sorted(set(r["v_true"] for r in stage_rows))
        for mag,crowd,profile in [(None,"all","all")]+[
                (m,c,p) for m in mags for c,p in
                [("all","all"),("isolated","all"),("near_neighbor","all"),
                 ("all","circular"),("all","elliptical"),*product(CROWDS,PROFILES)]]:
            subset=[r for r in stage_rows if (mag is None or r["v_true"]==mag)
                    and (crowd=="all" or r["crowd"]==crowd)
                    and (profile=="all" or r["profile"]==profile)]
            key=dict(stage=stage,v_true=mag,crowd=crowd,profile=profile)
            rows.append(dict(key,**stat(subset)))
            if crowd==profile=="all":
                half=stat([r for r in subset if r["trial"]<trials//2])
                full=stat(subset)
                # Report change rather than calling overlapping intervals proof
                # of convergence. Additional independent trials may be needed.
                convergence.append(dict(key,half_n=half["injected"],full_n=full["injected"],
                    half_recovery=half["recovery"],full_recovery=full["recovery"],
                    absolute_change=abs(full["recovery"]-half["recovery"]),
                    full_wilson_width=full["wilson95_high"]-full["wilson95_low"]))
    return rows,convergence


def bootstrap_photometry(outcomes):
    """Conditional intervals on *recovered* injected-star errors, not misses."""
    rows=[]
    for stage in ("raw","raw_snr3","raw_snr5","raw_snr10"):
        sub=[r for r in outcomes if r["stage"]==stage and r["recovered"]]
        for key in ("flux_ratio","v_residual","separation_px"):
            values=[r[key] for r in sub if r[key] is not None]
            if not values:continue
            a=bootstrap_median(values,2000,851);b=bootstrap_median(values,4000,851)
            rows.append(dict(stage=stage,metric=key,n=len(values),median=float(np.median(values)),
              ci_low=float(b[0]),ci_high=float(b[1]),max_ci_endpoint_change=float(np.max(np.abs(a-b)))))
    return rows


def synthetic_control(config,cal,sigma,gain,seed):
    """Small truth-known stress control; not a model of the real sky or CCD.
    
    Two independent Gaussian noise realizations, each with 36 well-spaced
    sources spanning all magnitudes and both shapes. Also run the paired
    star-free image. Every synthetic detection has known/no injected truth.
    """
    rows=[]
    shape=(384,384)
    for trial in range(2):
        rng=np.random.default_rng(np.random.SeedSequence([seed,901,trial]))
        yy,xx=np.mgrid[:shape[0],:shape[1]]
        noise=500.+.02*xx+.01*yy+rng.normal(0,sigma,shape)
        sky=noise.copy()
        truth=[]
        cells=list(product(MAGNITUDES,PROFILES,range(3)))
        rng.shuffle(cells)
        for j,(mag,profile,_) in enumerate(cells):
            x=40.+60*(j%6)+rng.uniform(-4,4)
            y=40.+60*(j//6)+rng.uniform(-4,4)
            width=rng.uniform(2.5,3.5)
            ratio=1. if profile=="circular" else rng.uniform(1.2,1.5)
            row=dict(x=x,y=y,v_true=mag,fwhm_major=width*np.sqrt(ratio),
                     fwhm_minor=width/np.sqrt(ratio),beta=BETA if profile=="circular" else rng.uniform(2.3,4.),
                     theta=rng.uniform(0,np.pi))
            sl,model,_=inject_stamp(row,shape,cal["aperture_radius_pixels"],
                                    cal["exposure_seconds"],cal["zero_point"])
            sky[sl]+=model if gain is None else rng.poisson(model*gain)/gain
            truth.append(row)
        # Same saved detector settings, except an empty margin incompatible
        # with this smaller scene is refused rather than silently modified.
        require(config["edge_margin"]<20,"Synthetic control requires detector margin <20 px")
        empty,_=replay(noise,config,0,cal,sigma,None)
        populated,_=replay(sky,config,0,cal,sigma,None)
        for stage in STAGES:
            parent="raw" if stage.startswith("raw_snr") else stage
            parent_rows=populated[parent]
            matches,_,_=one_to_one(points(parent_rows),points(truth),RADIUS)
            if stage.startswith("raw_snr"):
                flag="pass_snr"+stage.removeprefix("raw_snr")
                matches=[(i,j) for i,j in matches if parent_rows[i][flag]]
            n=len(populated[stage]);k=len(matches)
            rows.append(dict(trial=trial,stage=stage,simulated_sources=len(truth),
                detections=n,associations=k,unassociated_detections=n-k,
                false_detection_fraction=(n-k)/n if n else None,
                simulated_recovery=k/len(truth),noise_only_detections=len(empty[stage])))
    return rows


def reference_quality(stages,ref,meta,radii):
    w,h,m,r,ids,g,v,eligible,bright,*_=ref
    shifts=[(a,b,translate_reference(g,dx,dy,w,h,m)) for a,b,dx,dy in controls(r,w,h,m)]
    summaries=[];sweeps=[];bins=[];chance=[]
    for name in ("raw","raw_snr3","raw_snr5","raw_snr10"):
        st,sw,_,mb,_,cs,_=evaluate_catalog(name,"final",stages[name],g,ids,v,eligible,bright,
            meta,w,h,m,r,radii,shifts)
        summaries.append(st);sweeps.extend(sw);bins.extend(mb);chance.append(cs)
    return summaries,sweeps,bins,chance


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("input","detections","gaia","limits","calibration","crossmatch","pr8","pr9","pr10","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--trials",type=int,default=4,choices=(2,4,8))
    p.add_argument("--per-cell",type=int,default=3,choices=(1,2,3,4,5))
    p.add_argument("--seed",type=int,default=11037)
    p.add_argument("--gain",type=float,help="Explicit detector gain in electrons per integrated image count; otherwise no injected shot noise")
    args=p.parse_args(argv)
    start=perf_counter()
    try:
        require(args.seed>=0,"Seed must be nonnegative")
        gain=None if args.gain is None else positive(args.gain,"gain")
        ref,run,pr8,_,_,_,_,_,paths=read_verified(args)
        w,h,margin,_,_,gaia_xy,*_=ref
        tables=args.pr10/"tables";report=load_json(tables/"raw_reconstruction.json")
        require(report["image_sha256"]==run["image_sha256"] and report["image_shape"]==[h,w],
                "PR10 original FITS differs")
        require(Counter(report["input_sha256"].values())==Counter(image_sha256(p) for p in paths),
                "PR10 input fingerprints differ")
        cal=load_json(args.calibration/"calibration.json")
        require(cal["flux_basis"]==FLUX_BASIS,"Incompatible flux convention")
        from util import get_first_img
        raw,header=get_first_img(str(args.input));image=np.asarray(raw,dtype=float)
        require(image.shape==(h,w) and np.isfinite(image).all(),"Require same finite two-dimensional original image")
        require_integrated_counts(header)
        exp,_=exposure_seconds(header,cal["exposure_seconds"] if cal["exposure_source"]=="override" else None)
        require(np.isclose(exp,cal["exposure_seconds"],rtol=0,atol=1e-9),"Exposure differs")
        require(0<positive(cal["aperture_radius_pixels"],"aperture radius")<INJECT_RADIUS-1,
                "Calibration aperture too large for injection")
        sigma=positive(load_json(args.limits)["background_sigma"],"background sigma")
        saturation=report["saturation_header_level"]
        if saturation is not None:saturation=positive(saturation,"saturation")
        paths += [tables/n for n in ("raw_reconstruction.json","raw_models.csv","raw_fit_attempts.csv")]
        require(not args.output.exists(),"Output already exists")
        print("Replaying unmodified image (original intersection, FFT gate1 and raw fits)...",flush=True)
        baseline,attempts=replay(image,run["config"],margin,cal,sigma,saturation)
        verify_baseline(baseline,attempts,args.detections,args.pr9,tables)
        require(len(baseline["gate1"])==report["proposals"] and len(baseline["raw"])==report["accepted"],
                "PR10 counts differ")
        print("Baseline verified; stage counts:",{k:len(v) for k,v in baseline.items()},flush=True)
        args.output.mkdir(parents=True,exist_ok=False)
        write_table(args.output/"reference_quality_flags.csv",baseline["raw"])
        q,sw,b,cc=reference_quality(baseline,ref,load_json(args.gaia/"expected_stars.json"),pr8["evaluation_radii_px"])
        for name,rows in (("reference_quality_summary",q),("reference_radius_sweep",sw),
                          ("reference_magnitude_recovery",b),("reference_chance_summary",cc)):
            write_table(args.output/(name+".csv"),rows)
        all_truth=[];all_outcomes=[];changes=[]
        for trial in range(args.trials):
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,trial]))
            altered,truth=place_batch(image,baseline,gaia_xy,cal,trial,rng,args.per_cell,gain,saturation,
                                      footprint_margin=max(margin,run["config"]["edge_margin"]))
            stages,_=replay(altered,run["config"],margin,cal,sigma,saturation)
            all_truth.extend(truth)
            for stage in STAGES:
                parent="raw" if stage.startswith("raw_snr") else stage
                outcomes,delta=score(truth,baseline[parent],stages[parent],stage,trial)
                all_outcomes.extend(outcomes);changes.append(delta)
            del altered,stages
            print(f"Trial {trial+1}/{args.trials}: {len(truth)} injections; "+
                ", ".join(f"{d['stage']} {d['injection_recovered']}" for d in changes[-len(STAGES):]),flush=True)
            # Persist partial results without claiming a complete experiment.
            for name,rows in (("injection_truth",all_truth),("injection_outcomes",all_outcomes),("catalog_changes",changes)):
                write_table(args.output/(name+".csv"),rows)
        summary,conv=summaries(all_outcomes,args.trials)
        write_table(args.output/"recovery_summary.csv",summary)
        write_table(args.output/"trial_convergence.csv",conv)
        boot=bootstrap_photometry(all_outcomes)
        if boot:write_table(args.output/"photometry_bootstrap.csv",boot)
        print("Running two small truth-known and noise-only simulation controls...",flush=True)
        sim=synthetic_control(run["config"],cal,sigma,gain,args.seed)
        write_table(args.output/"synthetic_controls.csv",sim)
        info=dict(complete=True,baseline_verified=True,image_sha256=run["image_sha256"],
            image_shape=[h,w],trials=args.trials,seed=args.seed,per_cell=args.per_cell,
            magnitudes=list(MAGNITUDES),crowding=list(CROWDS),profiles=list(PROFILES),
            injections=len(all_truth),injections_per_trial=len(all_truth)//args.trials,
            matching_radius_px=RADIUS,synthetic_control_trials=2,gain_electrons_per_count=gain,
            source_shot_noise_added=gain is not None,saturation_level=saturation,
            baseline_counts={k:len(v) for k,v in baseline.items()},
            reference_quality_flags=dict(Counter(row["quality_flag"] for row in baseline["raw"])),
            max_injection_quadrature_relative_error=max(r["quadrature_relative_error"] for r in all_truth),
            original_detector_config=run["config"],exposure_seconds=exp,
            zero_point=cal["zero_point"],zero_point_random_error_mag=cal["zero_point_random_error_mag"],
            aperture_radius_px=cal["aperture_radius_pixels"],background_sigma=sigma,
            elapsed_seconds=perf_counter()-start,versions=dict(numpy=np.__version__,scipy=scipy.__version__),
            input_sha256={str(f):image_sha256(f) for f in paths},
            limitations=[
              "Recovery is conditional on this field, placement constraints, injected PSF family and adopted 2-px matching radius; not an independent field or universal completeness.",
              "Original-image control sources are associated first and never receive injection credit; new unmatched detections are not confirmed false positives.",
              "Truth-known synthetic controls have independent Gaussian background noise and simple PSFs, not the real instrument or sky; false detection fractions apply only to these scenes.",
              "Crowding uses original detected raw neighbors and projected Gaia veto; undetected or misregistered stars can remain.",
              "Default no added source shot noise unless explicit gain is supplied; unknown saturation remains unassessed.",
              "Conditional SNR uses PR10 background-only flux covariance; no joint blending, full noise model, or systematic ZP error. SNR thresholds are sensitivity arms, not new defaults.",
              "Wilson intervals and bootstrap intervals are approximate and conditional on sampled injections; shared sky and spatial correlations can invalidate independence. Compare first half/full trials before adopting a recovery limit."])
        (args.output/"injection_recovery.json").write_text(json.dumps(info,indent=2,allow_nan=False))
        print(f"Completed {len(all_truth)} injections; saved diagnostics to {args.output}",flush=True)
    except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
        p.exit(1,f"Injection validation failed: {exc}\n")


if __name__=="__main__":
    main()
