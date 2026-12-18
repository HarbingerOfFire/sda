"""Experimental raw-image PSF reconstruction of verified PR9 position proposals.

Position proposals are not photometric fits. Fit original integrated pixels,
not gradient responses. The simple circular Moffat model is deliberately
separate from the existing detector and legacy synthetic Gaia reconstruction.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from astrometry import bootstrap_median,controls,load_json,require,translate_reference
from crossmatch import points,read_csv
from fit_quality_benchmark import load_verified_fft,fixed_cohort,positions_for,nearest_gabor
from photometry import (FLUX_BASIS,exposure_seconds,image_sha256,positive,
                        require_integrated_counts,instrumental_magnitude)
from selection_benchmark import evaluate_catalog,write_table,identity_changes,MATCH_FIELDS


from sda._raw import (BETA, FWHM_MIN, FWHM_MAX, FIT_RADIUS, RENDER_RADIUS, TILE,
    FIT_OVERSAMPLE, MAX_SHIFT, FIT_FIELDS, alpha_from_fwhm, pixel_profile, stamp,
    circle_weights, aperture_model_flux, aperture_inside, background_map,
    fit_source, photometry, render, residual_stats, fit_models)

def anchor_comparison(models,cohort,maps,raw,calrows,ids):
    """Descriptive comparison to existing calibration sample, not new ZP fit."""
    cal={row["source_id"]:row for row in calrows}
    selected=maps["selected"];byid={row["candidate_index"]:row for row in models}
    result=[]
    for seed,_ in cohort:
        i=int(seed["candidate_index"])
        if i not in selected or not selected[i][1]:continue
        j=selected[i][0]
        if j not in raw or ids[j] not in cal:continue
        row=cal[ids[j]];fit=byid.get(i)
        flux=float(row["flux"])
        result.append(dict(candidate_index=i,source_id=ids[j],
            raw_x=float(raw[j][0]),raw_y=float(raw[j][1]),calibration_flux_counts=flux,
            v_gaia=float(row["V_gaia"]),accepted=fit is not None,
            fit_x=None if fit is None else fit["x"],fit_y=None if fit is None else fit["y"],
            raw_separation_px=None if fit is None else float(np.hypot(fit["x"]-raw[j][0],fit["y"]-raw[j][1])),
            model_aperture_flux_counts=None if fit is None else fit["aperture_flux_counts"],
            flux_ratio=None if fit is None or fit["aperture_flux_counts"] is None else fit["aperture_flux_counts"]/flux,
            v_model=None if fit is None else fit["v_model"],
            v_residual=None if fit is None or fit["v_model"] is None else fit["v_model"]-float(row["V_gaia"])))
    return result


def read_verified(args):
    ref,run,pr8,seeds,attempts,fitted,final,gabor,maps,paths=load_verified_fft(
        args.detections,args.gaia,args.limits,args.calibration,args.crossmatch,args.pr8)
    w,h,m,r,ids,g,v,eligible,bright,raw,_,_=ref
    p9=load_json(args.pr9/"fit_quality_benchmark.json")
    require(p9["mode"]=="position_and_retry" and p9["retry_completed"] is True
            and p9["image_sha256"]==run["image_sha256"] and p9["image_shape"]==[h,w]
            and p9["baseline_fit_budget"]==run["config"]["fit_max_nfev"]
            and p9["evaluation_radius_px"]==r and p9["common_margin_px"]==m
            and p9["gaia_sources"]==len(ids) and p9["bright_sources"]==int(bright.sum()),
            "PR9 full-run metadata differs")
    require(image_sha256(args.input)==run["image_sha256"],"Original FITS fingerprint differs")
    require(Counter(p9["input_sha256"].values())==Counter(
        [image_sha256(p) for p in paths]+[run["image_sha256"]]),"PR9 input hashes differ")
    cohort=fixed_cohort(seeds,final,w,h,m)
    proposals=positions_for(cohort,"gate_1")
    saved=read_csv(args.pr9/"gate_1.csv")
    require(len(proposals)==len(saved)==p9["fixed_cohort_count"] and all(
        int(b["candidate_index"])==a["candidate_index"] and b["position_origin"]==a["position_origin"]
        and np.allclose([float(b["x"]),float(b["y"]),float(b["displacement_px"])],
                        [a["x"],a["y"],a["displacement_px"]],rtol=0,atol=1e-10)
        for a,b in zip(proposals,saved)),"PR9 gate-1 identities/positions differ")
    paths.extend([args.input,args.pr9/"fit_quality_benchmark.json",args.pr9/"gate_1.csv"])
    return ref,run,pr8,seeds,cohort,proposals,gabor,maps,paths


def save_images(out,raw,bg,stellar,header):
    from astropy.io import fits
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model=bg+stellar;residual=raw-model
    for name,a in (("background",bg),("stellar",stellar),("reconstructed",model),("residual",residual)):
        hdr=header.copy()
        # Avoid applying the original integer storage scaling to new floating maps.
        for key in ("BSCALE","BZERO","BLANK"):
            if key in hdr:del hdr[key]
        hdr["HISTORY"]="Experimental raw reconstruction: "+name
        fits.writeto(out/(name+".fits"),a.astype(np.float32),hdr,overwrite=False)
    finite=np.isfinite(raw)
    lo,hi=np.percentile(raw[finite],[5,99.7])
    lim=max(float(np.percentile(np.abs(residual[finite]),99)),1e-6)
    fig,ax=plt.subplots(1,3,figsize=(15,5),layout="constrained")
    for q,a,title in zip(ax,(raw,model,residual),("Original","Background + stellar model","Residual (original − model)")):
        if title.startswith("Residual"):
            im=q.imshow(a,cmap="RdBu_r",vmin=-lim,vmax=lim,origin="lower");fig.colorbar(im,ax=q,shrink=.75)
        else:q.imshow(a,cmap="gray",vmin=lo,vmax=hi,origin="lower")
        q.set_title(title);q.set_axis_off()
    fig.savefig(out.parent/"tables"/"reconstruction.png",dpi=150)
    plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("input","detections","gaia","limits","calibration","crossmatch","pr8","pr9","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args(argv)
    try:
        ref,run,pr8,seeds,cohort,proposals,gabor,maps,paths=read_verified(args)
        w,h,m,r,ids,g,v,eligible,bright,raw,_,_=ref
        from util import get_first_img
        image,header=get_first_img(str(args.input));image=np.asarray(image,dtype=float)
        require(list(image.shape)==[h,w],"Raw FITS shape differs")
        require_integrated_counts(header)
        cal=load_json(args.calibration/"calibration.json")
        require(cal["flux_basis"]==FLUX_BASIS,"Incompatible calibration flux convention")
        exptime,_=exposure_seconds(header,cal["exposure_seconds"] if cal["exposure_source"]=="override" else None)
        require(np.isclose(exptime,cal["exposure_seconds"],rtol=0,atol=1e-9),"Exposure differs from calibration")
        radius=positive(cal["aperture_radius_pixels"],"calibration aperture")
        zp=float(cal["zero_point"]);zp_error=float(cal["zero_point_random_error_mag"])
        require(np.isfinite(zp) and np.isfinite(zp_error) and zp_error>=0,"Invalid calibration")
        noise=positive(load_json(args.limits)["background_sigma"],"background sigma")
        budget=pr8["fit_max_nfev"]
        require(bool(proposals),"No verified position proposals")
        args.output.mkdir(parents=True,exist_ok=False)
        tables=args.output/"tables";images=args.output/"images";tables.mkdir();images.mkdir()
    except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:p.exit(1,f"Reconstruction validation failed: {exc}\n")
    start=perf_counter()
    saturation=None
    for key in ("SATURATE","SATLEVEL","SATURATION"):
        try:
            level=float(header.get(key,np.nan))
            if np.isfinite(level) and level>0:
                saturation=level;break
        except (TypeError,ValueError):pass
    models,diagnostics,bg,mask,tiles,_=fit_models(
        image,proposals,seeds,gabor,run["config"]["match_radius"],budget,radius,
        sigma=noise,saturation=saturation,exptime=exptime,zp=zp,zp_error=zp_error,
        progress=lambda done,total,accepted:print(f"Raw fit {done}/{total}; accepted {accepted}",flush=True))
    write_table(tables/"background_tiles.csv",tiles)
    write_table(tables/"raw_fit_attempts.csv",diagnostics)
    require(bool(models),"No accepted raw profiles; inspect attempt diagnostics")
    stellar=render((h,w),models)
    write_table(tables/"raw_models.csv",models)
    write_table(tables/"residual_summary.csv",residual_stats(image,bg,stellar,mask))
    calrows=read_csv(args.calibration/"jc_v_calibration_stars.csv")
    anchors=anchor_comparison(models,cohort,maps,raw,calrows,ids)
    if anchors:write_table(tables/"anchor_photometry.csv",anchors)
    accepted={a["candidate_index"] for a in models}
    meta=load_json(args.gaia/"expected_stars.json")
    shifts=[(a,b,translate_reference(g,dx,dy,w,h,m)) for a,b,dx,dy in controls(r,w,h,m)]
    summary=[];sweep=[];matches=[];bins=[];nulls=[];chance=[];sets={}
    for name,rows in (("gate_1_all",proposals),("gate_1_accepted_ids",[a for a in proposals if a["candidate_index"] in accepted]),
                      ("raw_models",models)):
        st,sw,mt,mb,nr,cs,assoc=evaluate_catalog(name,"final",rows,g,ids,v,eligible,bright,
            meta,w,h,m,r,pr8["evaluation_radii_px"],shifts)
        summary.append(st);sweep.extend(sw);matches.extend(mt);bins.extend(mb);nulls.extend(nr);chance.append(cs);sets[name]=assoc
        print(f"{name}: {len(rows)} rows, {st['matched']} associations, {st['matched_bright']}/{st['bright_catalog']} bright",flush=True)
    trans=[dict(arm=name,control="gate_1_accepted_ids",**row)
           for name in sets for row in identity_changes(sets["gate_1_accepted_ids"],sets[name],bright)]
    for name,rows in (("stage_summary",summary),("radius_sweep",sweep),("associations",matches),
                      ("magnitude_recovery",bins),("chance_controls",nulls),("chance_summary",chance),("transitions",trans)):
        if rows:write_table(tables/(name+".csv"),rows,MATCH_FIELDS if name=="associations" else None)
    counts=Counter(a["status"] for a in diagnostics)
    ratios=[a["flux_ratio"] for a in anchors if a["flux_ratio"] is not None]
    vres=[a["v_residual"] for a in anchors if a["v_residual"] is not None]
    separations=[a["raw_separation_px"] for a in anchors if a["raw_separation_px"] is not None]
    anchor_stats=[]
    for name,values in (("flux_ratio",ratios),("v_residual",vres),("raw_separation_px",separations)):
        if values:
            a=bootstrap_median(values,2000,851);b=bootstrap_median(values,4000,851)
            anchor_stats.append(dict(metric=name,n=len(values),median=float(np.median(values)),
                p16=float(np.percentile(values,16)),p84=float(np.percentile(values,84)),
                p90=float(np.percentile(values,90)),ci_low=float(a[0]),ci_high=float(a[1]),
                ci_4000_low=float(b[0]),ci_4000_high=float(b[1]),
                max_ci_endpoint_change=float(np.max(np.abs(a-b)))))
    if anchor_stats:write_table(tables/"anchor_summary.csv",anchor_stats)
    errors=[abs(a["aperture_flux_5x_counts"]-a["aperture_flux_counts"])/a["aperture_flux_counts"]
            for a in models if a["aperture_flux_counts"] is not None]
    save_images(images,image,bg,stellar,header)
    report=dict(image_sha256=run["image_sha256"],image_shape=[h,w],proposals=len(proposals),accepted=len(models),
        fit_statuses=dict(counts),fit_budget_per_attempt=budget,beta=BETA,fwhm_bounds_px=[FWHM_MIN,FWHM_MAX],
        max_seed_shift_px=MAX_SHIFT,render_radius_px=RENDER_RADIUS,fit_pixel_oversample=FIT_OVERSAMPLE,
        integrated_counts_assumed=not bool(str(header.get("BUNIT","")).strip()),exposure_seconds=exptime,
        aperture_radius_pixels=radius,zero_point=zp,background_sigma_adopted=noise,saturation_header_level=saturation,
        total_model_flux_counts=float(sum(a["total_model_flux_counts"] for a in models)),
        stellar_rendered_flux_counts=float(stellar.sum()),
        calibrated_model_apertures=sum(a["aperture_complete"] for a in models),
        conditional_photometric_errors=sum(a["v_error_conditional"] is not None for a in models),
        aperture_quadrature_relative_median=float(np.median(errors)) if errors else None,
        aperture_quadrature_relative_max=float(np.max(errors)) if errors else None,
        raw_anchors=len(anchors),raw_anchor_apertures=len(ratios),
        anchor_flux_ratio_median=float(np.median(ratios)) if ratios else None,
        anchor_v_residual_median=float(np.median(vres)) if vres else None,
        elapsed_seconds=perf_counter()-start,input_sha256={str(p):image_sha256(p) for p in paths},
        limitations=["Circular Moffat with fixed beta=3, per-star width and bounded centroid; no simultaneous deblending. Known saturation level masks affected fit stamps; missing saturation level leaves saturation unassessed.",
          "Nearest-proposal pixel assignment, tile-median background and local residual constant are approximations. Local constants are not summed.",
          "Finite render stamps and edge clipping omit wings; analytic total and rendered flux are separate from the calibration aperture.",
          "Aperture magnitude uses pixel-integrated model and exact fractional circle aperture weights; compare to selected PR5 calibrators, not independent truth. Anchor bootstrap intervals conditional on this sample.",
          "Conditional fit covariance assumes independent background-only noise, fixed beta and background, no shot noise or spatial systematics.",
          "Numerical convergence and Gaia associations are not physical PSF validation or ground-truth detection accuracy.",
          "One previously inspected field; no changes to the detector or legacy reconstruction defaults."])
    (tables/"raw_reconstruction.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(f"Accepted {len(models)}/{len(proposals)} raw-image models. Saved tables and FITS maps to {args.output}")


if __name__=="__main__":
    main()
