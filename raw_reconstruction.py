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


BETA=3.
FWHM_MIN,FWHM_MAX=1.2,6.
FIT_RADIUS=7
RENDER_RADIUS=25
TILE=128
FIT_OVERSAMPLE=3
MAX_SHIFT=1.
FIT_FIELDS=("amplitude","fwhm_px","x","y","local_offset")


def alpha_from_fwhm(fwhm,beta=BETA):
    return fwhm/(2*np.sqrt(2**(1/beta)-1))


def pixel_profile(x,y,cx,cy,fwhm,oversample=FIT_OVERSAMPLE):
    """Midpoint quadrature of circular Moffat over each unit pixel."""
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    alpha=alpha_from_fwhm(fwhm)
    offs=(np.arange(oversample,dtype=float)+.5)/oversample-.5
    dx=(x[...,None,None]-cx+offs[None,:])/alpha
    dy=(y[...,None,None]-cy+offs[:,None])/alpha
    return np.mean((1+dx*dx+dy*dy)**(-BETA),axis=(-2,-1))


def stamp(cx,cy,width,height,radius):
    """Zero-based integer pixel centers with clipped rectangular footprint."""
    ix,iy=int(round(cx)),int(round(cy))
    x0,x1=max(0,ix-radius),min(width,ix+radius+1)
    y0,y1=max(0,iy-radius),min(height,iy+radius+1)
    yy,xx=np.mgrid[y0:y1,x0:x1]
    return (slice(y0,y1),slice(x0,x1)),xx,yy


def circle_weights(x,y,cx,cy,radius):
    """Exact circular aperture/pixel fractional overlap using strip integrals."""
    x=np.asarray(x,dtype=float)-cx;y=np.asarray(y,dtype=float)-cy
    R=positive(radius,"aperture radius")
    far=(np.abs(x)+.5)**2+(np.abs(y)+.5)**2
    near=np.maximum(np.abs(x)-.5,0)**2+np.maximum(np.abs(y)-.5,0)**2
    weights=np.zeros_like(x)
    weights[far<=R*R]=1.
    def integral(t):
        return .5*(t*math.sqrt(max(0.,R*R-t*t))+R*R*math.asin(max(-1.,min(1.,t/R))))
    for i in np.flatnonzero((near<R*R)&(far>R*R)):
        a,b=max(-R,x.flat[i]-.5),min(R,x.flat[i]+.5)
        lo,hi=y.flat[i]-.5,y.flat[i]+.5
        cuts=[a,b]
        for edge in (lo,hi):
            if abs(edge)<R:
                t=math.sqrt(R*R-edge*edge)
                cuts.extend(q for q in (-t,t) if a<q<b)
        cuts=sorted(set(cuts));area=0.
        for u,v in zip(cuts,cuts[1:]):
            mid=(u+v)/2
            root=math.sqrt(max(0.,R*R-mid*mid))
            if min(hi,root)<=max(lo,-root):continue
            top_is_circle=root<hi;bottom_is_circle=-root>lo
            const=(0 if top_is_circle else hi)-(0 if bottom_is_circle else lo)
            area+=const*(v-u)+(int(top_is_circle)+int(bottom_is_circle))*(integral(v)-integral(u))
        weights.flat[i]=max(0.,min(1.,area))
    return weights


def aperture_model_flux(p,radius,oversample=FIT_OVERSAMPLE):
    """Aperture-weighted *pixel-integrated* model counts, not infinite flux."""
    amp,fwhm,cx,cy,_=p
    n=int(np.ceil(radius+1))
    yy,xx=np.mgrid[int(round(cy))-n:int(round(cy))+n+1,
                   int(round(cx))-n:int(round(cx))+n+1]
    return float(amp*np.sum(pixel_profile(xx,yy,cx,cy,fwhm,oversample)*
                            circle_weights(xx,yy,cx,cy,radius)))


def aperture_inside(x,y,r,w,h):
    # Image covers [-.5,w-.5] x [-.5,h-.5] in pixel-center convention.
    return bool(x-r>=-.5 and y-r>=-.5 and x+r<=w-.5 and y+r<=h-.5)


def background_map(image,proposals,tile=TILE,mask_radius=6.):
    """Robust tile medians outside all candidate masks; bilinear interpolation."""
    h,w=image.shape
    valid=np.isfinite(image)
    for x,y in points(proposals):
        sl,xx,yy=stamp(x,y,w,h,int(np.ceil(mask_radius+1)))
        valid[sl]&=np.hypot(xx-x,yy-y)>mask_radius
    require(np.any(valid),"No finite unmasked pixels for background")
    fallback=float(np.median(image[valid]))
    xs=list(range(0,w,tile));ys=list(range(0,h,tile))
    xcenter=[(a+min(a+tile,w)-1)/2 for a in xs]
    ycenter=[(a+min(a+tile,h)-1)/2 for a in ys]
    grid=np.zeros((len(ys),len(xs)));records=[]
    for i,a in enumerate(ys):
        for j,b in enumerate(xs):
            sl=np.s_[a:min(a+tile,h),b:min(b+tile,w)]
            values=image[sl][valid[sl]]
            use=len(values)>=max(8,int(.1*image[sl].size))
            value=float(np.median(values)) if use else fallback
            grid[i,j]=value
            records.append(dict(tile_x=b,tile_y=a,n_unmasked=len(values),background=value,
                                used_global_fallback=not use))
    horizontal=np.array([np.interp(np.arange(w),xcenter,row) for row in grid])
    bg=np.array([np.interp(np.arange(h),ycenter,horizontal[:,j]) for j in range(w)]).T
    return bg,valid,records


def fit_source(residual,proposal,seed,tree,index,sigma,budget=500,saturated=None):
    """Fit amplitude, width, center and local constant on nearest-candidate pixels.

    Free fit bounded +/-1 px per axis of original FFT seed; accept only within
    the radial guard. If free fit invalid, refit at proposal with center fixed.
    No Gaia IDs or magnitudes enter the fit. Local constant is not rendered.
    """
    h,w=residual.shape
    cx,cy=float(proposal["x"]),float(proposal["y"])
    sx,sy=float(seed["x"]),float(seed["y"])
    require(np.hypot(cx-sx,cy-sy)<=MAX_SHIFT+1e-10,"Proposal violates original seed guard")
    sl,xx,yy=stamp(cx,cy,w,h,FIT_RADIUS)
    _,owner=tree.query(np.column_stack((xx.ravel(),yy.ravel())))
    mask=(owner.reshape(xx.shape)==index)&np.isfinite(residual[sl])
    x,y=xx[mask],yy[mask];data=residual[sl][mask]
    def rejected(status,**kw):
        return dict(status=status,n_pixels=len(data),attempts=0,nfev=0,method="none",
                    bound_width=False,**kw),None,None
    if len(data)<25:return rejected("insufficient_pixels")
    near=np.hypot(x-cx,y-cy)<=2.
    if not np.any(near):return rejected("no_core_pixels")
    if saturated is not None and np.any(saturated[sl][mask]):
        return rejected("saturation_flag")
    bg=float(np.median(data[np.hypot(x-cx,y-cy)>4])) if np.any(np.hypot(x-cx,y-cy)>4) else float(np.median(data))
    amp=max(float(np.max(data[near])-bg),sigma*.01)
    count=0;attempts=0;last="not_attempted"
    lo_x,hi_x=max(-.5,sx-MAX_SHIFT),min(w-.5,sx+MAX_SHIFT)
    lo_y,hi_y=max(-.5,sy-MAX_SHIFT),min(h-.5,sy+MAX_SHIFT)
    for free in (True,False):
        attempts+=1
        if free:
            initial=[amp,3.,np.clip(cx,lo_x,hi_x),np.clip(cy,lo_y,hi_y),bg]
            lo=[0.,FWHM_MIN,lo_x,lo_y,-np.inf];hi=[np.inf,FWHM_MAX,hi_x,hi_y,np.inf]
            def full(q):return np.asarray(q)
        else:
            initial=[amp,3.,bg];lo=[0.,FWHM_MIN,-np.inf];hi=[np.inf,FWHM_MAX,np.inf]
            def full(q):return np.array([q[0],q[1],cx,cy,q[2]])
        def fn(q):
            A,f,X,Y,b=full(q)
            return (A*pixel_profile(x,y,X,Y,f)+b-data)/sigma
        try:
            opt=least_squares(fn,initial,bounds=(lo,hi),max_nfev=budget,
                              x_scale="jac",ftol=1e-7,xtol=1e-7,gtol=1e-7)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError):
            last="solver_error";continue
        count+=int(opt.nfev)
        p=full(opt.x)
        A,f,X,Y,b=p
        if not opt.success or not np.isfinite(p).all():
            last="not_converged";continue
        if np.hypot(X-sx,Y-sy)>MAX_SHIFT+1e-10:
            last="radial_guard";continue
        width_bound=bool(f<=FWHM_MIN+1e-5 or f>=FWHM_MAX-1e-5)
        if width_bound or A<=1e-8:
            last="width_bound" if width_bound else "zero_amplitude";continue
        # Covariance conditional on independent, equal background-only noise,
        # no parameter bounds active, fixed beta and given background estimate.
        cov=None
        jac=opt.jac
        if not np.any(opt.active_mask) and np.linalg.matrix_rank(jac)==jac.shape[1]:
            try:
                small=np.linalg.inv(jac.T@jac)
                if np.isfinite(small).all() and np.all(np.diag(small)>=0):
                    if free:cov=small
                    else:
                        cov=np.zeros((5,5));cov[np.ix_([0,1,4],[0,1,4])]=small
            except np.linalg.LinAlgError:pass
        return dict(status="accepted",n_pixels=len(data),attempts=attempts,nfev=count,
                    method="free" if free else "fixed",bound_width=False,
                    local_resid_rms=float(np.sqrt(np.mean((fn(opt.x)*sigma)**2))),
                    covariance_available=cov is not None),p,cov
    return dict(status=last,n_pixels=len(data),attempts=attempts,nfev=count,method="none",
                bound_width=last=="width_bound"),None,None


def photometry(p,cov,radius,exptime,zp,zp_error,w,h):
    """Report same-aperture model magnitude, conditional on simple PSF/noise."""
    A,f,x,y,_=p
    alpha=alpha_from_fwhm(f)
    total=float(A*np.pi*alpha**2/(BETA-1))
    out=dict(total_model_flux_counts=total,aperture_complete=aperture_inside(x,y,radius,w,h),
             aperture_flux_counts=None,aperture_flux_error_conditional=None,
             aperture_flux_counts_per_second=None,v_model=None,v_error_conditional=None,
             aperture_flux_5x_counts=None)
    if not out["aperture_complete"]:return out
    flow=aperture_model_flux(p,radius)
    require(flow>0 and np.isfinite(flow),"Invalid aperture flux")
    out.update(aperture_flux_counts=flow,aperture_flux_counts_per_second=flow/exptime,
               v_model=float(zp+instrumental_magnitude(flow,exptime)),
               aperture_flux_5x_counts=aperture_model_flux(p,radius,5))
    if cov is not None:
        grad=np.zeros(5)
        # Differentiate the actual aperture-weighted model, including subpixel
        # centroid and width dependence. Local constant intentionally omitted.
        grad[0]=flow/A
        for j in (1,2,3):
            step=1e-4;v1=p.copy();v2=p.copy()
            v1[j]+=step;v2[j]-=step
            grad[j]=(aperture_model_flux(v1,radius)-aperture_model_flux(v2,radius))/(2*step)
        var=float(grad@cov@grad)
        if var>=0 and np.isfinite(var):
            err=np.sqrt(var)
            out["aperture_flux_error_conditional"]=float(err)
            out["v_error_conditional"]=float(np.hypot(2.5/np.log(10)*err/flow,zp_error))
    return out


def render(shape,models,radius=RENDER_RADIUS):
    stellar=np.zeros(shape,dtype=float);h,w=shape
    for row in models:
        A,f,x,y=[float(row[k]) for k in ("amplitude","fwhm_px","x","y")]
        sl,xx,yy=stamp(x,y,w,h,radius)
        component=A*pixel_profile(xx,yy,x,y,f)
        stellar[sl]+=component
        row["rendered_flux_counts"]=float(component.sum())
    return stellar


def residual_stats(raw,bg,stellar,mask):
    """Compare on identical finite pixels, not independently cropped residuals."""
    out=[]
    for name,keep in (("all_finite",np.isfinite(raw)),("unmasked_background",mask)):
        before=raw[keep]-bg[keep];after=before-stellar[keep]
        for stage,a in (("background_only",before),("reconstructed",after)):
            med=float(np.median(a))
            out.append(dict(region=name,stage=stage,pixels=len(a),median=med,
                            rms=float(np.sqrt(np.mean(a*a))),
                            mad_sigma=float(1.4826*np.median(np.abs(a-med))),
                            p90_abs=float(np.percentile(np.abs(a),90))))
    return out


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
    bg,mask,tiles=background_map(image,proposals)
    write_table(tables/"background_tiles.csv",tiles)
    residual=image-bg
    tree=cKDTree(points(proposals));support=nearest_gabor(seeds,gabor,run["config"]["match_radius"])
    saturation=None
    for key in ("SATURATE","SATLEVEL","SATURATION"):
        try:
            level=float(header.get(key,np.nan))
            if np.isfinite(level) and level>0:
                saturation=level;break
        except (TypeError,ValueError):pass
    saturated=image>=saturation if saturation is not None else None
    diagnostics=[];models=[]
    for index,q in enumerate(proposals):
        i=q["candidate_index"];s=seeds[i]
        status,fit,cov=fit_source(residual,q,s,tree,index,noise,budget,saturated=saturated)
        dist,_=tree.query([q["x"],q["y"]],k=2)
        diagnostics.append(dict(candidate_index=i,proposal_x=q["x"],proposal_y=q["y"],
            seed_x=s["x"],seed_y=s["y"],gabor_supported=support[i][1],
            nearest_proposal_px=float(dist[1]) if np.isfinite(dist[1]) else None,
            status=status["status"],method=status["method"],n_pixels=status["n_pixels"],
            attempts=status["attempts"],nfev=status["nfev"],bound_width=status["bound_width"],
            local_resid_rms=status.get("local_resid_rms"),covariance_available=status.get("covariance_available",False)))
        if fit is not None:
            row=dict(candidate_index=i,**dict(zip(FIT_FIELDS,map(float,fit))),
                     beta=BETA,method=status["method"],gabor_supported=support[i][1],
                     shift_from_seed_px=float(np.hypot(fit[2]-float(s["x"]),fit[3]-float(s["y"]))),
                     **photometry(fit,cov,radius,exptime,zp,zp_error,w,h))
            models.append(row)
        if (index+1)%500==0:print(f"Raw fit {index+1}/{len(proposals)}; accepted {len(models)}",flush=True)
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
