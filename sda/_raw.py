"""Raw-image circular Moffat modeling and aperture photometry."""
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from ._coordinates import require, points
from .photometry import positive, instrumental_magnitude
from ._selection import nearest_gabor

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
    out.update(aperture_flux_counts=flow,aperture_flux_counts_per_second=None if exptime is None else flow/exptime,
               v_model=None if zp is None else float(zp+instrumental_magnitude(flow,exptime)),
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
            if zp is not None:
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



def fit_models(image, proposals, seeds, gabor, match_radius, budget, aperture_radius,
               sigma=None, saturation=None, exptime=None, zp=None, zp_error=None,
               progress=None):
    """Canonical PR10 raw fitting; estimate background-only sigma if omitted.

    The caller owns the calibration/units contract. The original research
    caller supplies its measured sigma, so the numerical baseline is unchanged.
    Empty proposals are valid; no magnitudes are manufactured without a ZP.
    """
    h,w=image.shape
    bg,mask,tiles=background_map(image,proposals)
    residual=image-bg
    if sigma is None:
        values=residual[mask]
        med=np.median(values)
        sigma=float(1.4826*np.median(np.abs(values-med)))
        if not np.isfinite(sigma) or sigma<=0:
            if proposals:
                raise ValueError("Cannot estimate positive background sigma; supply background_sigma")
            sigma=None
    if not proposals:
        return [],[],bg,mask,tiles,sigma
    sigma=positive(sigma,"background sigma")
    tree=cKDTree(points(proposals))
    support=nearest_gabor(seeds,gabor,match_radius)
    saturated=image>=saturation if saturation is not None else None
    diagnostics=[];models=[]
    for index,q in enumerate(proposals):
        i=q["candidate_index"];s=seeds[i]
        status,fit,cov=fit_source(residual,q,s,tree,index,sigma,budget,saturated=saturated)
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
                     **photometry(fit,cov,aperture_radius,exptime,zp,zp_error,w,h))
            models.append(row)
        if progress is not None and (index+1)%500==0:
            progress(index+1,len(proposals),len(models))
    return models,diagnostics,bg,mask,tiles,sigma
