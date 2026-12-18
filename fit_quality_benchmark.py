"""Offline FFT centroid audit and optional bounded retries of PR8 failed fits.

Position-only arms hold the original deduplicated seed identities fixed.
They are not fitted PSF catalogs and must not be used for reconstruction.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from astrometry import (bootstrap_median, controls, load_json, require,
                        translate_reference, validate_inputs)
from crossmatch import inside, one_to_one, points, read_csv
from detection_pipeline import deduplicate
from photometry import image_sha256
from psf_fit import moffat_psf
from selection_benchmark import (FIT_FIELDS, MATCH_FIELDS, evaluate_catalog,
                                 select_candidates, write_table, identity_changes)

POSITION_ARMS = ("fitted_control", "seed_positions", "gate_0p5", "gate_1", "gate_2")
GATES = {"gate_0p5":.5,"gate_1":1.,"gate_2":2.}


def fit_tuple(row):
    return tuple(float(row[k]) for k in FIT_FIELDS)


def dedup_rows(rows):
    """Run the unchanged deduplicator on original stable seed order."""
    ordered=sorted(rows,key=lambda a:int(a["candidate_index"]))
    tuples=[fit_tuple(a) for a in ordered]
    by_identity={id(t):a for t,a in zip(tuples,ordered)}
    return [by_identity[id(t)] for t in deduplicate(tuples)]


def verify_lineage(seeds,attempts,fitted,final):
    require(len(seeds)==len(attempts),"Fit attempt count differs")
    success=[]
    for i,(s,a) in enumerate(zip(seeds,attempts)):
        require(int(s["candidate_index"])==int(a["candidate_index"])==i
                and float(s["x"])==float(a["x"]) and float(s["y"])==float(a["y"]),
                "Attempt and seed identity/order differ")
        if a["status"]=="converged":
            success.append(i)
            require(0<int(a["nfev"]),"Invalid successful fit evaluation count")
    require(success==[int(a["candidate_index"]) for a in fitted],
            "Fitted identities differ from converged attempts")
    require(all(np.isfinite(fit_tuple(a)).all() and float(a["alpha_x"])>0
                and float(a["alpha_y"])>0 and float(a["beta"])>1 for a in fitted),
            "Nonfinite or invalid saved fit")
    require(dedup_rows(fitted)==final,"Saved final rows differ from original deduplication")


def input_paths(d,g,l,c,x):
    paths=[d/"run.json",g/"expected_stars.json",g/"gaia_footprint.csv",l,
           c/"calibration.json",c/"jc_v_calibration_stars.csv",x/"crossmatch.json",
           d/"fit_diagnostics.csv"]
    for stage in ("gabor","fft","matched","fitted","final"):
        paths.extend([d/(stage+".csv"),x/stage/"matches.csv"])
    return paths


def load_verified_fft(d,g,l,c,x,pr8):
    ref=validate_inputs(d,g,l,c,x)
    w,h,m,r,ids,gxy,v,eligible,bright,raw,_,_=ref
    run=load_json(d/"run.json")
    cross=load_json(x/"crossmatch.json")
    report=load_json(pr8/"selection_benchmark.json")
    require(report["mode"]=="full_refit" and all(report[k] is True for k in
            ("control_seed_order_verified","control_full_fit_verified","control_reference_pairs_verified")),
            "PR8 full experiment not verified")
    require(report["image_sha256"]==run["image_sha256"] and report["image_shape"]==[h,w]
            and report["original_detector_config"]==run["config"]
            and report["fit_max_nfev"]==run["config"]["fit_max_nfev"]
            and report["common_margin_px"]==m and report["evaluation_radius_px"]==r
            and report["evaluation_radii_px"]==sorted(set([r]+cross["radius_sweep_pixels"]))
            and report["gaia_sources"]==len(ids) and report["bright_sources"]==int(bright.sum()),
            "PR8 metadata differs from verified reference")
    paths=input_paths(d,g,l,c,x)
    hashes={str(p):image_sha256(p) for p in paths}
    expected=Counter([*hashes.values(),run["image_sha256"]])
    require(Counter(report["input_sha256"].values())==expected,
            "PR8 input fingerprints differ")
    folder=pr8/"fft_only"
    files={s:folder/(s+".csv") for s in ("selected","fit_diagnostics","fitted","final")}
    seeds,attempts,fitted,final=[read_csv(files[s]) for s in files]
    config=run["config"]
    gabor=points(read_csv(d/"gabor.csv"));fft=points(read_csv(d/"fft.csv"))
    selected=select_candidates(gabor,fft,config["match_radius"],config["matching_method"],"fft_only")
    require(len(seeds)==len(selected) and all(
        all(str(a[k])==b[k] for k in ("candidate_index","origin","origin_index"))
        and float(a["x"])==float(b["x"]) and float(a["y"])==float(b["y"])
        for a,b in zip(selected,seeds)),"PR8 FFT seed rows differ")
    verify_lineage(seeds,attempts,fitted,final)
    require(all(int(a["nfev"])<=report["fit_max_nfev"] for a in attempts
                if a["status"]=="converged"),"Saved successful evaluation count exceeds budget")
    # Recompute primary assignments and verify all archived FFT association
    # identities, including catalog-index and original selected-seed index.
    assoc_rows=read_csv(pr8/"associations.csv")
    maps={}
    for stage,rows in (("selected",seeds),("fitted",fitted),("final",final)):
        xy=points(rows);keep=inside(xy,w,h,m);ix=np.flatnonzero(keep)
        pairs,dd,gd=one_to_one(xy[keep],gxy,r)
        actual={(int(ix[i]),int(rows[ix[i]]["candidate_index"]),ids[j]) for i,j in pairs}
        saved=[a for a in assoc_rows if a["strategy"]=="fft_only" and a["stage"]==stage]
        require(len(saved)==len(actual) and actual=={
            (int(a["catalog_index"]),int(a["candidate_index"]),a["source_id"]) for a in saved},
            f"PR8 FFT {stage} association identities differ")
        maps[stage]={int(rows[ix[i]]["candidate_index"]):(j,bool(dd[i]==1 and gd[j]==1))
                     for i,j in pairs}
    paths += list(files.values())+[pr8/"selection_benchmark.json",pr8/"associations.csv"]
    return ref,run,report,seeds,attempts,fitted,final,gabor,maps,paths


def fixed_cohort(seeds,final,w,h,m):
    """Both positions must be in the same footprint; never change IDs by arm."""
    ix=[int(a["candidate_index"]) for a in final]
    original=[seeds[i] for i in ix]
    mask=inside(points(final),w,h,m)&inside(points(original),w,h,m)
    return [(s,f) for s,f,k in zip(original,final,mask) if k]


def positions_for(cohort,arm):
    require(arm in POSITION_ARMS,"Unknown position arm")
    rows=[]
    for seed,fit in cohort:
        sx,sy=float(seed["x"]),float(seed["y"])
        fx,fy=float(fit["x"]),float(fit["y"])
        shift=float(np.hypot(fx-sx,fy-sy))
        use_fit=arm=="fitted_control" or (arm in GATES and shift<=GATES[arm])
        x,y=(fx,fy) if use_fit else (sx,sy)
        rows.append(dict(candidate_index=int(seed["candidate_index"]),x=x,y=y,
                         position_origin="fit" if use_fit else "seed",displacement_px=shift))
    return rows


def nearest_gabor(seeds,gabor,radius):
    """A support feature independent of Gaia labels, not a detection gate."""
    if not len(gabor):
        return [(None,False) for _ in seeds]
    dist,_=cKDTree(gabor).query(points(seeds))
    return [(float(d),bool(d<=radius)) for d in dist]


def anchor_stats(arms,cohort,maps,raw,repeats,seed=851):
    """Freeze unambiguous PR8 FFT-seed IDs; compare to raw DAO centroid by ID."""
    selected=maps["selected"]
    anchors=[(int(s["candidate_index"]),selected[int(s["candidate_index"])][0])
             for s,_ in cohort if int(s["candidate_index"]) in selected
             and selected[int(s["candidate_index"])][1]
             and selected[int(s["candidate_index"])][0] in raw]
    raw_xy=np.asarray([raw[j] for _,j in anchors],dtype=float).reshape(-1,2)
    out=[]
    if not anchors:
        return [dict(arm=name,anchors=0,median_sep_px=None,p90_sep_px=None,
                     paired_improvement_median=None,ci_low=None,ci_high=None,
                     improved=0,worsened=0,unchanged=0) for name in arms]
    def distance(rows):
        index={a["candidate_index"]:a for a in rows}
        return np.linalg.norm(points([index[i] for i,_ in anchors])-raw_xy,axis=1)
    control=distance(arms["fitted_control"])
    for name,rows in arms.items():
        sep=distance(rows)
        delta=control-sep
        ci=bootstrap_median(delta,repeats,seed)
        out.append(dict(arm=name,anchors=len(anchors),median_sep_px=float(np.median(sep)),
                        p90_sep_px=float(np.percentile(sep,90)),
                        paired_improvement_median=float(np.median(delta)),
                        ci_low=float(ci[0]),ci_high=float(ci[1]),
                        improved=int(np.count_nonzero(delta>1e-12)),
                        worsened=int(np.count_nonzero(delta< -1e-12)),
                        unchanged=int(np.count_nonzero(np.abs(delta)<=1e-12))))
    return out


def retry_failures(image,seeds,attempts,budget):
    """Only retry original budget-exhausted attempts; verify baseline status."""
    failed=[int(a["candidate_index"]) for a in attempts if a["status"]=="RuntimeError"
            and "maximum number of function evaluations" in a["message"]]
    attempts_out=[];results={}
    for cap in (budget,2*budget,4*budget):
        fits=[]
        for i in failed:
            s=seeds[i];info={};t=perf_counter()
            result=moffat_psf(image,float(s["x"]),float(s["y"]),diagnostics=info,max_nfev=cap)
            elapsed=perf_counter()-t
            if cap==budget:
                require(info["status"]==attempts[i]["status"]
                        and info["message"]==attempts[i]["message"] and result is None,
                        f"Original failed seed {i} did not reproduce")
            attempts_out.append(dict(candidate_index=i,budget=cap,status=info["status"],
                nfev=info.get("nfev"),covariance_finite=info.get("covariance_finite"),
                elapsed_seconds=elapsed,message=info.get("message",""),
                **{k:(float(v) if result is not None else None)
                   for k,v in zip(FIT_FIELDS,result if result is not None else [None]*len(FIT_FIELDS))}))
            if result is not None:
                require(info["status"]=="converged" and np.isfinite(result).all()
                        and result[3]>0 and result[4]>0 and result[5]>1,
                        f"Invalid retry result for seed {i}")
                fits.append(dict(candidate_index=i,**dict(zip(FIT_FIELDS,result))))
            else:
                require(info["status"]!="converged",f"Missing converged retry result for seed {i}")
        results[cap]=fits
    return failed,attempts_out,results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("detections","gaia","limits","calibration","crossmatch","pr8","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--input",type=Path,help="Optional original FITS for the bounded failure retries")
    parser.add_argument("--bootstrap-repeats",type=int,default=2000)
    args=parser.parse_args(argv)
    try:
        require(args.bootstrap_repeats>=200,"At least 200 bootstrap draws required")
        ref,run,pr8,seeds,attempts,fitted,final,gabor,maps,paths=load_verified_fft(
            args.detections,args.gaia,args.limits,args.calibration,args.crossmatch,args.pr8)
        w,h,m,r,ids,g,v,eligible,bright,raw,_,_=ref
        meta=load_json(args.gaia/"expected_stars.json")
        cohort=fixed_cohort(seeds,final,w,h,m)
        require(bool(cohort),"No common-footprint final candidate IDs")
        supports=nearest_gabor(seeds,gabor,run["config"]["match_radius"])
        shifts=[(a,b,translate_reference(g,dx,dy,w,h,m)) for a,b,dx,dy in controls(r,w,h,m)]
        image=None
        if args.input is not None:
            require(image_sha256(args.input)==run["image_sha256"],"Original FITS fingerprint differs")
            from gradient_median import gradient_median
            image,_=gradient_median(str(args.input))
            require(list(image.shape)==[h,w],"Image shape differs")
            paths.append(args.input)
        args.output.mkdir(parents=True,exist_ok=False)
    except (ValueError,OSError,KeyError,TypeError,ImportError) as exc:
        parser.exit(1,f"Fit-quality validation failed: {exc}\n")
    arms={name:positions_for(cohort,name) for name in POSITION_ARMS}
    # Per-seed diagnostic features and lineage, never used to fit a Gaia-based gate.
    fitmap={int(a["candidate_index"]):a for a in fitted}
    final_ids={int(a["candidate_index"]) for a in final}
    diagnostic=[]
    for i,(s,a) in enumerate(zip(seeds,attempts)):
        f=fitmap.get(i);dist,supported=supports[i]
        dx=None if f is None else float(f["x"])-float(s["x"])
        dy=None if f is None else float(f["y"])-float(s["y"])
        ax,ay,beta=(None,None,None) if f is None else (float(f["alpha_x"]),float(f["alpha_y"]),float(f["beta"]))
        diagnostic.append(dict(candidate_index=i,seed_x=s["x"],seed_y=s["y"],
            fit_x=None if f is None else f["x"],fit_y=None if f is None else f["y"],
            displacement_px=None if f is None else float(np.hypot(dx,dy)),
            fwhm_geometric_px=None if f is None else float(2*np.sqrt(2**(1/beta)-1)*np.sqrt(ax*ay)),
            axis_ratio=None if f is None else min(ax,ay)/max(ax,ay),
            status=a["status"],nfev=a["nfev"],covariance_finite=a["covariance_finite"],
            retained_final=i in final_ids,gabor_distance_px=dist,gabor_supported=supported,
            **{stage+"_source_id":ids[maps[stage][i][0]] if i in maps[stage] else ""
               for stage in ("selected","fitted","final")}))
    write_table(args.output/"seed_fit_diagnostics.csv",diagnostic)
    anchors=anchor_stats(arms,cohort,maps,raw,args.bootstrap_repeats)
    write_table(args.output/"raw_anchor_summary.csv",anchors)
    retry_table=[];retry_summary=[]
    if image is not None:
        budget=pr8["fit_max_nfev"]
        failed,retry_table,results=retry_failures(image,seeds,attempts,budget)
        if retry_table:
            write_table(args.output/"retry_attempts.csv",retry_table)
        a,b=({int(f["candidate_index"]):f for f in results[cap]} for cap in (2*budget,4*budget))
        stable={i for i in a.keys()&b.keys() if np.allclose(fit_tuple(a[i]),fit_tuple(b[i]),rtol=1e-9,atol=1e-9)}
        arms["retry_control"]=final
        for cap in (2*budget,4*budget):
            name=f"retry_{cap}"
            arm=dedup_rows([*fitted,*results[cap]])
            arms[name]=arm
            retry_summary.append(dict(budget=cap,original_budget_exhausted=len(failed),
                converged=len(results[cap]),still_failed=len(failed)-len(results[cap]),
                stable_across_larger_budgets=len(stable),final_total=len(arm)))
        write_table(args.output/"retry_summary.csv",retry_summary)
    summary=[];sweep=[];matches=[];bins=[];chance=[];nulls=[];support_stats=[];sets={};trans=[]
    for name,rows in arms.items():
        write_table(args.output/(name+".csv"),rows)
        stat,sw,mt,mb,nr,cs,assoc=evaluate_catalog(
            name,"final",rows,g,ids,v,eligible,bright,meta,w,h,m,r,pr8["evaluation_radii_px"],shifts)
        summary.append(dict(**stat,seed_positions=sum(a.get("position_origin")=="seed" for a in rows)
                            if name in POSITION_ARMS else None))
        sweep.extend(sw);matches.extend(mt);bins.extend(mb);chance.append(cs);nulls.extend(nr);sets[name]=assoc
        assoc_by_seed={int(a["candidate_index"]):a for a in mt}
        good=inside(points(rows),w,h,m)
        for supported in (True,False):
            cohort_ids={int(a["candidate_index"]) for a,k in zip(rows,good)
                        if k and supports[int(a["candidate_index"])][1]==supported}
            matched=[assoc_by_seed[i] for i in cohort_ids if i in assoc_by_seed]
            support_stats.append(dict(arm=name,gabor_supported=supported,detections=len(cohort_ids),
                associated=len(matched),association_fraction=len(matched)/len(cohort_ids) if cohort_ids else None,
                bright_associated=sum(a["bright"] for a in matched)))
        control_name="retry_control" if name.startswith("retry_") else "fitted_control"
        base=sets[control_name]
        trans.extend(dict(arm=name,control=control_name,**a) for a in identity_changes(base,assoc,bright))
        print(f"{name:16s} {stat['detections']:5d} in footprint; {stat['matched']:5d} associations; "
              f"{stat['matched_bright']:5d}/{stat['bright_catalog']} bright",flush=True)
    for name,rows in (("summary",summary),("radius_sweep",sweep),("associations",matches),
                      ("magnitude_recovery",bins),("chance_controls",nulls),("chance_summary",chance),
                      ("support_summary",support_stats),("transitions",trans)):
        if rows:write_table(args.output/(name+".csv"),rows,MATCH_FIELDS if name=="associations" else None)
    report=dict(mode="position_and_retry" if image is not None else "position_only",
        image_sha256=run["image_sha256"],image_shape=[h,w],baseline_fit_budget=pr8["fit_max_nfev"],
        gaia_sources=len(ids),bright_sources=int(bright.sum()),evaluation_radius_px=r,
        common_margin_px=m,original_final_count=len(final),fixed_cohort_count=len(cohort),
        position_arms=list(POSITION_ARMS),fixed_cohort_excluded=len(final)-len(cohort),
        bootstrap_repeats=args.bootstrap_repeats,bootstrap_seed=851,
        retry_completed=image is not None,input_sha256={str(p):image_sha256(p) for p in paths},
        limitations=["Fixed cohort is the original deduplicated FFT final IDs; positions only, no new dedup or PSF reconstruction.",
                     "Gate thresholds are exploratory fixed displacement sensitivity tests and never use Gaia labels.",
                     "Gabor support is a proximity flag, not a calibrated confidence score.",
                     "Raw anchors are selected Gaia-matched DAO stars, fixed pairs and conditional paired bootstrap; spatial systematics unmodeled.",
                     "Retry arms add converged fits and rerun legacy dedup; compared with the original full FFT final catalog, not the fixed position cohort.",
                     "Only original budget-exhausted fits are retried; optimizer convergence is not physical fit validity.",
                     "All association metrics are reference-field proxies, not true detection purity/completeness. No production changes."])
    (args.output/"fit_quality_benchmark.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(f"Saved {report['mode']} audit to {args.output}")


if __name__=="__main__":
    main()
