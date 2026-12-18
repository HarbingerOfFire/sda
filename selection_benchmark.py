"""Compare candidate selection on a fixed PR6 field, without changing detect.py.

Use saved, verified candidates with the original image for independent refits,
or --prefit-only to audit selection without FITS access or claiming final results.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from astrometry import (controls, load_json, require, translate_reference,
                        validate_inputs)
from crossmatch import (inside, magnitude_bins, one_to_one, points, read_csv,
                        summarize, write_csv)
from detection_pipeline import match_candidates, fit_candidates, deduplicate
from photometry import image_sha256, nonnegative, positive


STRATEGIES = ("intersection", "fft_only", "union_all", "fft_supplemented")
FIT_FIELDS = ("x", "y", "amplitude", "alpha_x", "alpha_y", "beta", "theta", "offset")
SEED_FIELDS = ("candidate_index", "origin", "origin_index", "x", "y")
ATTEMPT_FIELDS = ("candidate_index", "x", "y", "elapsed_seconds", "status",
                  "nfev", "ier", "covariance_finite", "message")
MATCH_FIELDS = ("strategy","stage","catalog_index","candidate_index","source_id",
                "dx_px","dy_px","separation_px","bright")


def select_candidates(gabor, fft, radius, method, strategy):
    """Use zero-based (x,y) inputs, preserving both lists' row identities.

    The control uses the existing ordered Gabor intersection. The unrestricted
    concatenation retains duplicate seeds by design; the supplemented arm
    keeps all FFT seeds and only Gabor seeds with no FFT neighbor in radius.
    FFT-origin rows are first for every FFT-based arm; fitting is independent.
    """
    require(strategy in STRATEGIES, f"Unknown strategy: {strategy}")
    require(method in ("kdtree","brute-force"), "Invalid matching method")
    radius = nonnegative(radius, "selection radius")
    gabor = np.asarray(gabor,dtype=float).reshape(-1,2)
    fft = np.asarray(fft,dtype=float).reshape(-1,2)
    require(np.isfinite(gabor).all() and np.isfinite(fft).all(),
            "Nonfinite candidate coordinates")
    selected = []
    if strategy != "intersection":
        selected.extend(("fft", i, p) for i,p in enumerate(fft))
    if strategy in ("intersection","fft_supplemented"):
        # match_candidates uses (y,x). The membership predicate depends only
        # on coordinates; repeated Gabor rows remain distinct by index.
        supported = set(match_candidates(gabor[:,::-1],fft[:,::-1],radius,method))
        selected.extend(("gabor",i,p) for i,p in enumerate(gabor)
                        if ((p[1],p[0]) in supported) == (strategy=="intersection"))
    elif strategy == "union_all":
        selected.extend(("gabor",i,p) for i,p in enumerate(gabor))
    return [dict(candidate_index=k,origin=origin,origin_index=i,x=float(p[0]),y=float(p[1]))
            for k,(origin,i,p) in enumerate(selected)]


def fit_selection(image, seeds, budget):
    """Identical legacy fit/dedup, with original selected-seed identities."""
    attempts = []
    start = perf_counter()
    fitted = fit_candidates(image, [(r["y"],r["x"]) for r in seeds],
                            attempts,max_nfev=budget)
    fitting_seconds = perf_counter()-start
    require(len(attempts)==len(seeds), "Fit attempt count differs from selected seeds")
    for i,row in enumerate(attempts):
        require(row["candidate_index"]==i and row["x"]==seeds[i]["x"] and
                row["y"]==seeds[i]["y"], "Fit attempt identity/order differs")
    succeeded = [row["candidate_index"] for row in attempts if row["status"]=="converged"]
    require(len(succeeded)==len(fitted), "Fit attempt and result counts disagree")
    start = perf_counter()
    final = deduplicate(fitted)
    dedup_seconds = perf_counter()-start
    # The existing deduplicator retains original tuple objects, even when
    # numerical parameters tie. Preserve lineage without re-matching floats.
    by_identity = {id(row):i for i,row in zip(succeeded,fitted)}
    require(len(by_identity)==len(fitted), "Duplicate fit object identity")
    def export(rows):
        return [dict(candidate_index=by_identity[id(row)],**dict(zip(FIT_FIELDS,row)))
                for row in rows]
    return export(fitted),export(final),attempts,fitting_seconds,dedup_seconds


def check_control_seeds(seeds, saved):
    require(np.array_equal(points(seeds),points(saved)),
            "Intersection seed catalog differs from verified PR6 order/coordinates")


def check_control_fits(actual, saved, actual_attempts, saved_attempts):
    """Fail closed before evaluating other arms if control does not reproduce."""
    for stage in ("fitted","final"):
        a = np.asarray([[float(row[k]) for k in FIT_FIELDS] for row in actual[stage]],
                       dtype=float).reshape(-1,len(FIT_FIELDS))
        b = np.asarray([[float(row[k]) for k in FIT_FIELDS] for row in saved[stage]],
                       dtype=float).reshape(-1,len(FIT_FIELDS))
        require(a.shape==b.shape and np.allclose(a,b,rtol=1e-9,atol=1e-9),
                f"Control {stage} count/ordered parameters differ from PR6")
    def attempt_identity(rows):
        return [(int(r["candidate_index"]),float(r["x"]),float(r["y"]),r["status"])
                for r in rows]
    require(attempt_identity(actual_attempts)==attempt_identity(saved_attempts),
            "Control fit statuses or attempt identities differ from PR6")


def write_table(path,rows,fields=None):
    if fields is None:
        fields = list(rows[0])
    write_csv(path,fields,rows)


def evaluate_catalog(strategy,stage,rows,g,ids,v,eligible,bright,meta,
                     w,h,margin,radius,radii,shift_catalogs):
    """One-to-one matching, with identical common footprint and Gaia pool."""
    xy = points(rows)
    keep = inside(xy,w,h,margin)
    d = xy[keep]
    indices = np.flatnonzero(keep)
    sweep, matches, bins, null_rows = [], [], [], []
    for r in radii:
        pairs,dd,gd = one_to_one(d,g,r)
        stats,assoc = summarize(d,g,v,eligible,meta,pairs,dd,gd)
        stat = dict(strategy=strategy,stage=stage,radius_px=r,
                    input_detections=len(rows),excluded_detections=len(rows)-len(d),
                    **stats)
        sweep.append(stat)
        if r==radius:
            chosen = stat
            selected = {j for _,j in pairs}
            for i,j in pairs:
                ix=int(indices[i])
                dx,dy=d[i]-g[j]
                matches.append(dict(strategy=strategy,stage=stage,catalog_index=ix,
                    candidate_index=rows[ix]["candidate_index"],source_id=ids[j],
                    dx_px=float(dx),dy_px=float(dy),separation_px=float(np.hypot(dx,dy)),
                    bright=bool(bright[j])))
            bins = [dict(strategy=strategy,stage=stage,**row)
                    for row in magnitude_bins(v,eligible,assoc,meta["central_limit"])]
    for scale,angle,shifted in shift_catalogs:
        pairs,_,_ = one_to_one(d,shifted,radius)
        null_rows.append(dict(strategy=strategy,stage=stage,shift_radii=scale,
            angle_deg=angle,associations=len(pairs),
            bright_associations=sum(bool(bright[j]) for _,j in pairs)))
    counts = [row["associations"] for row in null_rows]
    chance = dict(strategy=strategy,stage=stage,observed_associations=chosen["matched"],
                  displaced_min=min(counts),displaced_median=float(np.median(counts)),
                  displaced_max=max(counts))
    return chosen,sweep,matches,bins,null_rows,chance,selected


def identity_changes(a,b,bright):
    mask = set(np.flatnonzero(bright))
    for subset in ("all","bright"):
        x,y = (a&mask,b&mask) if subset=="bright" else (a,b)
        yield dict(subset=subset,from_recovered=len(x),to_recovered=len(y),
                   retained=len(x&y),lost=len(x-y),gained=len(y-x))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("detections","gaia","limits","calibration","crossmatch","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input",type=Path,help="The same fingerprinted FITS; run all four refits")
    mode.add_argument("--prefit-only",action="store_true",help="Saved candidate comparison only")
    args=parser.parse_args(argv)
    try:
        w,h,m,r,ids,g,v,eligible,bright,_,baseline,_ = validate_inputs(
            args.detections,args.gaia,args.limits,args.calibration,args.crossmatch)
        run=load_json(args.detections/"run.json")
        cross=load_json(args.crossmatch/"crossmatch.json")
        meta=load_json(args.gaia/"expected_stars.json")
        config=run["config"]
        budget=config["fit_max_nfev"]
        require(type(budget) is int and budget>0,"Invalid saved fit budget")
        selection_radius=nonnegative(config["match_radius"],"selection radius")
        method=config["matching_method"]
        radii=sorted(set([r]+[positive(x,"evaluation radius") for x in cross["radius_sweep_pixels"]]))
        saved={s:read_csv(args.detections/(s+".csv")) for s in
               ("gabor","fft","matched","fitted","final")}
        for stage in ("gabor","fft"):
            require(inside(points(saved[stage]),w,h,config["edge_margin"]).all(),
                    f"{stage} candidate outside original input footprint")
        gabor,fft=points(saved["gabor"]),points(saved["fft"])
        check_control_seeds(select_candidates(gabor,fft,selection_radius,method,
                                  "intersection"),saved["matched"])
        shifts=[(s,a,translate_reference(g,dx,dy,w,h,m))
                for s,a,dx,dy in controls(r,w,h,m)]
        image=None
        preprocessing_seconds=None
        saved_attempts=None
        if args.input is not None:
            require(image_sha256(args.input)==run["image_sha256"],
                    "Original FITS fingerprint differs from verified PR6 run")
            # Lazy import: prefit replay works without astropy or any FITS.
            from gradient_median import gradient_median
            start=perf_counter()
            image,_=gradient_median(str(args.input))
            preprocessing_seconds=perf_counter()-start
            require(list(image.shape)==run["image_shape"],"Preprocessed image shape differs")
            saved_attempts=read_csv(args.detections/"fit_diagnostics.csv")
        args.output.mkdir(parents=True,exist_ok=False)
    except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
        parser.exit(1,f"Selection benchmark validation failed: {exc}\n")

    summary,sweep,matches,bins,null_rows,chance,timings,fit_quality=[],[],[],[],[],[],[],[]
    source_sets={}
    control_verified=False
    for strategy in STRATEGIES:
        out=args.output/strategy
        out.mkdir()
        start=perf_counter()
        seeds=select_candidates(gabor,fft,selection_radius,method,strategy)
        selection_seconds=perf_counter()-start
        write_table(out/"selected.csv",seeds,SEED_FIELDS)
        stages={"selected":seeds}
        fit_seconds=dedup_seconds=None
        if image is not None:
            fitted,final,attempts,fit_seconds,dedup_seconds=fit_selection(image,seeds,budget)
            stages.update(fitted=fitted,final=final)
            write_table(out/"fitted.csv",fitted,("candidate_index",*FIT_FIELDS))
            write_table(out/"final.csv",final,("candidate_index",*FIT_FIELDS))
            write_table(out/"fit_diagnostics.csv",
                        [{k:a.get(k) for k in ATTEMPT_FIELDS} for a in attempts],ATTEMPT_FIELDS)
            if strategy=="intersection":
                try:
                    check_control_fits(stages,saved,attempts,saved_attempts)
                except ValueError as exc:
                    parser.exit(1,f"{exc}. Inspect saved intersection outputs; other arms not run.\n")
                control_verified=True
            statuses=Counter(a["status"] for a in attempts)
            fit_quality.append(dict(strategy=strategy,attempts=len(attempts),
                converged=len(fitted),failed=len(attempts)-len(fitted),
                final=len(final),nonfinite_covariances=sum(a.get("covariance_finite") is False for a in attempts),
                max_successful_nfev=max((a["nfev"] for a in attempts
                                         if a["status"]=="converged"),default=None),
                statuses=json.dumps(dict(statuses),sort_keys=True)))
        timings.append(dict(strategy=strategy,fft_seeds=sum(a["origin"]=="fft" for a in seeds),
            gabor_seeds=sum(a["origin"]=="gabor" for a in seeds),seeds=len(seeds),
            selection_seconds=selection_seconds,fitting_seconds=fit_seconds,
            deduplication_seconds=dedup_seconds,
            selection_fit_dedup_seconds=selection_seconds+fit_seconds+dedup_seconds
            if fit_seconds is not None else None))
        for stage,rows in stages.items():
            stat,sw,mt,mb,nr,cs,assoc=evaluate_catalog(
                strategy,stage,rows,g,ids,v,eligible,bright,meta,w,h,m,r,radii,shifts)
            summary.append(stat);sweep.extend(sw);matches.extend(mt);bins.extend(mb)
            null_rows.extend(nr);chance.append(cs);source_sets[strategy,stage]=assoc
            if strategy=="intersection":
                original="matched" if stage=="selected" else stage
                _,old_indices,old_pairs,_,_=baseline[original]
                expected={(int(old_indices[i]),ids[j]) for i,j in old_pairs}
                actual={(row["catalog_index"],row["source_id"]) for row in mt}
                require(actual==expected,
                        f"Control {stage} detection-index/source-ID pairs differ from PR6")
            print(f"{strategy:17s} {stage:8s} {len(rows):5d} rows; "
                  f"{stat['matched']:5d} associations; {stat['matched_bright']:5d}/{stat['bright_catalog']} bright",
                  flush=True)

    write_table(args.output/"stage_summary.csv",summary)
    write_table(args.output/"radius_sweep.csv",sweep)
    write_table(args.output/"associations.csv",matches,MATCH_FIELDS)
    if bins:
        write_table(args.output/"magnitude_recovery.csv",bins)
    write_table(args.output/"chance_controls.csv",null_rows)
    write_table(args.output/"chance_summary.csv",chance)
    write_table(args.output/"timings.csv",timings)
    if fit_quality:
        write_table(args.output/"fit_quality.csv",fit_quality)
    stage_names=("selected",) if image is None else ("selected","fitted","final")
    transitions=[]
    for strategy in STRATEGIES:
        for stage in stage_names:
            for row in identity_changes(source_sets["intersection",stage],
                                        source_sets[strategy,stage],bright):
                transitions.append(dict(comparison="strategy_vs_intersection",strategy=strategy,
                                        from_stage=stage,to_stage=stage,**row))
        for a,b in zip(stage_names,stage_names[1:]):
            for row in identity_changes(source_sets[strategy,a],source_sets[strategy,b],bright):
                transitions.append(dict(comparison="within_strategy",strategy=strategy,
                                        from_stage=a,to_stage=b,**row))
    write_table(args.output/"source_transitions.csv",transitions)
    write_table(args.output/"source_recovery.csv",[
        dict(source_id=s,v_est=float(v[j]) if eligible[j] else "",bright=bool(bright[j]),
             **{f"{arm}_{stage}":j in source_sets[arm,stage]
                for arm in STRATEGIES for stage in stage_names})
        for j,s in enumerate(ids)])
    paths=[args.detections/"run.json",args.gaia/"expected_stars.json",
           args.gaia/"gaia_footprint.csv",args.limits,args.calibration/"calibration.json",
           args.calibration/"jc_v_calibration_stars.csv",args.crossmatch/"crossmatch.json"]
    paths += [args.detections/(s+".csv") for s in saved]
    paths += [args.crossmatch/s/"matches.csv" for s in saved]
    if args.input is not None:
        paths += [args.input,args.detections/"fit_diagnostics.csv"]
    report=dict(mode="prefit_only" if image is None else "full_refit",
        image_sha256=run["image_sha256"],image_shape=[h,w],common_margin_px=m,
        fit_max_nfev=budget,selection_radius_px=selection_radius,
        evaluation_radius_px=r,evaluation_radii_px=radii,matching_method=method,
        gaia_sources=len(ids),bright_sources=int(bright.sum()),strategies=list(STRATEGIES),
        control_seed_order_verified=True,control_full_fit_verified=control_verified,
        control_reference_pairs_verified=True,
        shared_preprocessing_seconds=preprocessing_seconds,original_detector_config=config,
        versions=dict(numpy=np.__version__,scipy=scipy.__version__),
        input_sha256={str(p):image_sha256(p) for p in paths},
        limitations=["Saved candidate catalogs; no threshold, WCS or detector-default changes.",
                     "Union retains duplicate seeds intentionally; stable amplitude ties follow FFT-first seed order.",
                     "Timing excludes original candidate generation, I/O and evaluation; preprocessing measured separately.",
                     "Gaia association and eligible bright-source recovery are proxies, not ground truth.",
                     "Magnitude-bound and radius sensitivities are conditional on the existing field/catalog; displaced controls are not a calibrated false-positive rate.",
                     "One already-inspected field is exploratory, not an independent validation field."])
    (args.output/"selection_benchmark.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(f"Saved {report['mode']} diagnostic tables to {args.output}")


if __name__=="__main__":
    main()
