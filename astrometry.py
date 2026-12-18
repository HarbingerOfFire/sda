"""Offline PR #7 audit: fixed-pair centroid residuals, held-out translations,
displaced-catalog controls and Gaia-ID recovery transitions.

This is a diagnostic, not a WCS solution or change to the detector.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from crossmatch import (STAGES, extent_and_provenance, gaia_arrays, inside,
                        one_to_one, points, read_csv, write_csv, fraction)
from photometry import image_sha256, positive


def load_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_inputs(detections, gaia, limits_path, calibration, crossmatch):
    run_path = detections / "run.json"
    g_path = gaia / "gaia_footprint.csv"
    c_path = calibration / "jc_v_calibration_stars.csv"
    run = load_json(run_path)
    meta = load_json(gaia / "expected_stars.json")
    limits = load_json(limits_path)
    cal = load_json(calibration / "calibration.json")
    cross = load_json(crossmatch / "crossmatch.json")
    width, height, provenance = extent_and_provenance(run, meta, limits, False)
    require(cross["detection_image_provenance"] == provenance
            and cross["image_sha256"] == cal["image_sha256"] == run["image_sha256"]
            and cross["image_shape"] == cal["image_shape"] == run["image_shape"],
            "Crossmatch/calibration FITS provenance or shape differs")
    require(image_sha256(c_path) == cal["calibration_csv_sha256"],
            "Calibration CSV fingerprint differs")
    require(image_sha256(g_path) == cross["gaia_catalog_sha256"]
            and image_sha256(run_path) == cross["detection_run_sha256"],
            "Crossmatch input catalog or run fingerprint differs")
    require(cross["match_strategy"] == "max_cardinality_minimum_total_distance",
            "Unknown crossmatch assignment strategy")
    require([cross["bright_limit"], cross["magnitude_limit"], cross["faint_limit"]]
            == [meta["brighter_limit"], meta["central_limit"], meta["fainter_limit"]],
            "Crossmatch magnitude settings differ")
    margin = cross["common_edge_margin_pixels"]
    require(isinstance(margin, int) and
            max(run["config"]["edge_margin"], meta["edge_margin_pixels"]) <= margin
            and 2 * margin < min(width, height), "Invalid common margin")
    radius = positive(cross["primary_radius_pixels"], "matching radius")
    g_rows = read_csv(g_path)
    g, v, eligible = gaia_arrays(g_rows, meta, width, height)
    keep = inside(g, width, height, margin)
    g_rows = [r for r, k in zip(g_rows, keep) if k]
    g, v, eligible = g[keep], v[keep], eligible[keep]
    ids = [r["source_id"] for r in g_rows]
    index = {s: j for j, s in enumerate(ids)}
    bright = eligible & (v <= meta["central_limit"])

    # Calibration positions are raw-image DAO centroids, not Gaia positions.
    rows = read_csv(c_path)
    cal_ids = [r["source_id"] for r in rows]
    require(len(rows) == cal["calibration_stars"] and
            len(set(cal_ids)) == len(cal_ids) and all(s.isdigit() for s in cal_ids),
            "Calibration count or unique integer source IDs invalid")
    xy = points(rows, "x_pixel", "y_pixel")
    require(inside(xy, width, height, 0).all(), "Invalid raw calibration positions")
    raw = {index[s]: p for s, p in zip(cal_ids, xy)
           if s in index and inside(p.reshape(1, 2), width, height, margin)[0]}
    stages = {}
    for stage in STAGES:
        path = detections / (stage + ".csv")
        require(image_sha256(path) == cross["detection_catalog_sha256"][stage],
                f"{stage} input fingerprint differs")
        rows = read_csv(path)
        require(len(rows) == run["counts"][stage], f"{stage} input count differs")
        xy = points(rows)
        keep = inside(xy, width, height, margin)
        d, original_indices = xy[keep], np.flatnonzero(keep)
        pairs, dd, gd = one_to_one(d, g, radius)
        saved = read_csv(crossmatch / stage / "matches.csv")
        saved_ids = {(int(r["detection_index"]), r["source_id"]) for r in saved}
        actual_ids = {(int(original_indices[i]), ids[j]) for i, j in pairs}
        require(len(saved_ids) == len(saved) and saved_ids == actual_ids,
                f"{stage} saved/recomputed associations differ; regenerate PR #6 crossmatch")
        stages[stage] = (d, original_indices, pairs, dd, gd)
    return (width, height, margin, radius, ids, g, v, eligible, bright, raw,
            stages, len(cal_ids))


def split_anchors(raw, ids, seed):
    """Split by stable source ID, once for all stages, before looking at residuals."""
    ordered = sorted(raw, key=lambda j: ids[j])
    shuffled = np.random.default_rng(seed).permutation(ordered)
    half = len(shuffled) // 2
    return set(shuffled[:half]), set(shuffled[half:])


def residual_stats(delta):
    delta = np.asarray(delta, dtype=float).reshape(-1, 2)
    if len(delta) == 0:
        return dict(n=0, dx=None, dy=None, median_sep=None, p90_sep=None)
    dx, dy = np.median(delta, axis=0)
    sep = np.linalg.norm(delta, axis=1)
    return dict(n=len(delta), dx=float(dx), dy=float(dy),
                median_sep=float(np.median(sep)), p90_sep=float(np.percentile(sep, 90)))


def bootstrap_median(values, repeats, seed):
    """Paired row resampling; componentwise conditional 95% intervals."""
    x = np.asarray(values, dtype=float)
    require(len(x) > 0 and repeats >= 1, "Bootstrap requires data and positive repeats")
    rng = np.random.default_rng(seed)
    # Chunk the draws so memory stays bounded for large calibration sets.
    draws = []
    for start in range(0, repeats, 128):
        ix = rng.integers(0, len(x), size=(min(128, repeats-start), len(x)))
        draws.append(np.median(x[ix], axis=1))
    return np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)


def bootstrap_improvement(train, test, repeats, seed):
    """Resample both independent source subsets and refit the median translation."""
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, repeats, 128):
        size = min(128, repeats-start)
        a = train[rng.integers(0,len(train),size=(size,len(train)))]
        b = test[rng.integers(0,len(test),size=(size,len(test)))]
        bias = np.median(a,axis=1)
        improvement = np.linalg.norm(b,axis=2)-np.linalg.norm(b-bias[:,None,:],axis=2)
        draws.append(np.median(improvement,axis=1))
    return np.percentile(np.concatenate(draws),[2.5,97.5])


def offset_validation(train_delta, test_delta, repeats, seed, min_each=10):
    train_delta = np.asarray(train_delta, dtype=float).reshape(-1, 2)
    test_delta = np.asarray(test_delta, dtype=float).reshape(-1, 2)
    result = dict(n_train=len(train_delta), n_test=len(test_delta),
                  translation_dx=None, translation_dy=None,
                  train_bias_dx_ci_low=None, train_bias_dx_ci_high=None,
                  train_bias_dy_ci_low=None, train_bias_dy_ci_high=None,
                  test_median_before=None, test_median_after=None,
                  test_p90_before=None, test_p90_after=None,
                  test_paired_improvement_median=None,
                  test_improvement_ci_low=None, test_improvement_ci_high=None)
    if min(len(train_delta), len(test_delta)) < min_each:
        return result, None
    bias = np.median(train_delta, axis=0)
    ci = bootstrap_median(train_delta, repeats, seed)
    before, after = np.linalg.norm(test_delta, axis=1), np.linalg.norm(test_delta-bias, axis=1)
    improvement = before-after
    ic = bootstrap_improvement(train_delta,test_delta,repeats,seed+1)
    result.update(translation_dx=float(-bias[0]), translation_dy=float(-bias[1]),
                  train_bias_dx_ci_low=float(ci[0,0]), train_bias_dx_ci_high=float(ci[1,0]),
                  train_bias_dy_ci_low=float(ci[0,1]), train_bias_dy_ci_high=float(ci[1,1]),
                  test_median_before=float(np.median(before)),
                  test_median_after=float(np.median(after)),
                  test_p90_before=float(np.percentile(before, 90)),
                  test_p90_after=float(np.percentile(after, 90)),
                  test_paired_improvement_median=float(np.median(improvement)),
                  test_improvement_ci_low=float(ic[0]), test_improvement_ci_high=float(ic[1]))
    return result, -bias


def translate_reference(g, dx, dy, width, height, margin):
    """Toroidal displaced null: preserve positions' density and catalog size."""
    lo = np.array([margin, margin])
    extent = np.array([width-2*margin, height-2*margin])
    return lo + (g - lo + [dx, dy]) % extent


def controls(radius, width, height, margin):
    """Fixed 8 directions at 10 and 20 radii; far from the matching radius."""
    require(20*radius < min(width-2*margin, height-2*margin)/2,
            "Image too small for the displaced controls at this radius")
    for scale in (10, 20):
        for angle in range(0, 360, 45):
            rad = np.deg2rad(angle)
            yield scale, angle, scale*radius*np.cos(rad), scale*radius*np.sin(rad)


def recovered(pairs):
    return {j for _, j in pairs}


def recovery_stats(pairs, n, bright):
    matched = recovered(pairs)
    n_bright = sum(bool(bright[j]) for j in matched)
    return dict(associations=len(matched), association_fraction=fraction(len(matched), n),
                bright_recovered=n_bright, bright_recovery=fraction(n_bright, int(bright.sum())))


def transitions(stage_sets, bright):
    pairs = (("gabor","matched"), ("fft","matched"), ("matched","fitted"),
             ("fitted","final"), ("fft","final"))
    for a,b in pairs:
        for subset in ("all", "bright"):
            mask = set(np.flatnonzero(bright)) if subset == "bright" else None
            x, y = stage_sets[a], stage_sets[b]
            if mask is not None:
                x, y = x & mask, y & mask
            yield dict(from_stage=a,to_stage=b,subset=subset,
                       from_recovered=len(x),to_recovered=len(y),
                       retained=len(x&y),lost=len(x-y),gained=len(y-x))


def rematch_translation(d, g, bright, raw_test_ids, translation, radius, width, height, margin):
    shifted = d + translation
    keep = inside(d, width, height, margin) & inside(shifted, width, height, margin)
    before = one_to_one(d[keep], g, radius)[0]
    after = one_to_one(shifted[keep], g, radius)[0]
    b, a = recovered(before), recovered(after)
    return dict(common_detections=int(keep.sum()), excluded_detections=int((~keep).sum()),
                bright_denominator=int(bright.sum()),
                before_associations=len(b), after_associations=len(a),
                before_bright=sum(bool(bright[j]) for j in b),
                after_bright=sum(bool(bright[j]) for j in a),
                retained=len(a&b),lost=len(b-a),gained=len(a-b),
                test_standards=len(raw_test_ids),
                test_recovered_before=len(b&raw_test_ids),
                test_recovered_after=len(a&raw_test_ids))


def write_table(path, rows):
    require(bool(rows), f"No rows for {path.name}")
    write_csv(path, list(rows[0]), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("detections", "gaia", "limits", "calibration", "crossmatch", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=851)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    args = parser.parse_args()
    try:
        require(args.seed >= 0 and args.bootstrap_repeats >= 200,
                "Use a nonnegative seed and at least 200 bootstrap repeats")
        w,h,m,r,ids,g,v,eligible,bright,raw,stages,n_cal = validate_inputs(
            args.detections,args.gaia,args.limits,args.calibration,args.crossmatch)
        shifts = list(controls(r,w,h,m))
        require(bool(raw), "No calibration source IDs in common Gaia footprint")
        train,test = split_anchors(raw,ids,args.seed)
        args.output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Astrometry validation failed: {exc}\n")

    stage_sets = {s: recovered(stages[s][2]) for s in STAGES}
    source_rows = [dict(source_id=s,x_pix=g[j,0],y_pix=g[j,1],
                        v_est=v[j] if eligible[j] else "",bright=bool(bright[j]),
                        **{stage:j in stage_sets[stage] for stage in STAGES})
                   for j,s in enumerate(ids)]
    write_table(args.output/"source_recovery.csv", source_rows)
    write_table(args.output/"stage_transitions.csv", list(transitions(stage_sets,bright)))
    split = lambda j: "training" if j in train else "heldout"
    anchors = []
    raw_residual = np.array([raw[j]-g[j] for j in sorted(raw)])
    summaries = [dict(stage="raw_DAO",comparison="raw_minus_gaia",
                      **residual_stats(raw_residual))]
    for j in sorted(raw):
        anchors.append(dict(stage="raw_DAO",source_id=ids[j],split=split(j),
            detection_index="",unambiguous="",gaia_x=g[j,0],gaia_y=g[j,1],
            raw_x=raw[j][0],raw_y=raw[j][1],detection_x=raw[j][0],detection_y=raw[j][1],
            v_est=v[j] if eligible[j] else "",
            dx_gaia=raw[j][0]-g[j,0],dy_gaia=raw[j][1]-g[j,1],dx_raw=0.,dy_raw=0.))
    raw_result, _ = offset_validation(
        [raw[j]-g[j] for j in sorted(train)],
        [raw[j]-g[j] for j in sorted(test)],
        args.bootstrap_repeats,args.seed)
    validation = [dict(stage="raw_DAO",shared_standards=len(raw),
                       unambiguous_standards="",**raw_result)]
    rematches, chance_rows, chance_summary = [], [], []
    for stage in STAGES:
        d,indices,pairs,dd,gd = stages[stage]
        shared = [(i,j) for i,j in pairs if j in raw]
        unambiguous = [(i,j) for i,j in shared if dd[i]==1 and gd[j]==1]
        for i,j in shared:
            anchors.append(dict(stage=stage,source_id=ids[j],split=split(j),
                detection_index=int(indices[i]),unambiguous=bool(dd[i]==1 and gd[j]==1),
                gaia_x=g[j,0],gaia_y=g[j,1],raw_x=raw[j][0],raw_y=raw[j][1],
                detection_x=d[i,0],detection_y=d[i,1],v_est=v[j] if eligible[j] else "",
                dx_gaia=d[i,0]-g[j,0],dy_gaia=d[i,1]-g[j,1],
                dx_raw=d[i,0]-raw[j][0],dy_raw=d[i,1]-raw[j][1]))
        for name,delta in (("stage_minus_gaia",[d[i]-g[j] for i,j in shared]),
                           ("stage_minus_raw",[d[i]-raw[j] for i,j in shared]),
                           ("raw_minus_gaia_same_sources",[raw[j]-g[j] for i,j in shared])):
            summaries.append(dict(stage=stage,comparison=name,**residual_stats(delta)))
        result, translation = offset_validation(
            [d[i]-g[j] for i,j in unambiguous if j in train],
            [d[i]-g[j] for i,j in unambiguous if j in test],
            args.bootstrap_repeats,args.seed)
        validation.append(dict(stage=stage,shared_standards=len(shared),
                               unambiguous_standards=len(unambiguous),**result))
        if translation is not None:
            rematches.append(dict(stage=stage,**rematch_translation(
                d,g,bright,test,translation,r,w,h,m)))
        baseline = recovery_stats(pairs,len(d),bright)
        null_counts, null_bright = [], []
        for scale,angle,dx,dy in shifts:
            null = one_to_one(d,translate_reference(g,dx,dy,w,h,m),r)[0]
            stats = recovery_stats(null,len(d),bright)
            chance_rows.append(dict(stage=stage,shift_radii=scale,angle_deg=angle,
                                    dx_px=dx,dy_px=dy,**stats))
            null_counts.append(stats["associations"])
            null_bright.append(stats["bright_recovered"])
        chance_summary.append(dict(stage=stage,detections=len(d),**baseline,
            null_repeats=len(shifts),null_associations_min=min(null_counts),
            null_associations_median=float(np.median(null_counts)),
            null_associations_max=max(null_counts),
            null_bright_min=min(null_bright),
            null_bright_median=float(np.median(null_bright)),null_bright_max=max(null_bright)))
        print(f"{stage:8s} anchors {len(shared):4d} ({len(unambiguous):4d} unambiguous); "
              f"observed {baseline['associations']:4d}, displaced median {np.median(null_counts):.1f}")
    write_table(args.output/"anchor_residuals.csv",anchors)
    spatial = []
    for stage in ("raw_DAO", *STAGES):
        for x_half in ("left", "right"):
            for y_half in ("lower", "upper"):
                subset = [a for a in anchors if a["stage"] == stage and
                          (a["gaia_x"] < w/2) == (x_half == "left") and
                          (a["gaia_y"] < h/2) == (y_half == "lower")]
                for ref in ("gaia", "raw"):
                    if stage == "raw_DAO" and ref == "raw":
                        continue
                    delta = [[a["dx_"+ref],a["dy_"+ref]] for a in subset]
                    spatial.append(dict(stage=stage,x_half=x_half,y_half=y_half,
                                        reference=ref,**residual_stats(delta)))
    write_table(args.output/"spatial_residuals.csv",spatial)
    write_table(args.output/"residual_summary.csv",summaries)
    write_table(args.output/"offset_validation.csv",validation)
    if rematches:
        write_table(args.output/"offset_rematch.csv",rematches)
    write_table(args.output/"chance_controls.csv",chance_rows)
    write_table(args.output/"chance_summary.csv",chance_summary)
    paths = [args.detections/"run.json",args.gaia/"expected_stars.json",
             args.gaia/"gaia_footprint.csv",args.limits,args.crossmatch/"crossmatch.json",
             args.calibration/"calibration.json",args.calibration/"jc_v_calibration_stars.csv"]
    paths += [args.detections/(s+".csv") for s in STAGES]
    paths += [args.crossmatch/s/"matches.csv" for s in STAGES]
    report = dict(image_sha256=load_json(args.detections/"run.json")["image_sha256"],
                  image_shape=[h,w],radius_px=r,common_margin_px=m,gaia_sources=len(ids),
                  bright_sources=int(bright.sum()),calibration_standards=n_cal,
                  common_standards=len(raw),training_standards=len(train),
                  heldout_standards=len(test),seed=args.seed,bootstrap_repeats=args.bootstrap_repeats,
                  input_sha256={str(p):image_sha256(p) for p in paths},
                  limitations=[
                      "Raw DAO centroids are quality-selected and previously Gaia-matched, not independent astrometric truth.",
                      "All anchor source IDs are split before fitting; SDA translations use only PR6 mutual-degree-one matches; raw DAO translation uses all common selected standards.",
                      "Fixed-pair heldout comparisons are conditional on existing matches; bootstrap resamples both subsets, refitting the translation, but omits spatially correlated WCS and epoch systematics.",
                      "Rematch is exploratory, uses all Gaia references with identical kept detection pools, and counts recovery of heldout standards separately.",
                      "Displaced controls use 16 fixed toroidal shifts; preserve counts but introduce seams and are not a calibrated false-positive rate.",
                      "Source-ID transitions compare independent stage assignments, not detector-candidate lineage.",
                      "No WCS, catalog, detector threshold or default matching-radius change."])
    (args.output/"astrometry.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(f"Saved diagnostic tables to {args.output}")


if __name__ == "__main__":
    main()
