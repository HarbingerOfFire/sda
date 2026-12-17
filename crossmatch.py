"""Compare saved SDA detections against a count-verified Gaia footprint.

One-to-one associations are proxies, not ground-truth detection completeness
or purity. All coordinates use the same zero-based FITS pixel frame.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from photometry import image_sha256, positive


STAGES = ("gabor", "fft", "matched", "fitted", "final")
DEFAULT_RADII = (0.5, 1.0, 1.5, 2.0, 3.0)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def points(rows, x="x", y="y"):
    return np.asarray([[float(row[x]), float(row[y])] for row in rows],
                      dtype=float).reshape(-1, 2)


def inside(points_xy, width, height, margin):
    x, y = points_xy.T
    return (np.isfinite(x) & np.isfinite(y) &
            (x >= margin) & (x < width - margin) &
            (y >= margin) & (y < height - margin))


def one_to_one(detections, reference, radius):
    """Maximum-cardinality, then minimum-total-distance radius association.

    Sparse graph contains only allowed pairs plus one unique unmatched dummy
    per detection. The dummy penalty exceeds all possible real-edge costs,
    so losing a valid pair cannot be offset by shorter remaining pairs.
    Equal-cost ties are not a claim of unique physical association.
    """
    radius = positive(radius, "matching radius")
    d = np.asarray(detections, dtype=float).reshape(-1, 2)
    g = np.asarray(reference, dtype=float).reshape(-1, 2)
    if not np.isfinite(d).all() or not np.isfinite(g).all():
        raise ValueError("matching inputs must have finite coordinates")
    n, m = len(d), len(g)
    d_degree, g_degree = np.zeros(n, dtype=int), np.zeros(m, dtype=int)
    if not n or not m:
        return [], d_degree, g_degree

    # Chebyshev preselection with an outward-rounded boundary; exact
    # Euclidean test preserves inclusive radius semantics.
    neighbors = cKDTree(g).query_ball_point(d, np.nextafter(radius, np.inf), p=np.inf)
    di, gi, costs = [], [], []
    for i, candidates in enumerate(neighbors):
        if not candidates:
            continue
        j = np.asarray(sorted(candidates), dtype=int)
        diff = d[i] - g[j]
        dist = np.hypot(diff[:, 0], diff[:, 1])
        keep = dist <= radius
        j, dist = j[keep], dist[keep]
        di.extend([i] * len(j))
        gi.extend(j.tolist())
        costs.extend((dist + 1.0).tolist())  # sparse graph requires nonzero weights
        d_degree[i] = len(j)
        g_degree[j] += 1

    # A private dummy column permits each detection to remain unmatched.
    penalty = (n + 1) * (radius + 1.0) + 1.0
    graph = coo_matrix((costs + [penalty] * n,
                        (di + list(range(n)), gi + list(range(m, m + n)))),
                       shape=(n, m + n)).tocsr()
    ix, jx = min_weight_full_bipartite_matching(graph)
    pairs = [(int(i), int(j)) for i, j in zip(ix, jx) if j < m]
    return sorted(pairs), d_degree, g_degree


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def extent_and_provenance(run, gaia, limits, allow_legacy):
    if gaia.get("query_count_verified") is not True or gaia["query_expected"] != gaia["query_returned"]:
        raise ValueError("Gaia query is not count-verified")
    if (gaia.get("gaia_release") != "DR3" or
            gaia["query_g_ceiling_mag"] < gaia["fainter_limit"]):
        raise ValueError("Gaia release or query depth is incompatible")
    if gaia["image_sha256"] != limits["image_sha256"]:
        raise ValueError("Gaia and limiting-magnitude FITS fingerprints differ")
    mag = limits["selected"]["limiting_magnitude"]
    error = limits["selected"]["conditional_uncertainty_mag"]
    if (not np.allclose([gaia["central_limit"], gaia["brighter_limit"], gaia["fainter_limit"]],
                        [mag, mag-error, mag+error], rtol=0, atol=1e-9) or
            gaia["snr"] != limits["selected"]["snr"]):
        raise ValueError("Gaia count and limiting-magnitude settings differ")
    if run.get("image_sha256"):
        if run["image_sha256"] != gaia["image_sha256"]:
            raise ValueError("Detection and Gaia FITS fingerprints differ")
        if run.get("image_shape") != limits["image_shape"]:
            raise ValueError("Detection and Gaia image geometry differ")
        provenance = "verified_same_fits_fingerprint"
    else:
        if not allow_legacy:
            raise ValueError("Historical detection catalogs have no FITS fingerprint; "
                             "supply --allow-legacy-detections only for known same-image runs")
        normalize = lambda s: str(s).replace("\\", "/")
        if normalize(run["config"]["input"]) != normalize(limits["image_path"]):
            raise ValueError("Legacy detection and limiting-magnitude image paths differ")
        provenance = "legacy_same_path_assumed"
    height, width = limits["image_shape"]
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    return width, height, provenance


def gaia_arrays(rows, meta, width, height):
    if len(rows) != meta["footprint_sources_with_g"]:
        raise ValueError("Gaia CSV row count differs from its metadata")
    ids = [r["source_id"] for r in rows]
    if any(not s.isdigit() for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("Gaia source IDs must be unique integer strings")
    xy = points(rows, "x_pix", "y_pix")
    if not inside(xy, width, height, meta["edge_margin_pixels"]).all():
        raise ValueError("Gaia rows extend beyond their recorded footprint")
    eligible = np.array([r["eligible_color"] == "True" for r in rows], dtype=bool)
    v = np.array([float(r["V_est"]) if r["V_est"] else np.nan for r in rows])
    if not np.array_equal(eligible, np.isfinite(v)):
        raise ValueError("Gaia eligibility and finite V values disagree")
    if int(eligible.sum()) != meta["eligible_sources"]:
        raise ValueError("Gaia eligible count differs from metadata")
    for key in ("brighter", "central", "fainter"):
        if int(np.count_nonzero(eligible & (v <= meta[key + "_limit"]))) != meta["count_" + key]:
            raise ValueError(f"Gaia {key} magnitude count differs from metadata")
    flags = np.array([r["brighter_than_limit"] == "True" for r in rows], dtype=bool)
    if not np.array_equal(flags, eligible & (v <= meta["central_limit"])):
        raise ValueError("Gaia magnitude flags disagree with the central limit")
    return xy, v, eligible


def summarize(d, g, v, eligible, gaia_limits, pairs, d_degree, g_degree):
    n, m = len(d), len(g)
    assoc = np.zeros(m, dtype=bool)
    if pairs:
        a, b = np.asarray(pairs, dtype=int).T
        assoc[b] = True
        delta = d[a] - g[b]
        sep = np.hypot(delta[:, 0], delta[:, 1])
        median, p90, p95, maximum = np.percentile(sep, [50, 90, 95, 100])
        dx, dy = np.median(delta, axis=0)
    else:
        median = p90 = p95 = maximum = dx = dy = None
    central = eligible & (v <= gaia_limits["central_limit"])
    assoc_central = int(np.count_nonzero(assoc & central))
    eligible_associated = int(np.count_nonzero(assoc & eligible))
    result = dict(detections=n, catalog_within_footprint=m,
                  bright_catalog=int(central.sum()), matched=len(pairs),
                  matched_bright=assoc_central,
                  matched_fainter_eligible=eligible_associated-assoc_central,
                  matched_ineligible=len(pairs)-eligible_associated,
                  unmatched_detections=n-len(pairs),
                  association_fraction=fraction(len(pairs), n),
                  bright_catalog_recovery=fraction(assoc_central, int(central.sum())),
                  detections_with_multiple_neighbors=int(np.count_nonzero(np.asarray(d_degree) > 1)),
                  gaia_with_multiple_neighbors=int(np.count_nonzero(np.asarray(g_degree) > 1)),
                  median_separation_px=median, p90_separation_px=p90,
                  p95_separation_px=p95, max_separation_px=maximum,
                  median_dx_px=dx, median_dy_px=dy)
    for key in ("brighter", "fainter"):
        mask = eligible & (v <= gaia_limits[key + "_limit"])
        recovered = int(np.count_nonzero(assoc & mask))
        result[key + "_catalog"] = int(mask.sum())
        result[key + "_recovered"] = recovered
        result[key + "_recovery"] = fraction(recovered, int(mask.sum()))
    return result, assoc


def magnitude_bins(v, eligible, assoc, limit):
    """Unit-magnitude bins restricted to the central bright reference subset."""
    bright = eligible & (v <= limit)
    if not np.any(bright):
        return []
    lo = np.floor(np.min(v[bright]))
    if lo == limit:
        lo -= 1
    edges = np.append(np.arange(lo, limit, 1.0), limit)
    rows = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        mask = bright & (v >= a) & ((v <= b) if i == len(edges)-2 else (v < b))
        denominator = int(mask.sum())
        numerator = int(np.count_nonzero(mask & assoc))
        rows.append(dict(v_min=float(a), v_max=float(b), upper_inclusive=i == len(edges)-2,
                         eligible_bright_sources=denominator, recovered=numerator,
                         recovery_fraction=fraction(numerator, denominator)))
    return rows


def export_stage(directory, stage, d_rows, g_rows, d, g, pairs,
                 d_degree, g_degree, assoc, v, eligible, meta):
    output = directory / stage
    output.mkdir()
    di, gi = {i for i, _ in pairs}, {j for _, j in pairs}
    def match_row(i, j):
        dx, dy = d[i] - g[j]
        return dict(detection_index=d_rows[i]["detection_index"],
                    source_id=g_rows[j]["source_id"], detection_x=d[i,0], detection_y=d[i,1],
                    gaia_x=g[j,0], gaia_y=g[j,1], dx_px=dx, dy_px=dy,
                    separation_px=np.hypot(dx,dy),
                    v_est=v[j] if eligible[j] else "",
                    eligible_color=bool(eligible[j]),
                    brighter_than_limit=bool(eligible[j] and v[j] <= meta["central_limit"]),
                    detection_neighbor_count=int(d_degree[i]),
                    gaia_neighbor_count=int(g_degree[j]))
    fields = ("detection_index","source_id","detection_x","detection_y","gaia_x","gaia_y",
              "dx_px","dy_px","separation_px","v_est","eligible_color","brighter_than_limit",
              "detection_neighbor_count","gaia_neighbor_count")
    write_csv(output / "matches.csv", fields, (match_row(i,j) for i,j in pairs))
    write_csv(output / "unmatched_detections.csv",
              ("detection_index","x","y","neighbor_count"),
              (dict(detection_index=r["detection_index"], x=r["x"], y=r["y"],
                    neighbor_count=int(d_degree[i]))
               for i,r in enumerate(d_rows) if i not in di))
    write_csv(output / "unmatched_gaia.csv",
              ("source_id","x_pix","y_pix","v_est","eligible_color","brighter_than_limit","neighbor_count"),
              (dict(source_id=r["source_id"], x_pix=r["x_pix"], y_pix=r["y_pix"],
                    v_est=r["V_est"], eligible_color=r["eligible_color"],
                    brighter_than_limit=r["brighter_than_limit"],
                    neighbor_count=int(g_degree[j])) for j,r in enumerate(g_rows) if j not in gi))
    bins = magnitude_bins(v, eligible, assoc, meta["central_limit"])
    write_csv(output / "recovery_by_magnitude.csv",
              ("v_min","v_max","upper_inclusive","eligible_bright_sources","recovered","recovery_fraction"), bins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", required=True, type=Path)
    parser.add_argument("--gaia", required=True, type=Path)
    parser.add_argument("--limits", required=True, type=Path)
    parser.add_argument("--radius", type=float, default=2.0, help="Primary matching radius in pixels")
    parser.add_argument("--radii", type=float, nargs="+", default=DEFAULT_RADII)
    parser.add_argument("--edge-margin", type=int, help="Optional larger common footprint margin")
    parser.add_argument("--allow-legacy-detections", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        radius = positive(args.radius, "primary radius")
        radii = sorted(set([radius] + [positive(x, "sweep radius") for x in args.radii]))
        run = json.loads((args.detections / "run.json").read_text())
        meta = json.loads((args.gaia / "expected_stars.json").read_text())
        limits = json.loads(args.limits.read_text())
        width, height, provenance = extent_and_provenance(run, meta, limits, args.allow_legacy_detections)
        minimum = max(run["config"]["edge_margin"], meta["edge_margin_pixels"])
        margin = minimum if args.edge_margin is None else args.edge_margin
        if margin < minimum or 2 * margin >= min(width, height):
            raise ValueError("Common edge margin must cover the input margins without excluding entire image")
        original_gaia = read_csv(args.gaia / "gaia_footprint.csv")
        g_xy, g_v, g_eligible = gaia_arrays(original_gaia, meta, width, height)
        valid = inside(g_xy, width, height, margin)
        g = g_xy[valid]
        v, eligible = g_v[valid], g_eligible[valid]
        g_rows = [row for row, keep in zip(original_gaia, valid) if keep]
        stages = {}
        for stage in STAGES:
            rows = read_csv(args.detections / (stage + ".csv"))
            if len(rows) != run["counts"][stage]:
                raise ValueError(f"{stage}.csv row count differs from run.json")
            for i, row in enumerate(rows):
                row["detection_index"] = i
            xy = points(rows)
            keep = inside(xy, width, height, margin)
            stages[stage] = ([row for row, flag in zip(rows, keep) if flag], xy[keep], len(rows))
        args.output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Crossmatch validation failed: {exc}\n")

    print(f"Image provenance: {provenance}")
    if provenance == "legacy_same_path_assumed":
        print("WARNING: historical detection FITS identity is assumed, not verified")
    print(f"Common margin: {margin} px; Gaia association pool: {len(g)}; "
          f"bright reference subset: {np.count_nonzero(eligible & (v <= meta['central_limit']))}")
    sweep, selected = [], []
    for stage, (d_rows, d, original_count) in stages.items():
        for r in radii:
            pairs, d_degree, g_degree = one_to_one(d, g, r)
            stats, assoc = summarize(d, g, v, eligible, meta, pairs, d_degree, g_degree)
            stats = dict(stage=stage, radius_px=r, input_detections=original_count,
                         excluded_detections=original_count-len(d), **stats)
            sweep.append(stats)
            if r == radius:
                selected.append(stats)
                export_stage(args.output, stage, d_rows, g_rows, d, g, pairs,
                             d_degree, g_degree, assoc, v, eligible, meta)
        stats = selected[-1]
        print(f"{stage:8} {stats['detections']:5} detections; {stats['matched']:5} Gaia associations; "
              f"{stats['matched_bright']:5}/{stats['bright_catalog']} bright catalog recovered")
    write_csv(args.output / "radius_sweep.csv", list(sweep[0]), sweep)
    write_csv(args.output / "stage_summary.csv", list(selected[0]), selected)
    summary = dict(detections_directory=str(args.detections), gaia_directory=str(args.gaia),
                   limits_path=str(args.limits), image_sha256=meta["image_sha256"],
                   detection_image_provenance=provenance, image_shape=[height,width],
                   gaia_catalog_sha256=image_sha256(args.gaia / "gaia_footprint.csv"),
                   detection_run_sha256=image_sha256(args.detections / "run.json"),
                   detection_catalog_sha256={stage:image_sha256(args.detections/(stage+".csv")) for stage in STAGES},
                   common_edge_margin_pixels=margin, primary_radius_pixels=radius,
                   radius_sweep_pixels=radii, match_strategy="max_cardinality_minimum_total_distance",
                   magnitude_limit=meta["central_limit"], faint_limit=meta["fainter_limit"],
                   bright_limit=meta["brighter_limit"], stage_summary=selected,
                   limitations=["one-to-one catalog associations are not ground-truth purity or completeness",
                                "Gaia query limited by G magnitude and catalog incompleteness; proper motions not propagated",
                                "blends, saturation, false associations, astrometric systematics and source confusion unmodeled",
                                "magnitude sensitivity includes only uncertainty components recorded in limits.json"])
    (args.output / "crossmatch.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Saved {args.output / 'stage_summary.csv'} and radius_sweep.csv")


if __name__ == "__main__":
    main()
