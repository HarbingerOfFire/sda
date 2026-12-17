"""Count eligible Gaia DR3 catalog sources brighter than a calibrated limit.

This is a catalog population estimate, not a completeness or detection count.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from photometry import (COLOR_MIN, COLOR_MAX, catalog_count,
                        gaia_to_johnson_v, image_sha256)
from sig_lim import read_image


def footprint_query(wcs, width, height, max_sources):
    """Sample the perimeter, query an enclosing cone, then clip in pixel space."""
    import astropy.units as u

    x = np.linspace(0, width, 200)
    y = np.linspace(0, height, 200)
    px = np.concatenate((x, x, np.zeros_like(y), np.full_like(y, width)))
    py = np.concatenate((np.zeros_like(x), np.full_like(x, height), y, y))
    center = wcs.pixel_to_world((width - 1) / 2, (height - 1) / 2)
    perimeter = wcs.pixel_to_world(px, py)
    radius = np.max(center.separation(perimeter)) + 2 * u.arcmin
    if not np.isfinite(radius.deg):
        raise ValueError("Invalid WCS footprint")
    # Request one more than the accepted maximum to detect truncation before cuts.
    query = f"""SELECT TOP {max_sources + 1}
    source_id, ra, dec, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag
FROM gaiadr3.gaia_source
WHERE 1 = CONTAINS(POINT('ICRS', ra, dec),
    CIRCLE('ICRS', {center.icrs.ra.deg:.12f}, {center.icrs.dec.deg:.12f}, {radius.deg:.12f}))
AND phot_g_mean_mag IS NOT NULL
"""
    return query


def inside_image(x, y, width, height, margin):
    return (np.isfinite(x) & np.isfinite(y) & (x >= margin) & (x < width - margin)
            & (y >= margin) & (y < height - margin))


def eligible_v(g, bp, rp):
    """Use the same polynomial and color domain as zero_point.py."""
    g, bp, rp = [np.asarray(a, dtype=float) for a in (g, bp, rp)]
    color = bp - rp
    finite = np.isfinite(g) & np.isfinite(bp) & np.isfinite(rp)
    eligible = finite & (color >= COLOR_MIN) & (color <= COLOR_MAX)
    v = np.full(g.shape, np.nan)
    v[eligible] = gaia_to_johnson_v(g[eligible], color[eligible])
    return v, color, finite, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", default="diagnostics/limits/limits.json")
    parser.add_argument("--input", help="Same FITS as limits.json (defaults to its recorded path)")
    parser.add_argument("--edge-margin", type=int, default=0)
    parser.add_argument("--max-sources", type=int, default=50000)
    parser.add_argument("--output", default="diagnostics/expected_stars")
    args = parser.parse_args()
    if args.edge_margin < 0 or args.max_sources < 1:
        parser.error("edge margin must be nonnegative and max sources positive")

    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    import astropy.units as u
    from astroquery.gaia import Gaia

    limits = json.loads(Path(args.limits).read_text())
    path = args.input or limits["image_path"]
    if image_sha256(path) != limits["image_sha256"]:
        parser.error("FITS fingerprint differs from the limiting-magnitude image")
    image, header = read_image(path)
    height, width = image.shape
    if 2 * args.edge_margin >= min(width, height):
        parser.error("edge margin excludes the entire image")
    wcs = WCS(header).celestial
    if not wcs.has_celestial:
        parser.error("image needs celestial WCS")

    query = footprint_query(wcs, width, height, args.max_sources)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "query.adql").write_text(query)
    print("Querying Gaia DR3 (without a magnitude cutoff)...")
    job = Gaia.launch_job_async(query, dump_to_file=False)
    table = job.get_results()
    returned = len(table)
    if returned > args.max_sources:
        raise RuntimeError("Gaia query reached the safety limit before any cuts; increase --max-sources or split field")
    stars = table.to_pandas()
    if stars["source_id"].duplicated().any():
        raise RuntimeError("Duplicate Gaia source IDs in query")
    coords = SkyCoord(ra=stars["ra"].to_numpy(dtype=float) * u.deg,
                      dec=stars["dec"].to_numpy(dtype=float) * u.deg, frame="icrs")
    x, y = wcs.world_to_pixel(coords)
    inside = inside_image(x, y, width, height, args.edge_margin)
    stars = stars.loc[inside].copy()
    stars["x_pix"], stars["y_pix"] = x[inside], y[inside]
    v, color, finite, eligible = eligible_v(stars["phot_g_mean_mag"],
                                           stars["phot_bp_mean_mag"],
                                           stars["phot_rp_mean_mag"])
    stars["BP_RP"], stars["V_est"], stars["eligible_color"] = color, v, eligible
    selected = limits["selected"]
    mag, error = selected["limiting_magnitude"], selected["conditional_uncertainty_mag"]
    counts = catalog_count(v, mag, error)
    stars["brighter_than_limit"] = eligible & (v <= mag)
    stars.to_csv(output / "gaia_footprint.csv", index=False)
    summary = dict(image_path=str(path), image_sha256=limits["image_sha256"],
                   edge_margin_pixels=args.edge_margin, gaia_release="DR3",
                   gaia_job_id=str(getattr(job, "jobid", "")),
                   query_max_sources=args.max_sources, query_returned=returned,
                   footprint_sources_with_g=len(stars),
                   missing_or_nonfinite_g_bp_rp=int(np.count_nonzero(~finite)),
                   outside_calibration_color_domain=int(np.count_nonzero(finite & ~eligible)),
                   eligible_sources=int(np.count_nonzero(eligible)),
                   color_domain=[COLOR_MIN, COLOR_MAX], snr=selected["snr"],
                   conditional_uncertainty_mag=error, **counts,
                   limitations=["catalog only: missing Gaia sources/colors, transformation systematics, saturation and blending are not modeled",
                                "Gaia catalog coordinates not propagated to observation epoch",
                                "counts at shifted magnitude limits are sensitivity bounds, not confidence intervals or completeness",
                                "Gaia sources with no G magnitude were not queried"])
    (output / "expected_stars.json").write_text(json.dumps(summary, indent=2))
    print(f"Gaia rows returned: {returned}; inside pixel footprint with G: {len(stars)}")
    print(f"Eligible finite colors [{COLOR_MIN}, {COLOR_MAX}]: {summary['eligible_sources']}")
    print(f"Excluded missing/nonfinite photometry: {summary['missing_or_nonfinite_g_bp_rp']}")
    print(f"Excluded outside color range: {summary['outside_calibration_color_domain']}")
    print(f"V <= {mag:.4f}: {counts['count_central']} eligible sources")
    print(f"Conditional limit sensitivity: {counts['count_brighter']} to {counts['count_fainter']}")
    print("Not a prediction that all catalog sources are individually detectable.")
    print(f"Saved {output / 'expected_stars.json'} and gaia_footprint.csv")


if __name__ == "__main__":
    main()
