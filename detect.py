"""Run detection and export reproducible stage diagnostics."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import util
import gradient_median as gm
from psf_fit import DEFAULT_FIT_MAX_NFEV
from photometry import image_sha256
from detection_pipeline import (detect_gabor, detect_fft, match_candidates,
                                fit_candidates, deduplicate, exclude_boundary)

def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

def overlay(image, points, title, path, fitted=False):
    fig, ax = plt.subplots(figsize=(10, 10))
    vmin, vmax = np.percentile(image, [95, 99.7])
    ax.imshow(image, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    if fitted:
        for x, y, amp, sigx, sigy, beta, theta, offset in points:
            ax.plot(x, y, "r.", markersize=5)
            ax.add_patch(Circle((x,y), np.mean([sigx,sigy]), fill=False,
                                color="red", linewidth=1))
    else:
        ax.scatter([x for y,x in points], [y for y,x in points],
                   s=5, facecolors="none", edgecolors="red")
    ax.set(xlabel="X", ylabel="Y", title=title, aspect="equal")
    fig.savefig(path, dpi=150)
    return fig

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="ref/ref.fits")
    parser.add_argument("--output", default="diagnostics")
    parser.add_argument("--gabor-orientations", type=int, default=18)
    parser.add_argument("--gabor-threshold", type=float, default=0.5)
    parser.add_argument("--fft-threshold", type=float, default=3.0)
    parser.add_argument("--psf-fwhm", type=float, default=3.0)
    parser.add_argument("--psf-beta", type=float, default=3.0)
    parser.add_argument("--psf-size", type=int, default=15)
    parser.add_argument("--match-radius", type=float, default=2.0)
    parser.add_argument("--matching-method", choices=("kdtree", "brute-force"),
                        default="kdtree")
    parser.add_argument("--edge-margin", type=int, default=0)
    parser.add_argument("--fit-max-nfev", type=int, default=DEFAULT_FIT_MAX_NFEV,
                        help="Moffat solver evaluation budget per candidate (default: %(default)s)")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.fit_max_nfev < 1:
        parser.error("--fit-max-nfev must be a positive integer")
    if (args.edge_margin < 0 or args.gabor_orientations < 1
        or args.psf_size < 3 or args.psf_size % 2 == 0
        or args.psf_fwhm <= 0 or args.psf_beta <= 0
        or args.match_radius < 0 or args.gabor_threshold < 0
        or args.fft_threshold < 0):
        parser.error("Invalid detection configuration")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    times = {}
    def timed(name, fn, *values, **kwargs):
        start = perf_counter()
        result = fn(*values, **kwargs)
        times[name] = perf_counter() - start
        return result
    start = perf_counter()
    image, header = timed("preprocessing", gm.gradient_median, args.input)
    if args.edge_margin * 2 >= min(image.shape):
        parser.error("Edge margin excludes entire image")
    gabor = timed("gabor", detect_gabor, image, args.gabor_orientations,
                  args.gabor_threshold)
    fft = timed("fft", detect_fft, image, args.psf_fwhm, args.psf_beta,
                args.psf_size, args.fft_threshold)
    gabor = exclude_boundary(gabor, image.shape, args.edge_margin)
    fft = exclude_boundary(fft, image.shape, args.edge_margin)
    matched = timed("matching", match_candidates, gabor, fft,
                    args.match_radius, args.matching_method)
    fit_diagnostics = []
    fitted = timed("fitting", fit_candidates, image, matched, fit_diagnostics,
                   max_nfev=args.fit_max_nfev)
    final = timed("deduplication", deduplicate, fitted)
    elapsed = perf_counter() - start
    counts = dict(gabor=len(gabor), fft=len(fft), matched=len(matched),
                  fitted=len(fitted), final=len(final))
    print(f"# of Gabor centroids: {len(gabor)}")
    print(f"# of FFT candidates: {len(fft)}")
    print(f"# of Gabor/FFT matched candidates: {len(matched)}")
    print(f"# of stars detected: {len(final)}")
    print(f"Computational runtime: {elapsed:.3f} s")
    for name, points in (("gabor",gabor),("fft",fft),("matched",matched)):
        write_csv(out / (name+".csv"), ["x","y"], ((x,y) for y,x in points))
    fields = ["x","y","amplitude","alpha_x","alpha_y","beta","theta","offset"]
    write_csv(out/"fitted.csv", fields, fitted)
    write_csv(out/"final.csv", fields, final)
    diagnostic_fields = ["candidate_index", "x", "y", "elapsed_seconds",
                         "status", "nfev", "ier", "covariance_finite", "message"]
    write_csv(out/"fit_diagnostics.csv", diagnostic_fields,
              ([row.get(field) for field in diagnostic_fields]
               for row in fit_diagnostics))
    fit_seconds = [row["elapsed_seconds"] for row in fit_diagnostics]
    fit_summary = dict(
        attempted=len(fit_diagnostics),
        statuses=dict(Counter(row["status"] for row in fit_diagnostics)),
        median_seconds=float(np.median(fit_seconds)) if fit_seconds else None,
        p95_seconds=float(np.percentile(fit_seconds, 95)) if fit_seconds else None,
        max_seconds=max(fit_seconds) if fit_seconds else None,
        failed_seconds=sum(row["elapsed_seconds"] for row in fit_diagnostics
                           if row["status"] != "converged"),
        max_successful_nfev=max((row["nfev"] for row in fit_diagnostics
                                 if row["status"] == "converged"), default=None),
        nonfinite_covariances=sum(row.get("covariance_finite") is False
                                  for row in fit_diagnostics),
    )
    (out/"run.json").write_text(json.dumps(dict(config=vars(args), counts=counts,
        stage_seconds=times, compute_seconds=elapsed, fit_summary=fit_summary,
        image_sha256=image_sha256(args.input), image_shape=list(image.shape),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__)), indent=2))
    raw, _ = util.get_first_img(args.input)
    for name, points in (("gabor",gabor),("fft",fft),("matched",matched)):
        plt.close(overlay(raw, points, name+" candidates: "+str(len(points)),
                          out/(name+".png")))
    fig = overlay(raw, final, f"Detected stars: {len(final)}",
                  out/"final.png", fitted=True)
    if not args.no_show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    main()
