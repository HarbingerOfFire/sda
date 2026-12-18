"""Candidate selection, lineage-preserving fits and gate positions."""
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from ._coordinates import require, points, inside
from .photometry import nonnegative
from .detection_pipeline import match_candidates, fit_candidates, deduplicate

STRATEGIES = ("intersection", "fft_only", "union_all", "fft_supplemented")
FIT_FIELDS = ("x", "y", "amplitude", "alpha_x", "alpha_y", "beta", "theta", "offset")
SEED_FIELDS = ("candidate_index", "origin", "origin_index", "x", "y")
ATTEMPT_FIELDS = ("candidate_index", "x", "y", "elapsed_seconds", "status",
                  "nfev", "ier", "covariance_finite", "message")
POSITION_ARMS = ("fitted_control", "seed_positions", "gate_0p5", "gate_1", "gate_2")
GATES = {"gate_0p5":.5,"gate_1":1.,"gate_2":2.}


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


