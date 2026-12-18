"""Conditional flux quality flags; not source probabilities."""
import numpy as np

SNR_THRESHOLDS = (3., 5., 10.)


def optional_float(value):
    try:
        v = float(value)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def quality(row, *, require_magnitude=True):
    """Conditional photometric SNR, not a probability that a source is real."""
    flux = optional_float(row.get("aperture_flux_counts"))
    err = optional_float(row.get("aperture_flux_error_conditional"))
    complete = row.get("aperture_complete") in (True, "True")
    mag = optional_float(row.get("v_model"))
    magerr = optional_float(row.get("v_error_conditional"))
    snr = None
    if complete and flux is not None and flux > 0 and err is not None and err > 0:
        snr = optional_float(flux / err)
    usable = snr is not None and (not require_magnitude or
        (mag is not None and magerr is not None and magerr >= 0))
    if not complete:
        flag = "incomplete_aperture"
    elif not usable:
        flag = "uncertainty_unavailable"
    elif snr < 3:
        flag = "snr_below_3"
    elif snr < 5:
        flag = "snr_3_to_5"
    elif snr < 10:
        flag = "snr_5_to_10"
    else:
        flag = "snr_at_least_10"
    return dict(conditional_snr=snr, quality_flag=flag,
                **{f"pass_snr{int(t)}":bool(usable and snr >= t) for t in SNR_THRESHOLDS})


def quality_catalog(models, *, require_magnitude=True):
    return [dict(row, **quality(row, require_magnitude=require_magnitude)) for row in models]


